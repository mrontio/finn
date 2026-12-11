############################################################################
# Copyright (C) 2025, Advanced Micro Devices, Inc.
# All rights reserved.
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
#
# SPDX-License-Identifier: MIT
############################################################################

"""
Custom build steps for the BERT benchmark.

What is about the network and nothing else: the cleanup, the head removal, the
reference I/O and the streamlining. The V80 shell build that used to sit at the
bottom of this file is about the card rather than about BERT -- any spec
targeting a V80 builds the same one -- and lives in ``boards/v80/build.py``
beside the other two boards' now.

These steps are ported from the Brainsmith BERT flow
(``examples/bert_training`` + ``brainsmith/steps``) into self-contained FINN
``DataflowBuildConfig`` steps. Each step is a plain function with the signature
``step_xxx(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper``,
mirroring the finn-examples ``mobilenet-v1/custom_steps.py`` pattern.

The Brainsmith ``@step`` / ``@transform`` decorators and the
``get_transform(...)`` / ``apply_transforms(...)`` plugin indirection have been
removed; the concrete QONNX/FINN transforms are imported directly.
"""

import logging
import numpy as np
import os
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.fold_constants import FoldConstants
from qonnx.transformation.general import (
    ConvertDivToMul,
    GiveReadableTensorNames,
    GiveUniqueNodeNames,
    RemoveUnusedTensors,
    SortCommutativeInputsInitializerLast,
)
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.remove import RemoveIdentityOps

import finn.core.onnx_exec as oxe
from finn.builder.build_dataflow_config import DataflowBuildConfig
from finn.transformation.streamline.absorb import (
    AbsorbAddIntoMultiThreshold,
    AbsorbMulIntoMultiThreshold,
    AbsorbSignBiasIntoMultiThreshold,
)
from finn.transformation.streamline.collapse_repeated import CollapseRepeatedOp
from finn.transformation.streamline.extract_norm_scale_bias import ExtractNormScaleBias
from finn.transformation.streamline.reorder import (
    MoveOpPastFork,
    MoveScalarLinearPastInvariants,
    MoveScalarMulPastMatMul,
)
from finn.transformation.streamline.round_thresholds import RoundAndClipThresholds

logger = logging.getLogger(__name__)


# ===========================================================================
# Pre-processing
# ===========================================================================


def step_bert_cleanup(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Basic graph cleanup / preparation for BERT models.

    Ported from Brainsmith ``bert_cleanup`` step. Sorts commutative inputs so
    initializers come last and removes identity ops.
    """
    model = model.transform(SortCommutativeInputsInitializerLast())
    model = model.transform(RemoveIdentityOps())
    return model


def step_remove_head(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Remove all nodes up to the first LayerNormalization and rewire the input.

    Ported from the Brainsmith example ``remove_head`` step. After the head is
    removed, the QONNX->FINN pre-processing transforms from Brainsmith's
    ``qonnx_to_finn`` step that the stock ``step_qonnx_to_finn`` does not run
    (ExtractNormScaleBias, FoldConstants, ConvertDivToMul) are applied here.
    They run *after* the head removal because ExtractNormScaleBias appends
    Mul/Add nodes onto LayerNorm outputs; the stock ``step_qonnx_to_finn``
    (ConvertQONNXtoFINN) runs in a later step.
    """
    assert len(model.graph.input) == 1, "Error the graph has more inputs than expected"

    to_remove = []
    current_tensor = model.graph.input[0].name
    current_node = model.find_consumer(current_tensor)
    while current_node.op_type != "LayerNormalization":
        to_remove.append(current_node)
        assert len(current_node.output) == 1, "Error expected a linear path to the first LN"
        current_tensor = current_node.output[0]
        current_node = model.find_consumer(current_tensor)

    # Send the global input to the consumers of the layernorm output
    LN_output = current_node.output[0]
    consumers = model.find_consumers(LN_output)

    # Remove nodes (including the first LayerNorm)
    to_remove.append(current_node)
    for node in to_remove:
        model.graph.node.remove(node)

    in_vi = model.get_tensor_valueinfo(LN_output)
    model.graph.input.pop()
    model.graph.input.append(in_vi)
    model.graph.value_info.remove(in_vi)

    # Reconnect input
    for con in consumers:
        for i, ip in enumerate(con.input):
            if ip == LN_output:
                con.input[i] = model.graph.input[0].name

    # Clean up after head removal
    model = model.transform(RemoveUnusedTensors())
    model = model.transform(GiveReadableTensorNames())

    # QONNX->FINN pre-processing (ported from Brainsmith qonnx_to_finn step).
    model = model.transform(ExtractNormScaleBias())
    model = model.transform(FoldConstants())
    model = model.transform(ConvertDivToMul())

    return model


def step_generate_reference_io(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Generate a reference input/output pair for the head-removed model.

    Ported from the Brainsmith example ``generate_reference_io`` step. Saves
    ``input.npy``, ``expected_output.npy`` and ``expected_context.npz`` into the
    build output directory; these feed ``verify_input_npy`` /
    ``verify_expected_output_npy`` and the shell handover.
    """
    input_m = model.graph.input[0]
    in_shape = [dim.dim_value for dim in input_m.type.tensor_type.shape.dim]
    in_tensor = np.random.uniform(0, 1000, size=in_shape).astype(np.float32)
    np.save(os.path.join(cfg.output_dir, "input.npy"), in_tensor)

    input_t = {input_m.name: in_tensor}
    out_name = model.graph.output[0].name

    y_ref = oxe.execute_onnx(model, input_t, True)
    np.save(os.path.join(cfg.output_dir, "expected_output.npy"), y_ref[out_name])
    np.savez(os.path.join(cfg.output_dir, "expected_context.npz"), **y_ref)
    return model


# ===========================================================================
# Streamlining
# ===========================================================================


def step_bert_streamlining(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """BERT-specific streamlining.

    Ported from Brainsmith ``bert_streamlining``. Handles the Mul nodes left
    over from the SoftMax transformations: it moves the Mul down the graph so it
    can be merged into a MultiThreshold node.

    ``cfg.preserve_thresh_shape`` is forwarded to the Add/Mul absorb transforms
    (these accept the ``preserve_thresh_shape`` constructor argument in this
    FINN fork).
    """
    preserve = cfg.preserve_thresh_shape
    model = model.transform(AbsorbSignBiasIntoMultiThreshold())
    model = model.transform(AbsorbAddIntoMultiThreshold(preserve_thresh_shape=preserve))
    model = model.transform(AbsorbMulIntoMultiThreshold(preserve_thresh_shape=preserve))
    model = model.transform(RoundAndClipThresholds())

    model = model.transform(MoveOpPastFork(["Mul"]))

    model = model.transform(MoveScalarMulPastMatMul())
    model = model.transform(MoveScalarLinearPastInvariants())
    model = model.transform(AbsorbAddIntoMultiThreshold(preserve_thresh_shape=preserve))
    model = model.transform(AbsorbMulIntoMultiThreshold(preserve_thresh_shape=preserve))
    model = model.transform(RoundAndClipThresholds())

    model = model.transform(CollapseRepeatedOp("Mul", lambda x, y: y * x))

    # Final cleanup
    model = model.transform(InferDataTypes(allow_scaledint_dtypes=False))
    model = model.transform(GiveUniqueNodeNames())

    return model


