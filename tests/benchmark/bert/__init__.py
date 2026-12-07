############################################################################
# Copyright (C) 2025, Advanced Micro Devices, Inc.
# All rights reserved.
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
#
# SPDX-License-Identifier: MIT
############################################################################

"""A quantized BERT encoder, built from the Brainsmith blueprint.

This is the ``l6_bert_demo.yaml`` flow stated as a :class:`BenchmarkSpec`: the
blueprint's ``at_start`` steps go before the prepare phase, its BERT-specific
streamlining stands in for the optimise-model phase, and its ``finn_config``
block is what the :class:`~lib.config.Config` here says.

Two of them: :data:`SPEC` on a VCK190, and :data:`V80_SPEC`, which swaps the
blueprint's ``at_end`` steps -- the AMD proprietary V80 shell -- in for the
Versal ones. Both end at a board package.

The ONNX model is **not** committed. Copy a quantized BERT export to
:data:`MODEL`; until then every hypothesis about this model skips.
"""

import numpy as np
from boards.vck190 import build as vck190_build
from lib.config import MLO, N_INPUTS, Config, Device
from lib.steps import Phase, Step, StepInjection
from lib.util import suite_dir
from qonnx.core.modelwrapper import ModelWrapper

from benchmark import BenchmarkSpec

from . import custom_steps

#: The user-supplied quantized BERT export. Not in the repo.
MODEL = ("bert", "l1_bert_quantized_int8.onnx")


def _streamline(model, cfg):
    """BERT streamlining, with the threshold shapes kept.

    ``step_bert_streamlining`` forwards ``cfg.preserve_thresh_shape`` to the
    Add/Mul absorb transforms, and the shapes have to survive them for the
    SoftMax leftovers to merge. The harness owns the build config and holds
    every model to the same one, so the requirement is stated here instead.
    """
    cfg.preserve_thresh_shape = True
    return custom_steps.step_bert_streamlining(model, cfg)


CLEANUP = Step("step_bert_cleanup", custom_steps.step_bert_cleanup)
REMOVE_HEAD = Step("step_remove_head", custom_steps.step_remove_head)
STREAMLINING = Step("step_bert_streamlining", _streamline)

#: The blueprint's at_end steps: the AMD proprietary V80 shell, built around the
#: stitched IP, and the artifacts the card needs staged into ``deployment/``.
#: They run after FINN's own outputs, so :mod:`lib.result` reads the same
#: estimate, rtlsim and synthesis numbers either way.
STAGE_REFERENCE_IO = Step("step_stage_reference_io", custom_steps.step_stage_reference_io)
V80_HW_BUILD = Step("step_v80_hw_build", custom_steps.step_v80_hw_build)
V80_SW_BUILD = Step("step_v80_sw_build", custom_steps.step_v80_sw_build)

#: The VCK190's equivalent pair, which belong to the card rather than to BERT
#: and so live under ``boards/vck190`` -- any spec targeting a VCK190 injects
#: the same two. They rebuild FINN's own Versal overlay with a cycle counter in
#: it, because ``SimulationPredictsBoard`` compares cycles per frame and the
#: stock PYNQ driver only has a wall clock.
VCK190_HW_BUILD = vck190_build.HW_BUILD
VCK190_SW_BUILD = vck190_build.SW_BUILD

# ---------------------------------------------------------------------------
# MLO loop-rolling markers -- off for the 1-layer BERT, which has nothing to
# roll. For a *multi-layer* BERT, pass ``MLO(LOOP_BODY_HIERARCHY,
# LOOP_BODY_RANGE)`` as the config's ``mlo`` instead of ``None``.
#
# ``loop_body_range`` is required because this fork cannot propagate node
# metadata from the (non-dynamo) ONNX export, so the hierarchy alone is not
# enough to locate the loop body. When it is set, ``step_loop_rolling`` first
# runs ``SetLoopBoundary``, which stamps the in-range nodes with a *hardcoded*
# ``pkg.torch.onnx.name_scopes = "['', 'layers.0']"``, and then runs
# ``LoopExtraction(cfg.loop_body_hierarchy)``, which prefix-matches against
# that stamped hierarchy. The two MUST agree, so the hierarchy has to be
# ``(("", "layers.0"),)`` -- the value the end2end MLO test uses -- and NOT the
# original PyTorch module path. A mismatch yields an empty subgraph and the
# "GraphPattern must have at least one output" error during loop rolling.
#
# The range names are the node names present at step_loop_rolling time, i.e.
# after streamlining / convert_to_hw / specialize_layers, so FINN HW-layer
# names. The loop body spans the first encoder layer, from the DuplicateStreams
# at its input to the residual ElementwiseAdd at its output.
# ---------------------------------------------------------------------------
LOOP_BODY = MLO(
    hierarchy=(("", "layers.0"),),
    node_range=("DuplicateStreams_hls_0", "ElementwiseAdd_rtl_9"),
)

#: The shape ``step_remove_head`` leaves behind: the first LayerNorm's output,
#: which is what the accelerator is actually handed. It cannot be read off the
#: committed model -- there is none -- so it is declared here and has to match
#: the export put at :data:`MODEL`.
SEQUENCE_LENGTH = 128
HIDDEN_SIZE = 384

#: Activations rather than images, so the frames are drawn over the range the
#: ported ``step_generate_reference_io`` used. What the model makes of them is
#: the harness's business now: it takes the reference output itself, from the
#: same graph, after the head is gone.
VERIFICATION = (
    np.random.default_rng(0)
    .uniform(0, 1000, (N_INPUTS, SEQUENCE_LENGTH, HIDDEN_SIZE))
    .astype(np.float32)
)


#: The at_start steps, shared by both specs. Both run on the raw export, before
#: the QONNX conversion the prepare phase opens with.
_BERT = dict(
    before={Phase.PREPARE_MODEL: (CLEANUP, REMOVE_HEAD)},
    instead={Phase.OPTIMIZE_MODEL: (STREAMLINING,)},
)


SPEC = BenchmarkSpec(
    name="bert_l1_int8",
    onnx=lambda: ModelWrapper(suite_dir(*MODEL)),
    config=Config(
        target_fps=100,
        # VCK190 is DDR-only (not in hbm_boards), so the FINNLoop mem_type
        # auto-resolves to "DDR"; the Versal flow reads its golden reference
        # shell from deps/pynq_golden/vck190, which the container entrypoint
        # builds there when FINN_VCK190_GOLDEN=1.
        device=Device(board="VCK190", clock_period_ns=5.0),
        mlo=None,  # see LOOP_BODY above for the multi-layer case
        verification=VERIFICATION,
    ),
    injection=StepInjection(
        **_BERT,
        after={Phase.GENERATE_OUTPUTS: (VCK190_HW_BUILD, VCK190_SW_BUILD)},
    ),
)

#: The same network on the V80.
#:
#: A second spec rather than a flag on the first: the shell build is another
#: Vivado run on top of the one FINN already does, and the four build hypotheses
#: are about the network, not the card it is wrapped in. Keeping them apart
#: means a V80 shell that will not build cannot take the VCK190 verdicts with
#: it, and the two appear under their own names in the report.
V80_SPEC = BenchmarkSpec(
    name="bert_l1_int8_v80",
    onnx=lambda: ModelWrapper(suite_dir(*MODEL)),
    config=Config(
        target_fps=100,
        # 250 MHz: what the V80 shell drives the role at, and the clock the
        # cycle counters in boards/v80/execute.py tick to.
        device=Device(board="V80", clock_period_ns=4.0),
        mlo=None,
        verification=VERIFICATION,
    ),
    injection=StepInjection(
        **_BERT,
        after={Phase.GENERATE_OUTPUTS: (STAGE_REFERENCE_IO, V80_HW_BUILD, V80_SW_BUILD)},
    ),
)

SPECS = [SPEC, V80_SPEC]
