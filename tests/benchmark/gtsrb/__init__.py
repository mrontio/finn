# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""GTSRB traffic-sign CNV, 1-bit weights and activations, on an AUP-ZU3."""

import numpy as np
from lib.config import Config, Device
from lib.steps import STOCK, Phase, Step, StepInjection
from lib.util import suite_dir, uniform_frames
from onnx import helper as oh
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.insert_topk import InsertTopK

from benchmark import BenchmarkSpec
from boards.shell import shell_steps


def _add_preproc(model, cfg):
    """Divide by 255 in the graph, so the accelerator takes raw uint8 pixels.

    GTSRB is trained on pixels already divided by 255; folding that into the
    inference graph is what lets the board be fed camera data directly.
    """
    in_name = model.graph.input[0].name
    new_in_name = model.make_new_valueinfo_name()
    new_param_name = model.make_new_valueinfo_name()
    new_div = oh.make_node("Div", [in_name, new_param_name], [new_in_name], name="PreprocDiv")
    model.set_initializer(new_param_name, np.asarray(255.0, dtype=np.float32))
    model.graph.node.insert(0, new_div)
    model.graph.node[1].input[0] = new_in_name
    model.set_tensor_datatype(in_name, DataType["UINT8"])
    return model


def _add_postproc(model, cfg):
    """Return the predicted class rather than 43 logits."""
    return model.transform(InsertTopK(k=1))


ADD_PREPROC = Step("step_add_preproc", _add_preproc)
ADD_POSTPROC = Step("step_add_postproc", _add_postproc)


#: Raw uint8 images, which is what the graph takes once the preproc is on.
VERIFICATION = uniform_frames((3, 32, 32), DataType["UINT8"], seed=0)


BOARD = Device(board="AUP-ZU3_8GB", clock_period_ns=10.0)

SPEC = BenchmarkSpec(
    name="cnv_1w1a_gtsrb",
    onnx=lambda: ModelWrapper(suite_dir("models", "cnv_1w1a_gtsrb.onnx")),
    config=Config(
        target_fps=1000,
        device=BOARD,
        mlo=None,
        verification=VERIFICATION,
    ),
    # Both steps run on the QONNX graph, so they go before the dialect conversion.
    injection=StepInjection(
        before={STOCK["step_qonnx_to_finn"]: (ADD_PREPROC, ADD_POSTPROC)},
        # The shell is the card's, not the network's.
        after={Phase.GENERATE_OUTPUTS: shell_steps(BOARD.board)},
    ),
)
