# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Google Speech Commands keyword-spotting MLP, 3-bit weights and activations.

The export carries the python_speech_features front end, so the graph takes
MFCC frames and the build only has to be told to return a class rather than
twelve scores.
"""

import numpy as np
from lib.config import N_INPUTS, Config, Device
from lib.steps import STOCK, Phase, Step, StepInjection
from lib.util import suite_dir
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.insert_topk import InsertTopK

from benchmark import BenchmarkSpec
from boards.shell import shell_steps

MODEL = "MLP_W3A3_python_speech_features_pre-processing_QONNX_opset-11"


def _add_postproc(model, cfg):
    """Return the predicted keyword rather than 12 scores."""
    return model.transform(InsertTopK(k=1))


ADD_POSTPROC = Step("step_add_postproc", _add_postproc)

#: MFCC frames, 10 x 49. Unlike the image models this one has no integer input
#: datatype to draw within -- the graph quantises its own input, with a narrow
#: signed 8-bit Quant of step 0.8298504 -- so the frames span that quantiser's
#: range directly rather than coming from :func:`~lib.util.uniform_frames`.
_FULL_SCALE = 0.8298504 * 127
VERIFICATION = (
    np.random.default_rng(0)
    .uniform(-_FULL_SCALE, _FULL_SCALE, (N_INPUTS, 1, 10, 49))
    .astype(np.float32)
)


BOARD = Device(board="AUP-ZU3_8GB", clock_period_ns=10.0)

SPEC = BenchmarkSpec(
    name="kws-mlp-w3a3",
    onnx=lambda: ModelWrapper(suite_dir("models", "%s.onnx" % MODEL)),
    config=Config(
        target_fps=5_000,
        device=BOARD,
        mlo=None,
        verification=VERIFICATION,
    ),
    # TopK goes on the QONNX graph, before the dialect conversion.
    injection=StepInjection(
        before={STOCK["step_qonnx_to_finn"]: (ADD_POSTPROC,)},
        # The shell is the card's, not the network's.
        after={Phase.GENERATE_OUTPUTS: shell_steps(BOARD.board)},
    ),
)
