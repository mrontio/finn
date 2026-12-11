# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""ResNet-50 v1.5 on ImageNet, 1-bit weights and 2-bit activations, on a V80.

The residual topology is what drives the two deviations. Its tidy-up declares
the raw uint8 input and inserts the TopK; its streamline pushes the linear
scaling past the forks and join-Adds -- else the branch MatMuls stay float and
no MVAU can be inferred -- and then detangles the NCHW/NHWC transposes itself.
"""

from lib.config import Config, Device
from lib.steps import Phase, Step, StepInjection
from lib.util import suite_dir, uniform_frames
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper

from benchmark import BenchmarkSpec
from boards.shell import shell_steps

from .custom_steps_resnet50 import step_resnet50_streamline, step_resnet50_tidy

TIDY = Step("step_resnet50_tidy", step_resnet50_tidy)
STREAMLINE = Step("step_resnet50_streamline", step_resnet50_streamline)

#: Raw uint8 pixels: inference runs directly on image bytes, which is what the
#: tidy step declares by annotating the global input.
VERIFICATION = uniform_frames((3, 224, 224), DataType["UINT8"], seed=0)

BOARD = Device(board="V80", clock_period_ns=4.0)


SPEC = BenchmarkSpec(
    name="resnet50_w1a2",
    onnx=lambda: ModelWrapper(suite_dir("models", "resnet50_w1a2_exported.onnx")),
    config=Config(
        target_fps=5,
        device=BOARD,
        mlo=None,
        verification=VERIFICATION,
    ),
    injection=StepInjection(
        # The export is already in the FINN dialect, so the prepare phase is the
        # ResNet tidy-up alone rather than a QONNX conversion plus the stock one.
        instead={
            Phase.PREPARE_MODEL: (TIDY,),
            Phase.OPTIMIZE_MODEL: (STREAMLINE,),
        },
        # The shell is the card's, not the network's: the V80's three steps
        # wrap FINN's stitched IP and driver into what the card is sent.
        after={Phase.GENERATE_OUTPUTS: shell_steps(BOARD.board)},
    ),
)
