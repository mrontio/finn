# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""MobileNet-v1 on ImageNet, 4-bit weights and activations, on two boards.

The depthwise separable convolutions are what makes this one deviate: the stock
streamline does not move multiplications past a depthwise conv or fix up the
QuantAvgPool data layout, so the whole optimise-model phase is replaced.

``ZCU104`` is the Zynq build and ``U55C`` the Alveo one; they differ only in
board and clock, the two things a device is.
"""

from lib.config import Config, Device
from lib.steps import Phase, Step, StepInjection
from lib.util import suite_dir, uniform_frames
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper

from benchmark import BenchmarkSpec

from .custom_steps_mobilenet import step_mobilenet_streamline

MODEL = "mobilenetv1-w4a4_pre_post_tidy_opset-11"

STREAMLINE = Step("step_mobilenet_streamline", step_mobilenet_streamline)

#: Raw uint8 pixels: the export carries its own normalisation, and annotates
#: the global input as UINT8 accordingly.
VERIFICATION = uniform_frames((3, 224, 224), DataType["UINT8"], seed=0)


def _spec(device: Device, target_fps: int) -> BenchmarkSpec:
    return BenchmarkSpec(
        name="mobilenetv1-w4a4_%s" % device.board,
        onnx=lambda: ModelWrapper(suite_dir("models", "%s.onnx" % MODEL)),
        config=Config(
            target_fps=target_fps,
            device=device,
            mlo=None,
            verification=VERIFICATION,
        ),
        # The MobileNet streamline stands in for the whole optimise-model phase:
        # it does the stock streamlining first and then the depthwise, data
        # layout and flatten work, and lowers the convolutions itself.
        injection=StepInjection(instead={Phase.OPTIMIZE_MODEL: (STREAMLINE,)}),
    )


SPECS = [
    _spec(Device(board="ZCU104", clock_period_ns=5.4), 50),
    _spec(Device(board="U55C", clock_period_ns=3.0), 200),
]
