# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""MobileNet-v1 on ImageNet, 4-bit weights and activations, on two boards.

The depthwise separable convolutions are what makes this one deviate: the stock
streamline does not move multiplications past a depthwise conv or fix up the
QuantAvgPool data layout, so the whole optimise-model phase is replaced.

Both builds are Versal, which is a fact about the network and not a preference:
folded for 50 fps it already wants 1,052 BRAM18 and 93 URAM, and no
UltraScale+ part in the suite has either -- the ZCU104 this spec used to name
has 624 BRAM18 and failed placement proving it. ``VCK190`` is the slower of the
two and ``V80`` the one asked for four times the frame rate; they differ only
in board, clock and target, the three things that decide a folding.
"""

from lib.config import Config, Device
from lib.steps import Phase, Step, StepInjection
from lib.util import suite_dir, uniform_frames
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper

from benchmark import BenchmarkSpec
from boards.shell import shell_steps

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
        # layout and flatten work, and lowers the convolutions itself. The
        # shell after the outputs is the card's and not the network's, so which
        # steps build it is the board's business.
        injection=StepInjection(
            instead={Phase.OPTIMIZE_MODEL: (STREAMLINE,)},
            after={Phase.GENERATE_OUTPUTS: shell_steps(device.board)},
        ),
    )


#: 50 at 5.0 ns is a 4.00 M-cycle budget where 50 at 5.4 ns was 3.70 M, so the
#: estimate the ZCU104 build left -- 66,844 LUT, 1,052 BRAM18, 93 URAM, 1 DSP
#: -- is an upper bound on what the VCK190 folding asks for. Against the
#: xcvc1902's 899,840 LUT, 1,934 BRAM18 and 463 URAM that is 7 %, 54 % and
#: 20 %; on the xczu7ev the same 1,052 against 624 BRAM18 is what DRC rejected.
#:
#: 200 at 4.0 ns is 1.25 M cycles, 3.2x tighter, and the folding has nowhere
#: cheap to find it: every compute node in the 50 fps config is already at
#: PE=1 and SIMD<=3, so the throughput has to come from widening them, which
#: multiplies the LUT count and splits each weight memory across that many more
#: banks at the 0.89 efficiency the estimate already reports. 1,052 BRAM18
#: scaled that way passes the VCK190's 1,934, which is why this one is the
#: xcv80: 2.6 M LUT, 7,482 RAMB18 and 541 Mb of UltraRAM leave the pessimistic
#: figure at well under half.
SPECS = [
    _spec(Device(board="VCK190", clock_period_ns=5.0), 50),
    _spec(Device(board="V80", clock_period_ns=4.0), 200),
]
