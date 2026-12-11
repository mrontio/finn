# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""VGG10 on RadioML modulation classification, 4-bit weights and activations.

A 1D-convolutional signal model, which is the one thing the stock pipeline
cannot take as it stands: its tensors are 3D. They are lifted to 4D just after
the tidy-up, and from there the standard phases handle it.
"""

from lib.config import Config, Device
from lib.steps import STOCK, Phase, Step, StepInjection
from lib.util import suite_dir, uniform_frames
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper

from benchmark import BenchmarkSpec
from boards.shell import shell_steps

from .custom_steps_vgg10 import step_pre_streamline

PRE_STREAMLINE = Step("step_pre_streamline", step_pre_streamline)

#: 1024 I/Q sample pairs, which the export annotates as INT8.
VERIFICATION = uniform_frames((2, 1024), DataType["INT8"], seed=0)

#: What the network needs, on every board it is built for.
#:
#: The export is already in the FINN dialect, so there is nothing for the QONNX
#: conversion to do; dropping it is what the old steps list did by starting at
#: the tidy-up. 3D->4D and the scalar mul/add fold into TopK both want a tidied
#: graph and have to happen before streamlining sees it.
INJECTION = StepInjection(
    instead={STOCK["step_qonnx_to_finn"]: ()},
    after={STOCK["step_tidy_up"]: (PRE_STREAMLINE,)},
)


def _with_shell(device: Device) -> StepInjection:
    """:data:`INJECTION`, plus whatever builds this card's shell.

    FINN's own output generation stops at a stitched IP and a driver; the steps
    after it wrap those in an overlay with a cycle counter in it and stage the
    deployment the card is sent. Which steps those are is the board's business
    -- the lift to 4D is about the network, the shell is about the card it is
    wrapped in.
    """
    return StepInjection(
        instead=INJECTION.instead,
        after={
            **INJECTION.after,
            Phase.GENERATE_OUTPUTS: shell_steps(device.board),
        },
    )


#: The area the ZCU104 build synthesised, DMA engines in: 22,039 LUT, 43
#: BRAM18, 1 URAM, 1 DSP (13,925 LUT / 39 BRAM18 for the accelerator alone).
BASELINE = Device(board="AUP-ZU3_8GB", clock_period_ns=10.0)


def _spec(device: Device) -> BenchmarkSpec:
    # 4,000 frames at 10.0 ns is the same 25,000-cycle budget per frame as the
    # 10,000 at 4.0 ns this model asked for on a ZCU104, so both builds fold
    # the way that board measured and the pair differ in part and nothing else.
    name = "radioml_w4a4_small"
    return BenchmarkSpec(
        name=name if device is BASELINE else "%s_%s" % (name, device.board),
        onnx=lambda: ModelWrapper(suite_dir("models", "radioml_w4a4_small_tidy.onnx")),
        config=Config(
            target_fps=4_000,
            device=device,
            mlo=None,
            verification=VERIFICATION,
        ),
        injection=_with_shell(device),
    )


#: Two parts, and the second is not a bigger one. The xczu3eg holds 70,560 LUT
#: / 432 BRAM18 / 360 DSP and *no* UltraRAM, so it is the smallest part in the
#: suite that takes this network -- 31 % of its LUT, 10 % of its BRAM -- but
#: the one URAM has to land in block RAM there, as it does for the BNN-PYNQ
#: convnets. The xck26 is the smaller part on two of the four resources (288
#: BRAM18, 117,120 LUT) and still fits at 15 % and 19 %, and it has 64 URAM, so
#: it is the one board in the suite that places this model's URAM as URAM. Same
#: folding on both, which is what makes that difference readable.
SPECS = [
    _spec(BASELINE),
    _spec(Device(board="KV260_SOM", clock_period_ns=10.0)),
]
