# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""VGG10 on RadioML modulation classification, 4-bit weights and activations.

A 1D-convolutional signal model, which is the one thing the stock pipeline
cannot take as it stands: its tensors are 3D. They are lifted to 4D just after
the tidy-up, and from there the standard phases handle it.
"""

from lib.config import Config, Device
from lib.steps import STOCK, Step, StepInjection
from lib.util import suite_dir, uniform_frames
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper

from benchmark import BenchmarkSpec

from .custom_steps_vgg10 import step_pre_streamline

PRE_STREAMLINE = Step("step_pre_streamline", step_pre_streamline)

#: 1024 I/Q sample pairs, which the export annotates as INT8.
VERIFICATION = uniform_frames((2, 1024), DataType["INT8"], seed=0)


SPEC = BenchmarkSpec(
    name="radioml_w4a4_small",
    onnx=lambda: ModelWrapper(suite_dir("models", "radioml_w4a4_small_tidy.onnx")),
    config=Config(
        target_fps=10_000,
        device=Device(board="ZCU104", clock_period_ns=4.0),
        mlo=None,
        verification=VERIFICATION,
    ),
    injection=StepInjection(
        # The export is already in the FINN dialect, so there is nothing for the
        # QONNX conversion to do; dropping it is what the old steps list did by
        # starting at the tidy-up.
        instead={STOCK["step_qonnx_to_finn"]: ()},
        # 3D->4D and the scalar mul/add fold into TopK both want a tidied graph
        # and have to happen before streamlining sees it.
        after={STOCK["step_tidy_up"]: (PRE_STREAMLINE,)},
    ),
)
