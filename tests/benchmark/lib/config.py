# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""What a model asks for, and what the driver insists on regardless.

:class:`Config` is the half a model directory writes. The rest -- output
products, verification steps, batch size -- is owned here rather than per model,
so what the benchmark measures is FINN's own defaults rather than a
configuration tuned until it passed.
"""

import numpy as np
from collections import namedtuple
from dataclasses import dataclass

from finn.builder.build_dataflow_config import (
    AutoFIFOSizingMethod,
    DataflowOutputType,
    VerificationStepType,
)

# --- what a model asks for -------------------------------------------------


@dataclass(frozen=True)
class MLO:
    hierarchy: tuple[tuple[str, ...], ...]
    node_range: tuple[str, str]


#: ``NoMLO`` is spelled ``None``: the type is ``Maybe (Hierarchy, Range)``.
MLOSetting = MLO | None


@dataclass(frozen=True)
class Device:
    board: str
    clock_period_ns: float


#: ``N_INPUTS`` input frames, a constant of the directory that declares them.
#: What the model is expected to make of them is not a constant -- it depends on
#: the graph the build produces -- so the harness works it out itself.
VerificationInput = np.ndarray


@dataclass(frozen=True)
class Config:
    target_fps: int
    device: Device
    mlo: MLOSetting
    verification: VerificationInput


# --- what the driver owns --------------------------------------------------

#: Every hypothesis is stated over this many inputs.
N_INPUTS = 3

GENERATE_OUTPUTS = [
    DataflowOutputType.ESTIMATE_REPORTS,
    DataflowOutputType.STITCHED_IP,
    DataflowOutputType.OOC_SYNTH,  # the one achieved clock every shell flow reports
    DataflowOutputType.RTLSIM_PERFORMANCE,
    DataflowOutputType.BITFILE,
    DataflowOutputType.PYNQ_DRIVER,
    DataflowOutputType.DEPLOYMENT_PACKAGE,
]

CPPSIM = VerificationStepType.FOLDED_HLS_CPPSIM
RTLSIM = VerificationStepType.STITCHED_IP_RTLSIM

#: How an MLO model's FIFOs are sized. Not a tuning knob and not a deviation a
#: spec may state: ``largefifo_rtlsim``, FINN's default, cannot simulate a
#: FINNLoop as part of its stitched design, and FINN rejects the combination
#: before the first step runs. Of the two strategies that can, the analytical
#: one builds each node's token access vector from its tree model rather than
#: measuring it with rtlsim, so it costs the build nothing.
MLO_FIFO_STRATEGY = AutoFIFOSizingMethod.HEURISTIC_ANALYTICAL

# SetLoopBoundary reads only .name off each endpoint, and the config is built
# before the model is loaded.
NodeRef = namedtuple("NodeRef", ["name"])
