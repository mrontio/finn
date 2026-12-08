# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""How a finished build is read back off disk.

Three results: what FINN *claims* (:class:`~lib.report.AnalyticResult`), what it
*simulates* (:class:`~lib.report.SimulationResult`) and what it *builds*
(:class:`~lib.report.HardwareResult`). Each is read independently and arrives as
a ``Produced`` or a ``Failed``, so a design that does not fit still reports the
rest.

What those results *are* lives in :mod:`lib.report`, which the board package
carries with it. This module is the half that needs a build directory, and so
stays on the machine that has one.
"""

import glob
import json
import numpy as np
import os
import re
from typing import Any, Callable, Mapping, TypeVar

from finn.builder.build_dataflow_config import VerificationStepType

from .config import CPPSIM, N_INPUTS, RTLSIM
from .report import (
    AnalyticResult,
    Cycles,
    Failed,
    HardwareResult,
    Outputs,
    Produced,
    SimulationResult,
    Stage,
    Utilisation,
)

T = TypeVar("T")


def _load(path: str) -> Any:
    with open(path) as report:
        return json.load(report)


def _bram18(totals: Mapping[str, Any]) -> int | None:
    """Vivado counts 36K and 18K blocks apart; FINN estimates 18K equivalents."""
    if "BRAM_18K" not in totals and "BRAM_36K" not in totals:
        return None
    return int(totals.get("BRAM_18K", 0)) + 2 * int(totals.get("BRAM_36K", 0))


def _utilisation(totals: Mapping[str, Any]) -> Utilisation:
    return Utilisation(
        lut=totals.get("LUT"),
        ff=totals.get("FF"),  # not estimated: node_res_estimation has no FF model
        bram=_bram18(totals),
        uram=totals.get("URAM"),
        dsp=totals.get("DSP"),
    )


#: The layer that makes a partition part of the interface rather than part of
#: the accelerator. FINN gives each IODMA a dataflow partition of its own and
#: puts the width converter that feeds it in there too, so the whole partition
#: goes, not just the instance named here.
INTERFACE_LAYERS = ("IODMA",)

_PARTITION = re.compile(r"(StreamingDataflowPartition_\d+)_")


def _accelerator(resources: Mapping[str, Any]) -> dict[str, int]:
    """Sum the instances the accelerator is made of, per resource.

    ``(top)`` is the whole synthesised design: the accelerator, but also the
    DMA engines, the AXI interconnect and the processing-system wrapper around
    it. ``estimate_layer_resources`` models only the layers FINN generated, so
    reading ``(top)`` compared a design against an estimate of a part of it,
    and no model could meet the hypothesis. tfc-w1a1 estimates 1969 LUT and
    synthesises 1284 across its compute partition -- but 8412 at the top.
    """
    partitions: dict[str, list[str]] = {}
    for instance in resources:
        if instance == "(top)":
            continue
        match = _PARTITION.match(instance)
        partitions.setdefault(match.group(1) if match else instance, []).append(instance)

    totals: dict[str, int] = {}
    for instances in partitions.values():
        if any(layer in i for i in instances for layer in INTERFACE_LAYERS):
            continue
        for instance in instances:
            for resource, used in resources[instance].items():
                totals[resource] = totals.get(resource, 0) + used
    if not totals:
        raise ValueError("post_synth_resources.json holds no accelerator instances")
    return totals


def _outputs(output_dir: str, step: VerificationStepType) -> Outputs:
    """The frames a verification step produced, in order.

    cppsim verifies frame by frame, stitched-IP rtlsim verifies the whole batch
    at once; both read back as N frames. The _SUCCESS/_FAIL suffix records the
    comparison against the golden, which is not what these are needed for.
    """
    pattern = os.path.join(output_dir, "verification_output", f"verify_{step.value}_*.npy")
    files = sorted(glob.glob(pattern), key=lambda p: int(os.path.basename(p).split("_")[-2]))
    if not files:
        raise FileNotFoundError(pattern)
    return tuple(np.concatenate([np.load(f) for f in files], axis=0))


def _analytic(output_dir: str) -> AnalyticResult:
    report = os.path.join(output_dir, "report")
    performance = _load(os.path.join(report, "estimate_network_performance.json"))
    latency = int(performance["critical_path_cycles"])
    steady_state = int(performance["max_cycles"])
    resources = _load(os.path.join(report, "estimate_layer_resources.json"))["total"]
    return AnalyticResult(
        cycles=Cycles(latency + (N_INPUTS - 1) * steady_state, latency, steady_state),
        utilisation=_utilisation(resources),
        outputs=_outputs(output_dir, CPPSIM),
    )


def _simulation(output_dir: str) -> SimulationResult:
    performance = _load(os.path.join(output_dir, "report", "rtlsim_performance.json"))
    total = int(performance["cycles"])
    latency = int(performance["latency_cycles"])
    # the report gives the span across several frames; the estimate is per frame
    span = int(performance.get("steady_state_cycles", total - latency))
    frames = int(performance.get("steady_state_frames", N_INPUTS - 1))
    return SimulationResult(
        cycles=Cycles(total, latency, round(span / frames)),
        outputs=_outputs(output_dir, RTLSIM),
    )


def _hardware(output_dir: str) -> HardwareResult:
    report = os.path.join(output_dir, "report")
    resources = _load(os.path.join(report, "post_synth_resources.json"))
    timing = _load(os.path.join(report, "ooc_synth_and_timing.json"))
    return HardwareResult(
        utilisation=_utilisation(_accelerator(resources)),
        achieved_clock_mhz=float(timing["fmax_mhz"]),
    )


#: What each board backend's shell build leaves behind, relative to the
#: deployment directory. Named here so a half-finished shell build fails by
#: saying which piece is missing, rather than producing a package that dies on
#: the card. Per board, because the two runtimes need different things: the
#: V80's compiled bindings are configured by ``xfer_config.txt``, where the
#: VCK190's PYNQ driver reads the overlay out of the handoff beside the PDI.
DEPLOYMENT_CONTENTS = {
    "V80": (
        "bitstreams",
        "python",
        os.path.join("config", "xfer_config.txt"),
        "reference",
    ),
    "VCK190": (
        os.path.join("bitstreams", "finn-accel.pdi"),
        os.path.join("bitstreams", "finn-accel.hwh"),
        "python",
        "reference",
    ),
}


def _deployment(output_dir: str, board: str) -> str:
    """The directory ``board``'s backend staged its artifacts into.

    ``deployment``, not ``deploy``: FINN's own ``step_deployment_package``
    writes the latter -- a bitfile and a PYNQ driver -- and a board with a shell
    of its own has no use for either.
    """
    if board not in DEPLOYMENT_CONTENTS:
        raise ValueError("no deployment layout is declared for %s" % board)
    directory = os.path.join(output_dir, "deployment")
    missing = [
        part
        for part in DEPLOYMENT_CONTENTS[board]
        if not os.path.exists(os.path.join(directory, part))
    ]
    if missing:
        raise FileNotFoundError("%s holds no %s" % (directory, ", ".join(missing)))
    return directory


def _stage(produce: Callable[[], T], returncode: int) -> Stage[T]:
    try:
        return Produced(produce())
    except Exception as exc:
        return Failed(f"build returned {returncode}: {type(exc).__name__}: {exc}")
