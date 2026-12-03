# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""What a finished build is worth, and how it is read back off disk.

Three results: what FINN *claims* (:class:`AnalyticResult`), what it *simulates*
(:class:`SimulationResult`) and what it *builds* (:class:`HardwareResult`). Each
is read independently and arrives as a ``Produced`` or a ``Failed``, so a design
that does not fit still reports the rest.
"""

import glob
import json
import numpy as np
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Generic, Mapping, TypeVar

from finn.builder.build_dataflow_config import VerificationStepType

from .config import CPPSIM, N_INPUTS, RTLSIM

# --- result atoms ----------------------------------------------------------


@dataclass(frozen=True)
class Utilisation:
    lut: int | None
    ff: int | None
    bram: int | None
    uram: int | None
    dsp: int | None


@dataclass(frozen=True)
class Cycles:
    total: int
    latency: int
    steady_state: int


#: The frames one verification step produced, in order. An alias rather than a
#: wrapper, like :data:`~lib.config.VerificationInput` on the other side.
Outputs = tuple[np.ndarray, ...]


@dataclass(frozen=True)
class BoardRun:
    cycles: Cycles
    outputs: Outputs


# --- result types ----------------------------------------------------------


@dataclass(frozen=True)
class AnalyticResult:
    cycles: Cycles
    utilisation: Utilisation
    outputs: Outputs


@dataclass(frozen=True)
class SimulationResult:
    cycles: Cycles
    outputs: Outputs


@dataclass(frozen=True)
class HardwareResult:
    utilisation: Utilisation
    achieved_clock_mhz: float
    board: BoardRun | None


T = TypeVar("T")


@dataclass(frozen=True)
class Produced(Generic[T]):
    value: T


@dataclass(frozen=True)
class Failed:
    reason: str


Stage = Produced[T] | Failed


# --- reading the build back ------------------------------------------------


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
        # FINN builds a deployment package and stops; nothing runs it yet.
        board=None,
    )


def _stage(produce: Callable[[], T], returncode: int) -> Stage[T]:
    try:
        return Produced(produce())
    except Exception as exc:
        return Failed(f"build returned {returncode}: {type(exc).__name__}: {exc}")
