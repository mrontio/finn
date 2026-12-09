# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""What a number is worth, what it is evidence for, and how it travels.

The result atoms and the verdict algebra both live here rather than in
:mod:`lib.result`, because this module is copied into the board package and the
machine holding the card has no FINN: :mod:`lib.result` imports
``finn.builder.build_dataflow_config`` and :mod:`lib.config` does too. Nothing
here may import FINN, and nothing here reads a build directory.

A result crosses to that machine as JSON for the scalars and ``.npz`` for the
frames. Not one JSON document: both semantic-conservation hypotheses compare
frames with :func:`numpy.array_equal`, and a float that round-trips through
decimal text is not the float that was written.
"""

import json
import numpy as np
import os
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Generic, Sequence, TypeVar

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


def counted_cycles(total: int, intervals: Sequence[int]) -> Cycles:
    """A shell's cycle counters as the same :class:`Cycles` the rest are read as.

    Both board backends count the same two things, because the VCK190's counter
    was built to reproduce the V80's: one register counts the whole run, and a
    FIFO holds the per-frame intervals, popped once per frame. Everything after
    the first frame is pipeline-full, so the steady state is the mean of
    ``intervals[1:]`` -- the same quantity ``lib.result._simulation`` divides
    out of its span, and the inverse of ``_analytic``'s ``latency + (N-1) *
    steady``. What is left of the run once those are subtracted is the fill,
    which is the latency. One frame has no steady state to average over, so the
    single interval is both.
    """
    if not intervals:
        raise ValueError("the card returned no per-frame intervals")
    if len(intervals) == 1:
        return Cycles(total=total, latency=total, steady_state=intervals[0])
    tail = sum(intervals[1:])
    return Cycles(
        total=total,
        latency=total - tail,
        steady_state=round(tail / (len(intervals) - 1)),
    )


#: The frames one verification step produced, in order. An alias rather than a
#: wrapper, like :data:`~lib.config.VerificationInput` on the other side.
Outputs = tuple[np.ndarray, ...]


class Resource(Enum):
    """A column of :class:`Utilisation`, named so a hypothesis can carry one."""

    LUT = "lut"
    FF = "ff"
    BRAM = "bram"
    URAM = "uram"
    DSP = "dsp"


#: The resources FINN estimates; ``node_res_estimation`` has no FF model.
ESTIMATED = (Resource.LUT, Resource.BRAM, Resource.URAM, Resource.DSP)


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
    #: Worst negative slack, in ns, across the out-of-context timing report.
    #: Negative means the design missed the clock it was constrained to; the
    #: fmax above is that slack read back as a frequency.
    wns_ns: float


@dataclass(frozen=True)
class BoardResult:
    cycles: Cycles
    outputs: Outputs


T = TypeVar("T")


@dataclass(frozen=True)
class Produced(Generic[T]):
    value: T


@dataclass(frozen=True)
class Failed:
    reason: str


Stage = Produced[T] | Failed


class StageFailed(Exception):
    """Raised by :func:`require` so a caller can turn one back into a Failed."""


def require(stage: Stage[T]) -> T:
    """The value, or the reason it is not there, as an exception.

    The build composes stages -- the package needs all three results -- and this
    is what lets :func:`lib.result._stage` catch a missing one and name it,
    rather than each caller matching on ``Failed`` itself.
    """
    if isinstance(stage, Failed):
        raise StageFailed(stage.reason)
    return stage.value


# --- hypotheses ------------------------------------------------------------
#
# Two sets, because the two machines hold different evidence. The build host has
# no BoardResult and the card has no build directory, so a single enumeration
# would mean half its members answering "no evidence here" on either side.


@dataclass(frozen=True)
class FpsTarget:
    """The claim carries its own budget, in cycles per frame.

    ``evaluate`` is handed a result and a hypothesis and nothing else, and a
    :class:`~benchmark.BenchmarkResult` holds no target -- it is a reading of a
    build, not of the spec that asked for it. So the number the design is held
    to travels with the claim, the way the resource does in
    :class:`AnalyticPredictsUtilisation`.
    """

    cycle_budget: int


@dataclass(frozen=True)
class AnalyticPredictsSimulation:
    pass


@dataclass(frozen=True)
class AnalyticPredictsUtilisation:
    resource: Resource


@dataclass(frozen=True)
class SimulationSemanticConservation:
    pass


BuildHypothesis = (
    FpsTarget | AnalyticPredictsSimulation | AnalyticPredictsUtilisation
    | SimulationSemanticConservation
)


@dataclass(frozen=True)
class SimulationPredictsBoard:
    pass


@dataclass(frozen=True)
class BoardSemanticConservation:
    pass


BoardHypothesis = SimulationPredictsBoard | BoardSemanticConservation

#: What was compared, in the words a reader of the report needs. An alias
#: rather than a wrapper, for the reason :data:`Outputs` is one.
Evidence = str


@dataclass(frozen=True)
class Agreed:
    evidence: Evidence


@dataclass(frozen=True)
class Refuted:
    evidence: Evidence


Outcome = Agreed | Refuted

H = TypeVar("H")


@dataclass(frozen=True)
class Verdict(Generic[H]):
    """One hypothesis and what the numbers said about it.

    ``Stage`` rather than a bare ``Outcome``: "the analytic result would not
    read" is not a refutation, and the two must not report the same way.
    """

    hypothesis: H
    outcome: Stage[Outcome]


#: How far each hypothesis allows the two sides to drift. Facts about the
#: claims, not about pytest, so the board package holds them to the same ones.
FPS_TARGET_TOL = 0.05
ANALYTIC_TOL = 0.10
UTILISATION_TOL = 0.10
HARDWARE_TOL = 0.05


def within(measured: float, reference: float, tolerance: float) -> bool:
    return abs(measured - reference) <= tolerance * abs(reference)


def drift(measured: float, reference: float) -> str:
    """``measured`` as a signed percentage of ``reference``, for the evidence."""
    return "%+.1f%%" % (100.0 * (measured - reference) / reference) if reference else "n/a"


def differing_frames(left: Outputs, right: Outputs) -> list[int] | None:
    """The frames the two sides disagree on, or ``None`` if they are not comparable.

    The count first: ``zip`` would otherwise hide a short side, and two frames
    that agree out of three claimed is not conservation.
    """
    if len(left) != len(right):
        return None
    return [
        frame
        for frame, (one, other) in enumerate(zip(left, right))
        if not np.array_equal(one, other)
    ]


# --- crossing to the board -------------------------------------------------

#: What :func:`dump_results` writes and :func:`load_results` expects.
RESULTS_DIR = "results"


def _dump_outputs(path: str, outputs: Outputs) -> None:
    np.savez(path, *outputs)


def _load_outputs(path: str) -> Outputs:
    """The frames back in the order they were written.

    ``np.savez`` keys positional arrays ``arr_0``, ``arr_1`` ... and ``.files``
    is sorted as text, which puts ``arr_10`` before ``arr_2``. Indexing by
    number is what keeps frame 10 the tenth frame.
    """
    with np.load(path) as archive:
        return tuple(archive["arr_%d" % frame] for frame in range(len(archive.files)))


def dump_results(
    directory: str,
    analytic: AnalyticResult,
    simulation: SimulationResult,
    hardware: HardwareResult,
) -> None:
    """Write the three results the board is to judge itself against.

    ``Utilisation.ff`` is ``None`` on every analytic result there has ever been,
    so it travels as JSON ``null`` and comes back as ``None``.
    """
    os.makedirs(directory, exist_ok=True)
    for name, result in (("analytic", analytic), ("simulation", simulation)):
        scalars = {k: v for k, v in asdict(result).items() if k != "outputs"}
        with open(os.path.join(directory, "%s.json" % name), "w") as out:
            json.dump(scalars, out, indent=2)
        _dump_outputs(os.path.join(directory, "%s.npz" % name), result.outputs)
    with open(os.path.join(directory, "hardware.json"), "w") as out:
        json.dump(asdict(hardware), out, indent=2)


def load_results(
    directory: str,
) -> tuple[AnalyticResult, SimulationResult, HardwareResult]:
    """Read back what :func:`dump_results` wrote, on a machine without FINN."""

    def scalars(name: str) -> dict:
        with open(os.path.join(directory, "%s.json" % name)) as source:
            return json.load(source)

    analytic = scalars("analytic")
    simulation = scalars("simulation")
    hardware = scalars("hardware")
    return (
        AnalyticResult(
            cycles=Cycles(**analytic["cycles"]),
            utilisation=Utilisation(**analytic["utilisation"]),
            outputs=_load_outputs(os.path.join(directory, "analytic.npz")),
        ),
        SimulationResult(
            cycles=Cycles(**simulation["cycles"]),
            outputs=_load_outputs(os.path.join(directory, "simulation.npz")),
        ),
        HardwareResult(
            utilisation=Utilisation(**hardware["utilisation"]),
            achieved_clock_mhz=hardware["achieved_clock_mhz"],
            wns_ns=hardware["wns_ns"],
        ),
    )
