# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""What a number is worth, what it is evidence for, and how it travels.

The result atoms and the verdict algebra both live here rather than in
:mod:`lib.result`, because this module is copied into the board package and the
machine holding the card has no FINN: :mod:`lib.result` imports
``finn.builder.build_dataflow_config`` and :mod:`lib.config` does too. Nothing
here may import FINN, and nothing here reads a build directory.

A result crosses to that machine as JSON for the scalars and ``.npz`` for the
frames. Not one JSON document: :class:`BoardSemanticConservation` compares
frames exactly, and a float that round-trips through decimal text is not the
float that was written.
"""

import json
import numpy as np
import os
import re
from dataclasses import asdict, astuple, dataclass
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
    """What a utilisation hypothesis can be about.

    Mostly a column of :class:`Utilisation`, but ``RAM`` is not: a design that
    spends URAM on weights another spends BRAM on has not used a different
    amount of memory, so the claim is over the two together and :func:`ram_kib`
    derives it. :func:`used` is what reads either kind off a result.
    """

    LUT = "lut"
    FF = "ff"
    BRAM = "bram"
    URAM = "uram"
    RAM = "ram"
    DSP = "dsp"


#: The resources FINN estimates; ``node_res_estimation`` has no FF model, and
#: BRAM and URAM are claimed together as :attr:`Resource.RAM`.
ESTIMATED = (Resource.LUT, Resource.RAM, Resource.DSP)

#: One block of each kind, in KiB: a BRAM-18K holds 18 Kib, a URAM 288 Kib.
BRAM18_KIB = 2.25
URAM_KIB = 36.0


def ram_kib(utilisation: Utilisation) -> float | None:
    """BRAM and URAM as the one quantity they are two ways of spending.

    ``None`` only when neither was reported: a design with no URAM at all still
    has a RAM figure, and reading that as "no estimate" would withdraw a verdict
    the numbers support.
    """
    if utilisation.bram is None and utilisation.uram is None:
        return None
    return BRAM18_KIB * (utilisation.bram or 0) + URAM_KIB * (utilisation.uram or 0)


def used(utilisation: Utilisation, resource: Resource) -> float | None:
    """What ``utilisation`` says about ``resource``, derived or read off."""
    if resource is Resource.RAM:
        return ram_kib(utilisation)
    return getattr(utilisation, resource.value)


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
    #: Whether the built accelerator reaches off-chip -- weights streamed from
    #: DDR or HBM, or a layer whose ``mem_mode`` puts its memory outside it.
    #: :class:`SimulationPredictsBoard` is withdrawn when it does: rtlsim drives
    #: those interfaces from a model of memory the card does not have.
    external_memory: bool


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
# One enumeration, because there is now one body of evidence. The split into a
# build set and a board set was a split between two machines that held
# different things; the archive is what both legs write into, so a hypothesis
# says which result sets it needs (:data:`lib.archive.REQUIRES`) rather than
# which machine it belongs to.


@dataclass(frozen=True)
class FpsTarget:
    """The simulated cycles per frame are inside the budget the spec asked for.

    No payload: the budget is ``cycleBudget`` of the archive's own
    :class:`~lib.archive.Facts`, which is where the target the build was
    configured with ends up. Carrying it on the claim instead would let a
    verdict be reached against a budget no build was ever held to.
    """


@dataclass(frozen=True)
class AnalyticPredictsThroughput:
    """The estimate's cycles per frame are the simulation's."""


@dataclass(frozen=True)
class AnalyticPredictsLatency:
    """The estimate's fill cycles are the simulation's.

    Apart from throughput, because the two are estimated by different
    arithmetic: ``max_cycles`` is the slowest layer and
    ``critical_path_cycles`` is the sum along the path. A design can get one
    right and the other wrong, and both verdicts are worth having.
    """


@dataclass(frozen=True)
class AnalyticPredictsUtilisation:
    resource: Resource


@dataclass(frozen=True)
class SimulationSemanticConservation:
    pass


@dataclass(frozen=True)
class SimulationPredictsBoard:
    pass


@dataclass(frozen=True)
class BoardSemanticConservation:
    pass


Hypothesis = (
    FpsTarget | AnalyticPredictsThroughput | AnalyticPredictsLatency
    | AnalyticPredictsUtilisation | SimulationSemanticConservation
    | SimulationPredictsBoard | BoardSemanticConservation
)

#: Every hypothesis the suite makes, in the order they are stated in the
#: specification, with the three resource claims spelled out. The report is a
#: record of all of them -- one that listed only the ones an archive could
#: decide would not say what it was silent about.
HYPOTHESES: tuple[Hypothesis, ...] = (
    FpsTarget(),
    AnalyticPredictsThroughput(),
    AnalyticPredictsLatency(),
    *(AnalyticPredictsUtilisation(resource) for resource in Resource),
    SimulationSemanticConservation(),
    SimulationPredictsBoard(),
    BoardSemanticConservation(),
)


def name(hypothesis: Hypothesis) -> str:
    """What a hypothesis is called in the report, parameters and all.

    Derived from the class rather than tabled beside it: a name that has to be
    maintained in a second place is a name that can disagree with the claim it
    is for.
    """
    spelled = re.sub(r"(?<!^)(?=[A-Z])", "_", type(hypothesis).__name__).lower()
    params = [str(getattr(field, "value", field)) for field in astuple(hypothesis)]
    return ":".join([spelled] + params)

# --- what was compared ------------------------------------------------------
#
# The sentence is derived from the numbers rather than stored beside them: the
# report is parsed as well as read, and a consumer that has to pull "estimated
# 1572864 cycles/frame" back out of prose is reading a format nobody declared.

#: Which sentence an :class:`Evidence` is said in. A key into :data:`_PHRASING`
#: rather than the template itself, so what crosses to the card and into the
#: report is a short name and not a format string.
FPS_TARGET = "fps_target"
ANALYTIC_CYCLES = "analytic_cycles"
UTILISATION = "utilisation"
BOARD_CYCLES = "board_cycles"
FRAME_DRIFT = "frame_drift"

#: ``phrasing -> (number format, template)``. The one place a verdict is put
#: into words, so :func:`render` has no branches and the prose cannot drift
#: from the numbers under it. A template may name ``measured``, ``reference``,
#: ``drift``, ``unit``, ``tolerance``, ``tolerance_pct`` and ``note``.
_PHRASING = {
    FPS_TARGET: ("%d", "{measured} {unit} simulated, {reference} allowed"),
    ANALYTIC_CYCLES: ("%d", "estimated {measured} {unit}, simulated {reference} ({drift})"),
    UTILISATION: ("%g", "{unit}: estimated {measured}, built {reference} ({drift})"),
    BOARD_CYCLES: (
        "%d",
        "simulated {reference} {unit}, measured {measured} ({drift}); {note}",
    ),
    FRAME_DRIFT: ("%.3g", "{note}: worst {unit} {measured}, allowed {tolerance}"),
}


@dataclass(frozen=True)
class Evidence:
    """The numbers that decided a hypothesis, and the name of how to say them.

    ``reference`` is the yardstick -- the denominator :func:`within` divides by
    -- and ``measured`` the quantity under test. Which side is which decides
    every borderline verdict, so it is a field and not a convention.

    ``note`` is what is context rather than claim: the fmax a utilisation was
    signed off at, the frames two sides differed on, the estimate a board
    measurement is read beside. It is said in the sentence where the sentence
    asks for it and carried in the record either way.
    """

    phrasing: str
    measured: float | None = None
    reference: float | None = None
    unit: str = ""
    tolerance: float | None = None
    note: str = ""


def render(evidence: Evidence) -> str:
    """The evidence as the one line a reader of the report sees."""
    number, template = _PHRASING[evidence.phrasing]

    def shown(value: float | None) -> str:
        return "n/a" if value is None else number % value

    comparable = evidence.measured is not None and evidence.reference is not None
    return template.format(
        measured=shown(evidence.measured),
        reference=shown(evidence.reference),
        drift=drift(evidence.measured, evidence.reference) if comparable else "n/a",
        unit=evidence.unit,
        tolerance=shown(evidence.tolerance),
        tolerance_pct="n/a" if evidence.tolerance is None else "%g" % (100.0 * evidence.tolerance),
        note=evidence.note,
    )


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
#: :class:`FpsTarget` has none: ``target_fps`` is a floor the design either
#: reaches or does not, and a tolerance on it would only restate the floor.
ANALYTIC_TOL = 0.10
UTILISATION_TOL = 0.10
SEMANTIC_TOL = 0.10
HARDWARE_TOL = 0.05


def within(measured: float, reference: float, tolerance: float) -> bool:
    return abs(measured - reference) <= tolerance * abs(reference)


def drift(measured: float, reference: float) -> str:
    """``measured`` as a signed percentage of ``reference``, for the evidence."""
    return "%+.1f%%" % (100.0 * (measured - reference) / reference) if reference else "n/a"


def differing_frames(left: Outputs, right: Outputs, tolerance: float = 0.0) -> list[int] | None:
    """The frames the two sides disagree on, or ``None`` if they are not comparable.

    The count first: ``zip`` would otherwise hide a short side, and two frames
    that agree out of three claimed is not conservation.

    ``right`` is the reference: an element agrees when it is within ``tolerance``
    *of it*, so the asymmetric argument order is the claim's own. The default is
    exact, which is what the board is held to -- it was given rtlsim's own
    frames to reproduce, not to approximate.
    """
    if len(left) != len(right):
        return None
    return [
        frame
        for frame, (one, other) in enumerate(zip(left, right))
        if one.shape != other.shape
        or not np.allclose(one, other, rtol=tolerance, atol=0.0)
    ]


def max_relative_drift(left: Outputs, right: Outputs) -> float | None:
    """The worst elementwise ``|l - r| / |r|`` across the frames.

    Exactly the quantity ``np.allclose(rtol=tol, atol=0.0)`` thresholds, so the
    two semantic hypotheses can state how far apart the frames were without the
    number moving a verdict :func:`differing_frames` already decided.

    ``None`` where the two sides are not comparable at all -- a different number
    of frames, or a frame of a different shape -- which is what that function
    returns ``None`` for. ``inf`` where a reference element is zero and the
    other side's is not, which is what ``allclose`` makes of it too.
    """
    if len(left) != len(right):
        return None
    worst = 0.0
    for one, other in zip(left, right):
        if one.shape != other.shape:
            return None
        reference, delta = np.abs(other), np.abs(one - other)
        with np.errstate(divide="ignore", invalid="ignore"):
            relative = np.where(
                reference != 0, delta / np.where(reference != 0, reference, 1.0),
                np.where(delta != 0, np.inf, 0.0),
            )
        if relative.size:
            worst = max(worst, float(relative.max()))
    return worst


# --- crossing to the board -------------------------------------------------

#: What :func:`dump_results` writes and :func:`load_results` expects.
RESULTS_DIR = "results"


def dump_outputs(path: str, outputs: Outputs) -> None:
    np.savez(path, *outputs)


def load_outputs(path: str) -> Outputs:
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
        dump_outputs(os.path.join(directory, "%s.npz" % name), result.outputs)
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
            outputs=load_outputs(os.path.join(directory, "analytic.npz")),
        ),
        SimulationResult(
            cycles=Cycles(**simulation["cycles"]),
            outputs=load_outputs(os.path.join(directory, "simulation.npz")),
        ),
        HardwareResult(
            utilisation=Utilisation(**hardware["utilisation"]),
            achieved_clock_mhz=hardware["achieved_clock_mhz"],
            wns_ns=hardware["wns_ns"],
            external_memory=hardware["external_memory"],
        ),
    )
