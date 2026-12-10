# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""One verdict per hypothesis, from one archive.

Every hypothesis is a claim about what is in an archive, so there is one
evaluator and not two. It used to be split: the build host held three result
sets and the card held the fourth, so the five hypotheses that need both could
be reached from neither. The archive is what both legs write into, which is
what lets ``evaluate`` take the whole of the evidence and a claim about it.

``judge`` is that over all nine, written down. The report it leaves is the
whole of what this suite offers whatever parses it next -- a plotter, a
dashboard, somebody's notebook -- which is why it carries the numbers that
decided each verdict and not only the sentence they were said in.

Nothing here imports FINN, but nothing here is carried to the card either: the
card measures and the repo judges, so one set of tolerances applies across a
run even when the archive it is judging travelled with an older copy of them.
"""

import json
import os
from dataclasses import asdict

from .archive import (
    Archive,
    Artifact,
    Kind,
    ResultSet,
    analytic,
    board,
    cycle_budget,
    facts,
    hardware,
    missing,
    present,
    simulation,
    write_manifest,
)
from .report import (
    ANALYTIC_CYCLES,
    ANALYTIC_TOL,
    BOARD_CYCLES,
    FPS_TARGET,
    FRAME_DRIFT,
    HARDWARE_TOL,
    SEMANTIC_TOL,
    UTILISATION,
    UTILISATION_TOL,
    Agreed,
    AnalyticPredictsLatency,
    AnalyticPredictsThroughput,
    AnalyticPredictsUtilisation,
    BoardSemanticConservation,
    Evidence,
    Failed,
    FpsTarget,
    HYPOTHESES,
    Hypothesis,
    Outcome,
    Produced,
    Refuted,
    SimulationPredictsBoard,
    SimulationSemanticConservation,
    Stage,
    StageFailed,
    Verdict,
    differing_frames,
    max_relative_drift,
    name,
    render,
    require,
    used,
    within,
)

REPORT_PATH = "report.json"


def _semantic(left, right, tolerance: float, sides: tuple[str, str]) -> tuple[Evidence, bool]:
    """The two conservation claims: the same comparison over different frames.

    The drift is the quantity, so what the frames *were* -- how many, and which
    ones differed -- goes in the note. A verdict that says only "0.2 drift" does
    not distinguish a design that is slightly wrong from one that produced two
    frames where three were asked for.
    """
    differ = differing_frames(left, right, tolerance)
    if differ is None:
        note = "%d %s frames, %d %s" % (len(left), sides[0], len(right), sides[1])
    elif differ:
        note = "%s and %s differ on frames %s" % (sides[0], sides[1], differ)
    else:
        note = "%d frames, %s against %s" % (len(right), sides[0], sides[1])
    evidence = Evidence(
        FRAME_DRIFT,
        measured=max_relative_drift(left, right),
        unit="relative drift",
        tolerance=tolerance,
        note=note,
    )
    return evidence, differ == []


def _context(stage: Stage, phrase) -> list[str]:
    """``phrase`` of a result set this claim is not made against, or nothing.

    Evidence carries context beyond the two numbers under test -- what the
    estimate said, what the design was signed off at -- and a set that is
    absent should cost the sentence a clause, not the hypothesis a verdict.
    """
    return [] if isinstance(stage, Failed) else [phrase(stage.value)]


def evaluate(hypothesis: Hypothesis, archive: Archive) -> Stage[Outcome]:
    """What ``archive`` says about one hypothesis, and the numbers that said it.

    ``Stage``, not a bare ``Outcome``: "the estimate would not read" is not a
    refutation of what the estimate predicts, and the two must not report the
    same way. Every path through here states the comparison in the evidence,
    agreed or not -- a verdict nobody can check the arithmetic of is not worth
    carrying into the report.

    The result sets are read per arm rather than up front, so a hypothesis is
    never withdrawn for want of evidence no claim of its own needed.
    """

    def verdict(evidence: Evidence, agreed: bool) -> Stage[Outcome]:
        return Produced(Agreed(evidence) if agreed else Refuted(evidence))

    def cycle_claim(field: str, unit: str) -> Stage[Outcome]:
        """The estimate against the simulation on one of the three cycle counts."""
        estimated = getattr(require(analytic(archive)).cycles, field)
        simulated = getattr(require(simulation(archive)).cycles, field)
        return verdict(
            Evidence(
                ANALYTIC_CYCLES,
                measured=estimated,
                reference=simulated,
                unit=unit,
                tolerance=ANALYTIC_TOL,
            ),
            within(estimated, simulated, ANALYTIC_TOL),
        )

    absent = missing(hypothesis, archive)
    if absent:
        return Failed(
            "%s needs a %s result, which this archive has not got"
            % (name(hypothesis), " and ".join(gap.value for gap in absent))
        )

    try:
        match hypothesis:
            case FpsTarget():
                budget = cycle_budget(require(facts(archive)))
                reached = require(simulation(archive)).cycles.steady_state
                return verdict(
                    Evidence(FPS_TARGET, measured=reached, reference=budget, unit="cycles/frame"),
                    reached <= budget,
                )

            case AnalyticPredictsThroughput():
                return cycle_claim("steady_state", "cycles/frame")

            case AnalyticPredictsLatency():
                return cycle_claim("latency", "cycles of latency")

            case AnalyticPredictsUtilisation(resource):
                built = require(hardware(archive))
                estimated = used(require(analytic(archive)).utilisation, resource)
                synthesised = used(built.utilisation, resource)
                if estimated is None or synthesised is None:
                    raise StageFailed(
                        "%s: estimated %s, built %s" % (resource.value, estimated, synthesised)
                    )
                return verdict(
                    Evidence(
                        UTILISATION,
                        measured=estimated,
                        reference=synthesised,
                        unit=resource.value,
                        tolerance=UTILISATION_TOL,
                        note="fmax %.1f MHz (WNS %.3f ns)"
                        % (built.achieved_clock_mhz, built.wns_ns),
                    ),
                    within(estimated, synthesised, UTILISATION_TOL),
                )

            case SimulationSemanticConservation():
                evidence, agreed = _semantic(
                    require(analytic(archive)).outputs,
                    require(simulation(archive)).outputs,
                    SEMANTIC_TOL,
                    ("cppsim", "rtlsim"),
                )
                return verdict(evidence, agreed)

            case SimulationPredictsBoard():
                # Both sides are cycle counts, so neither fmax nor WNS enters
                # the comparison -- they are reported as what the design was
                # signed off at and with. Converting either side to a frequency
                # would mix that out-of-context fmax with the clock the shell
                # actually implements, and be wrong in both directions.
                measured = require(board(archive)).cycles.steady_state
                predicted = require(simulation(archive)).cycles.steady_state
                evidence = Evidence(
                    BOARD_CYCLES,
                    measured=measured,
                    reference=predicted,
                    unit="cycles/frame",
                    tolerance=HARDWARE_TOL,
                    # Context, not claim, so it is assembled from whatever is
                    # there: this hypothesis needs the simulation and the board
                    # and must not be withdrawn for want of either other set.
                    note=", ".join(
                        _context(
                            analytic(archive),
                            lambda result: "estimated %d" % result.cycles.steady_state,
                        )
                        + _context(
                            hardware(archive),
                            lambda result: "fmax %.1f MHz (WNS %.3f ns)"
                            % (result.achieved_clock_mhz, result.wns_ns),
                        )
                    ),
                )
                # The one claim a design can take itself out of. rtlsim drives
                # a design's external memory interfaces from a model with no
                # contention, no refresh and no other master on the bus, so for
                # a design that reaches off-chip the simulated count is not a
                # prediction of the card's and there is nothing to refute.
                if require(facts(archive)).external_memory:
                    return Failed(
                        "the design reaches off-chip, which rtlsim does not model: "
                        + render(evidence)
                    )
                return verdict(evidence, within(measured, predicted, HARDWARE_TOL))

            case BoardSemanticConservation():
                # Exact, and not withdrawn with the throughput claim above:
                # where the weights were read from has no bearing on what the
                # card computed.
                evidence, agreed = _semantic(
                    require(board(archive)).outputs,
                    require(simulation(archive)).outputs,
                    0.0,
                    ("the board", "rtlsim"),
                )
                return verdict(evidence, agreed)

    except StageFailed as unreadable:
        return Failed(str(unreadable))

    raise ValueError("no such hypothesis: %r" % (hypothesis,))


def _said(outcome: Stage[Outcome]) -> dict:
    """One verdict as a record: the state, the sentence, and the numbers.

    Both, because the report is parsed as well as read. A consumer that has to
    pull "estimated 1572864 cycles/frame" back out of prose is reading a format
    nobody declared.
    """
    if isinstance(outcome, Failed):
        return {"state": "failed", "said": outcome.reason}
    return {
        "state": "agreed" if isinstance(outcome.value, Agreed) else "refuted",
        "said": render(outcome.value.evidence),
        "evidence": asdict(outcome.value.evidence),
    }


def verdicts(archive: Archive) -> list[Verdict[Hypothesis]]:
    """Every hypothesis against this archive, decided or withdrawn."""
    return [Verdict(hypothesis, evaluate(hypothesis, archive)) for hypothesis in HYPOTHESES]


def judge(archive: Archive) -> str:
    """Write ``report.json`` into the archive and declare it. Returns its path.

    Nine entries whatever the archive holds: a report that listed only the
    hypotheses it could decide would be silent about the ones it could not, and
    "the card has not run" is a thing the record has to say rather than omit.
    """
    known = facts(archive)
    held = present(archive)
    payload = {
        "facts": None if isinstance(known, Failed) else asdict(known.value),
        "present": [result.value for result in ResultSet if result in held],
        "verdicts": [
            {"hypothesis": name(verdict.hypothesis)} | _said(verdict.outcome)
            for verdict in verdicts(archive)
        ],
    }
    path = os.path.join(archive.root, REPORT_PATH)
    with open(path, "w") as out:
        json.dump(payload, out, indent=2, sort_keys=False)
    write_manifest(archive.root, "judge", {Artifact(Kind.REPORT): Produced(REPORT_PATH)})
    return path
