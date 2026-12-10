# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The travelling archive: one directory per spec, and what is in it.

Three legs write into it and none of them edits another's work. The build host
ingests a finished FINN build; the machine holding the card adds what the card
measured; whichever machine has both judges. Each declares what it wrote in a
manifest fragment of its own -- ``manifest.build.json``, ``manifest.board.json``
-- and resolution is the union of the fragments, so "nobody owed this" and "this
was owed and did not appear" do not read the same.

A missing artifact is *declared* ``Failed``, never omitted. Two fragments
declaring the same artifact is a failure too, not last-writer-wins: the legs
have disjoint jobs and an overlap means one of them ran against a build it was
not given.

Like :mod:`lib.report`, and for the same reason, nothing here imports FINN:
this module is copied into the archive and runs on a machine that has none.
"""

import json
import os
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Callable, Mapping, TypeVar

from .report import (
    AnalyticPredictsLatency,
    AnalyticPredictsThroughput,
    AnalyticPredictsUtilisation,
    AnalyticResult,
    BoardResult,
    BoardSemanticConservation,
    Cycles,
    Failed,
    FpsTarget,
    HardwareResult,
    Produced,
    SimulationPredictsBoard,
    SimulationResult,
    SimulationSemanticConservation,
    Stage,
    StageFailed,
    Utilisation,
    dump_outputs,
    load_outputs,
    require,
)

T = TypeVar("T")

#: A path from the archive root, always. Nothing in a manifest is absolute: the
#: archive is carried between machines and an absolute path would name a
#: directory on whichever one wrote it.
RelPath = str


# --- what an archive can hold ----------------------------------------------


class Kind(Enum):
    """Every artifact an archive can hold, named once.

    The value is the manifest key, so the enumeration is the schema: a key no
    member spells is a fragment written by something that is not this suite.
    """

    FACTS = "facts"
    REPORT = "report"

    # the FINN reports, copied verbatim into evidence/ so a verdict can be
    # re-derived from what the build actually wrote
    ESTIMATE_NETWORK_PERFORMANCE = "estimate_network_performance"
    ESTIMATE_LAYER_RESOURCES = "estimate_layer_resources"
    RTLSIM_PERFORMANCE = "rtlsim_performance"
    POST_SYNTH_RESOURCES = "post_synth_resources"
    OOC_SYNTH_AND_TIMING = "ooc_synth_and_timing"
    EXTERNAL_MEMORY = "external_memory"
    REFERENCE_OUTPUT = "reference_output"
    #: Parameterised by verification step and frame index.
    VERIFICATION_OUTPUT = "verification_output"

    # the result sets, parsed out of the evidence above
    ANALYTIC_CYCLES = "analytic_cycles"
    ANALYTIC_UTILISATION = "analytic_utilisation"
    ANALYTIC_OUTPUTS = "analytic_outputs"
    SIMULATION_CYCLES = "simulation_cycles"
    SIMULATION_OUTPUTS = "simulation_outputs"
    HARDWARE_UTILISATION = "hardware_utilisation"
    BOARD_CYCLES = "board_cycles"
    BOARD_OUTPUTS = "board_outputs"
    BOARD_RUN = "board_run"

    # what the card is programmed and driven from; pruned on the way back
    DEPLOYMENT_BITSTREAM = "deployment_bitstream"
    DEPLOYMENT_HANDOFF = "deployment_handoff"
    DEPLOYMENT_RUNTIME = "deployment_runtime"
    DEPLOYMENT_CONFIG = "deployment_config"
    DEPLOYMENT_REFERENCE = "deployment_reference"


@dataclass(frozen=True)
class Artifact:
    """One thing in the archive: a :class:`Kind` and what distinguishes it.

    ``params`` is empty for all but the verification frames, of which there is
    one per step per frame. Frozen and hashable, so a manifest is a map.
    """

    kind: Kind
    params: tuple[str, ...] = ()


def key(artifact: Artifact) -> str:
    """The artifact as the string a manifest is keyed by."""
    return ":".join((artifact.kind.value,) + artifact.params)


def parse_key(text: str) -> Artifact:
    kind, *params = text.split(":")
    return Artifact(Kind(kind), tuple(params))


def verification_output(step: str, frame: int) -> Artifact:
    return Artifact(Kind.VERIFICATION_OUTPUT, (step, str(frame)))


#: ``Artifact -> Stage RelPath``. One leg's declaration of what it wrote, and
#: of what it owed and could not write.
Manifest = dict[Artifact, Stage[RelPath]]

FRAGMENT = re.compile(r"manifest\.([a-z]+)\.json")


def fragment_name(leg: str) -> str:
    return "manifest.%s.json" % leg


def _entry(stage: Stage[RelPath]) -> dict:
    if isinstance(stage, Failed):
        return {"failed": stage.reason}
    return {"produced": stage.value}


def _stage(entry: Mapping) -> Stage[RelPath]:
    return Failed(entry["failed"]) if "failed" in entry else Produced(entry["produced"])


def dump_manifest(manifest: Manifest) -> dict:
    """One leg's declaration as the JSON object a fragment file holds.

    Apart from :func:`write_manifest` because :func:`lib.pack.pack` writes a
    fragment it has rewritten straight into a zip, without that rewrite ever
    landing on the disk it was read from.
    """
    return {key(artifact): _entry(stage) for artifact, stage in manifest.items()}


def write_manifest(root: str, leg: str, manifest: Manifest) -> str:
    """``root/manifest.<leg>.json``, written whole or not at all.

    Via a temporary and :func:`os.replace`: a reader that found a half-written
    fragment would see artifacts missing that the leg did produce, which is the
    one thing a manifest exists to rule out.
    """
    path = os.path.join(root, fragment_name(leg))
    payload = dump_manifest(manifest)
    temporary = path + ".tmp"
    with open(temporary, "w") as out:
        json.dump(payload, out, indent=2, sort_keys=True)
    os.replace(temporary, path)
    return path


def read_manifest(path: str) -> Manifest:
    with open(path) as source:
        payload = json.load(source)
    return {parse_key(text): _stage(entry) for text, entry in payload.items()}


# --- the archive -----------------------------------------------------------


@dataclass(frozen=True)
class Archive:
    """A directory, and every leg's declaration of what it put there.

    Resolution is the union of the fragments. They are kept apart rather than
    merged at load so a conflict can name the two legs that disagreed, and so
    that nothing can write through one leg's declaration into another's.
    """

    root: str
    fragments: Mapping[str, Manifest] = field(default_factory=dict)


def open_archive(root: str) -> Archive:
    """Every ``manifest.<leg>.json`` in ``root``, read as one archive."""
    if not os.path.isdir(root):
        raise FileNotFoundError("%s is not an archive directory" % root)
    fragments = {}
    for entry in sorted(os.listdir(root)):
        found = FRAGMENT.fullmatch(entry)
        if found:
            fragments[found.group(1)] = read_manifest(os.path.join(root, entry))
    return Archive(root, fragments)


def resolve(archive: Archive, artifact: Artifact) -> Stage[str]:
    """Where ``artifact`` is, as an absolute path, or why it is not there.

    Four ways to fail, and they are not the same thing: nothing declared it,
    the leg that owed it declared that it could not write it, it was declared
    and the file is absent, or two legs declared it and the archive is a merge
    of builds that were never the same build.
    """
    name = key(artifact)
    declared = [
        (leg, fragment[artifact])
        for leg, fragment in sorted(archive.fragments.items())
        if artifact in fragment
    ]
    if not declared:
        return Failed("no leg declares %s" % name)
    if len(declared) > 1:
        return Failed(
            "%s is declared by %s: this archive merges two builds"
            % (name, " and ".join(leg for leg, _ in declared))
        )
    leg, stage = declared[0]
    if isinstance(stage, Failed):
        return Failed("%s: %s" % (name, stage.reason))
    path = os.path.join(archive.root, stage.value)
    if not os.path.exists(path):
        return Failed("the %s leg declared %s at %s, which is not there" % (leg, name, stage.value))
    return Produced(path)


# --- what is neither estimate nor measurement -------------------------------

#: Bumped when :class:`Facts` changes shape. An archive from before a change is
#: refused by name rather than read as though the fields still meant what they
#: did.
SCHEMA = 1

FACTS_PATH = "facts.json"

#: Where the copied FINN reports and the card's programming files live inside
#: the archive. Here rather than in :mod:`lib.result`, which imports FINN: the
#: card reads the second of these and has none.
EVIDENCE_DIR = "evidence"
DEPLOYMENT_DIR = "deployment"


@dataclass(frozen=True)
class Facts:
    """What the archive knows that no result set measured or estimated.

    ``external_memory`` is here rather than on :class:`HardwareResult` because
    it is a property of the design the build read off the graph, not a number
    synthesis produced -- and the card needs it without needing the synthesis
    report it happened to be written beside.
    """

    name: str
    board: str
    clock_period_ns: float
    target_fps: int
    batch: int
    external_memory: bool
    build_id: str
    suite_commit: str | None = None


def cycle_budget(facts: Facts) -> float:
    """The per-frame cycle budget ``target_fps`` asks for, at the device clock.

    Derived and never stored: a budget written down beside the clock period and
    the target it is computed from is a third number that can disagree with
    them.
    """
    return 1.0e9 / (facts.clock_period_ns * facts.target_fps)


def write_facts(root: str, facts: Facts) -> str:
    path = os.path.join(root, FACTS_PATH)
    with open(path, "w") as out:
        json.dump({"schema": SCHEMA} | asdict(facts), out, indent=2)
    return path


def read_facts(path: str) -> Facts:
    with open(path) as source:
        payload = json.load(source)
    schema = payload.pop("schema", None)
    if schema != SCHEMA:
        raise ValueError("facts.json is schema %r, this suite reads %d" % (schema, SCHEMA))
    return Facts(**payload)


# --- the result sets --------------------------------------------------------


class ResultSet(Enum):
    """The four bodies of evidence, as the hypotheses name them."""

    ANALYTIC = "analytic"
    SIMULATION = "simulation"
    HARDWARE = "hardware"
    BOARD = "board"


#: What each result set is made of. A set is present when every one of its
#: artifacts resolves; one of them failing is the set failing, because a
#: half-read result is not a weaker result, it is a reason to say nothing.
CONTENTS = {
    ResultSet.ANALYTIC: (
        Artifact(Kind.ANALYTIC_CYCLES),
        Artifact(Kind.ANALYTIC_UTILISATION),
        Artifact(Kind.ANALYTIC_OUTPUTS),
    ),
    ResultSet.SIMULATION: (
        Artifact(Kind.SIMULATION_CYCLES),
        Artifact(Kind.SIMULATION_OUTPUTS),
    ),
    ResultSet.HARDWARE: (Artifact(Kind.HARDWARE_UTILISATION),),
    ResultSet.BOARD: (Artifact(Kind.BOARD_CYCLES), Artifact(Kind.BOARD_OUTPUTS)),
}

#: Which result sets a hypothesis is a claim over. The matrix the suite was
#: specified by, as code: a hypothesis whose sets are not all in the archive
#: has no verdict to give, and saying so by table means no arm of
#: :func:`lib.judge.evaluate` can quietly disagree with the specification.
#:
#: The three analytic claims name ``BOARD`` because the design they are about
#: is the one the card ran: the estimate is held to the simulation, but the
#: evidence is not complete until it says what the card went on to measure.
REQUIRES = {
    FpsTarget: (ResultSet.ANALYTIC, ResultSet.SIMULATION, ResultSet.BOARD),
    AnalyticPredictsThroughput: (ResultSet.ANALYTIC, ResultSet.SIMULATION, ResultSet.BOARD),
    AnalyticPredictsLatency: (ResultSet.ANALYTIC, ResultSet.SIMULATION, ResultSet.BOARD),
    AnalyticPredictsUtilisation: (ResultSet.ANALYTIC, ResultSet.HARDWARE),
    SimulationSemanticConservation: (ResultSet.ANALYTIC, ResultSet.SIMULATION),
    SimulationPredictsBoard: (ResultSet.SIMULATION, ResultSet.BOARD),
    BoardSemanticConservation: (ResultSet.SIMULATION, ResultSet.BOARD),
}


def requires(hypothesis) -> tuple[ResultSet, ...]:
    return REQUIRES[type(hypothesis)]


def present(archive: Archive) -> set[ResultSet]:
    """The result sets this archive can actually produce."""
    return {
        result_set
        for result_set, contents in CONTENTS.items()
        if all(isinstance(resolve(archive, part), Produced) for part in contents)
    }


def declared(archive: Archive, result_set: ResultSet) -> bool:
    """Whether any leg claimed to have written this set, however it read.

    Weaker than :func:`present` on purpose. "Nobody wrote a board result" and
    "the board result is there and would not parse" are different things to
    report, and a hypothesis that collapsed them would answer a build with a
    broken estimate the way it answers a card that has not run yet.
    """
    return any(
        any(part in fragment for fragment in archive.fragments.values())
        for part in CONTENTS[result_set]
    )


def missing(hypothesis, archive: Archive) -> list[ResultSet]:
    """What ``hypothesis`` needs and no leg of this archive wrote, in matrix order.

    Declaration, not resolution: a set that was written and will not read is
    reported by the reader that could not read it, naming what went wrong,
    rather than by this.
    """
    return [
        result_set
        for result_set in requires(hypothesis)
        if not declared(archive, result_set)
    ]


# --- writers ----------------------------------------------------------------
#
# Beside the readers rather than in the leg that calls them: ingest writes the
# build's three sets and the card writes the fourth, on two machines, and a
# format spelled in two places is a format that will come apart.


def _write_json(root: str, where: RelPath, payload) -> RelPath:
    path = os.path.join(root, where)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as out:
        json.dump(payload, out, indent=2)
    return where


def _write_outputs(root: str, where: RelPath, outputs) -> RelPath:
    path = os.path.join(root, where)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dump_outputs(path, outputs)
    return where


def dump_analytic(root: str, result: AnalyticResult) -> Manifest:
    return {
        Artifact(Kind.ANALYTIC_CYCLES): Produced(
            _write_json(root, "analytic/cycles.json", asdict(result.cycles))
        ),
        Artifact(Kind.ANALYTIC_UTILISATION): Produced(
            _write_json(root, "analytic/utilisation.json", asdict(result.utilisation))
        ),
        Artifact(Kind.ANALYTIC_OUTPUTS): Produced(
            _write_outputs(root, "analytic/cppsim_outputs.npz", result.outputs)
        ),
    }


def dump_simulation(root: str, result: SimulationResult) -> Manifest:
    return {
        Artifact(Kind.SIMULATION_CYCLES): Produced(
            _write_json(root, "simulation/cycles.json", asdict(result.cycles))
        ),
        Artifact(Kind.SIMULATION_OUTPUTS): Produced(
            _write_outputs(root, "simulation/outputs.npz", result.outputs)
        ),
    }


def dump_hardware(root: str, result: HardwareResult) -> Manifest:
    """``external_memory`` is not written here; it is a fact, and lives there."""
    return {
        Artifact(Kind.HARDWARE_UTILISATION): Produced(
            _write_json(
                root,
                "hardware/utilisation.json",
                {
                    "utilisation": asdict(result.utilisation),
                    "achieved_clock_mhz": result.achieved_clock_mhz,
                    "wns_ns": result.wns_ns,
                },
            )
        ),
    }


def dump_board(root: str, result: BoardResult, run: dict) -> Manifest:
    """What the card measured, and what it was measured under."""
    return {
        Artifact(Kind.BOARD_CYCLES): Produced(
            _write_json(root, "board/cycles.json", asdict(result.cycles))
        ),
        Artifact(Kind.BOARD_OUTPUTS): Produced(
            _write_outputs(root, "board/outputs.npz", result.outputs)
        ),
        Artifact(Kind.BOARD_RUN): Produced(_write_json(root, "board/run.json", run)),
    }


# --- readers ----------------------------------------------------------------


def _json(path: str) -> dict:
    with open(path) as source:
        return json.load(source)


def _reading(what: str, read: Callable[[], T]) -> Stage[T]:
    """One result set, or the reason it is not one.

    Every way a result can fail to read -- undeclared, declared and absent,
    present and malformed -- arrives here as an exception and leaves as a
    ``Failed`` naming ``what`` could not be read, so one unreadable set never
    costs the others their verdicts.
    """
    try:
        return Produced(read())
    except (StageFailed, OSError, ValueError, KeyError, TypeError) as absent:
        return Failed("%s: %s" % (what, absent))


def _at(archive: Archive, kind: Kind) -> str:
    return require(resolve(archive, Artifact(kind)))


def facts(archive: Archive) -> Stage[Facts]:
    return _reading("the facts", lambda: read_facts(_at(archive, Kind.FACTS)))


def analytic(archive: Archive) -> Stage[AnalyticResult]:
    def read() -> AnalyticResult:
        return AnalyticResult(
            cycles=Cycles(**_json(_at(archive, Kind.ANALYTIC_CYCLES))),
            utilisation=Utilisation(**_json(_at(archive, Kind.ANALYTIC_UTILISATION))),
            outputs=load_outputs(_at(archive, Kind.ANALYTIC_OUTPUTS)),
        )

    return _reading("the analytic result", read)


def simulation(archive: Archive) -> Stage[SimulationResult]:
    def read() -> SimulationResult:
        return SimulationResult(
            cycles=Cycles(**_json(_at(archive, Kind.SIMULATION_CYCLES))),
            outputs=load_outputs(_at(archive, Kind.SIMULATION_OUTPUTS)),
        )

    return _reading("the simulation result", read)


def hardware(archive: Archive) -> Stage[HardwareResult]:
    """The synthesised design, with the one fact about it that is not synthesis'.

    ``external_memory`` comes off ``facts.json`` rather than out of
    ``hardware/``: the build read it off the graph long before Vivado ran, and
    the hypothesis it withdraws is the card's, which has no synthesis report.
    """

    def read() -> HardwareResult:
        payload = _json(_at(archive, Kind.HARDWARE_UTILISATION))
        return HardwareResult(
            utilisation=Utilisation(**payload["utilisation"]),
            achieved_clock_mhz=float(payload["achieved_clock_mhz"]),
            wns_ns=float(payload["wns_ns"]),
            external_memory=require(facts(archive)).external_memory,
        )

    return _reading("the hardware result", read)


def board(archive: Archive) -> Stage[BoardResult]:
    def read() -> BoardResult:
        return BoardResult(
            cycles=Cycles(**_json(_at(archive, Kind.BOARD_CYCLES))),
            outputs=load_outputs(_at(archive, Kind.BOARD_OUTPUTS)),
        )

    return _reading("the board result", read)


def report(archive: Archive) -> Stage[str]:
    """Where the judged verdicts are, for whatever reads them next.

    The whole of what this suite offers a plotter: a path, reached the way
    every other artifact is reached, so nothing downstream has to know the
    archive's layout to find it.
    """
    return resolve(archive, Artifact(Kind.REPORT))
