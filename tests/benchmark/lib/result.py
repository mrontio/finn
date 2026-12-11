# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""How a finished build is read back off disk, and turned into an archive.

Three results: what FINN *claims* (:class:`~lib.report.AnalyticResult`), what it
*simulates* (:class:`~lib.report.SimulationResult`) and what it *builds*
(:class:`~lib.report.HardwareResult`). Each is read independently and arrives as
a ``Produced`` or a ``Failed``, so a design that does not fit still reports the
rest.

:func:`ingest` is the build leg's one boundary. Every FINN path this suite
knows is spelled in :data:`SOURCES` and :data:`DEPLOYMENT` and nowhere else, so
a missing artifact fails by name, once, here -- and everything downstream
resolves a path out of a manifest rather than reconstructing one.

What those results *are* lives in :mod:`lib.report`, which travels with the
archive. This module is the half that needs a build directory, and so stays on
the machine that has one.
"""

import json
import numpy as np
import os
import re
import shutil
import subprocess
from typing import Any, Callable, Mapping, TypeVar

from finn.builder.build_dataflow_config import VerificationStepType

from .archive import (
    CONTENTS,
    DEPLOYMENT_DIR,
    EVIDENCE_DIR,
    FACTS_PATH,
    Artifact,
    Facts,
    Kind,
    Manifest,
    ResultSet,
    dump_analytic,
    dump_hardware,
    dump_simulation,
    fragment_name,
    key,
    verification_output,
    write_facts,
    write_manifest,
)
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
    StageFailed,
    Utilisation,
    require,
)
from .steps import EXTERNAL_MEMORY_REPORT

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


#: Remove interface layers (e.g. IODMA) from 'top' design
#: when calculating utilisation.
INTERFACE_LAYERS = ("IODMA",)

_PARTITION = re.compile(r"(StreamingDataflowPartition_\d+)_")
def _accelerator(resources: Mapping[str, Any]) -> dict[str, int]:
    """Sum the instances the accelerator is made of, per resource. """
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


#: Where the build leaves each thing the archive carries, relative to the
#: output directory. The one place a FINN path is spelled: FINN writes most of
#: these from its own ~20 steps, so a declaration layer owned by the 2 steps
#: this suite injects would cover a fifth of them. A table read at the boundary
#: covers all of them, and fails by naming the one that is not there.
SOURCES: dict[Artifact, str] = {
    Artifact(Kind.ESTIMATE_NETWORK_PERFORMANCE): "report/estimate_network_performance.json",
    Artifact(Kind.ESTIMATE_LAYER_RESOURCES): "report/estimate_layer_resources.json",
    Artifact(Kind.RTLSIM_PERFORMANCE): "report/rtlsim_performance.json",
    Artifact(Kind.POST_SYNTH_RESOURCES): "report/post_synth_resources.json",
    Artifact(Kind.OOC_SYNTH_AND_TIMING): "report/ooc_synth_and_timing.json",
    Artifact(Kind.EXTERNAL_MEMORY): "report/" + EXTERNAL_MEMORY_REPORT,
    Artifact(Kind.REFERENCE_OUTPUT): "expected_output.npy",
}

# FINN's own names are kept inside ``evidence/``: these are its reports, and
# renaming them would make the archive a thing you need this suite to read.

#: ``verify_<step>_<frame>[_SUCCESS|_FAIL].npy``. The verify steps run inside
#: ``build_dataflow`` and name their output after a comparison against the
#: golden, so no spec can declare these in advance -- which is why this is the
#: one glob in the suite, and why it happens at the boundary and nowhere after.
_VERIFIED = r"verify_%s_(\d+)(_.*)?\.npy"
VERIFICATION_DIR = "verification_output"


def _verification(output_dir: str, step: VerificationStepType) -> list[tuple[int, str]]:
    """The frames ``step`` wrote, by index, in index order.

    Sorted by number and not by name: ``verify_cppsim_10`` sorts before
    ``verify_cppsim_2`` as text, and frame 10 is only the eleventh frame if it
    is read as one.

    A file that is named like a verification output and does not parse as one
    is an error that says which file, rather than a ``ValueError`` from an int
    cast three frames into a concatenation.
    """
    directory = os.path.join(output_dir, VERIFICATION_DIR)
    pattern = re.compile(_VERIFIED % re.escape(step.value))
    found = []
    for entry in sorted(os.listdir(directory)) if os.path.isdir(directory) else []:
        if not entry.startswith("verify_%s_" % step.value):
            continue
        match = pattern.fullmatch(entry)
        if match is None:
            raise ValueError("%s is not a frame this suite can number" % entry)
        found.append((int(match.group(1)), os.path.join(directory, entry)))
    if not found:
        raise FileNotFoundError(os.path.join(directory, "verify_%s_*.npy" % step.value))
    return sorted(found)


def _outputs(frames: list[tuple[int, str]]) -> Outputs:
    """The frames as one result.

    cppsim verifies frame by frame, stitched-IP rtlsim verifies the whole batch
    at once; both read back as N frames, which is what makes the two
    comparable at all.
    """
    return tuple(np.concatenate([np.load(path) for _, path in frames], axis=0))


Resolver = Callable[[Artifact], str]


def _analytic(at: Resolver, outputs: Outputs) -> AnalyticResult:
    performance = _load(at(Artifact(Kind.ESTIMATE_NETWORK_PERFORMANCE)))
    latency = int(performance["critical_path_cycles"])
    steady_state = int(performance["max_cycles"])
    resources = _load(at(Artifact(Kind.ESTIMATE_LAYER_RESOURCES)))["total"]
    return AnalyticResult(
        cycles=Cycles(latency + (N_INPUTS - 1) * steady_state, latency, steady_state),
        utilisation=_utilisation(resources),
        outputs=outputs,
    )


def _simulation(at: Resolver, outputs: Outputs) -> SimulationResult:
    performance = _load(at(Artifact(Kind.RTLSIM_PERFORMANCE)))
    total = int(performance["cycles"])
    latency = int(performance["latency_cycles"])
    # the report gives the span across several frames; the estimate is per frame
    span = int(performance.get("steady_state_cycles", total - latency))
    frames = int(performance.get("steady_state_frames", N_INPUTS - 1))
    return SimulationResult(
        cycles=Cycles(total, latency, round(span / frames)),
        outputs=outputs,
    )


def _hardware(at: Resolver) -> HardwareResult:
    resources = _load(at(Artifact(Kind.POST_SYNTH_RESOURCES)))
    timing = _load(at(Artifact(Kind.OOC_SYNTH_AND_TIMING)))
    return HardwareResult(
        utilisation=_utilisation(_accelerator(resources)),
        achieved_clock_mhz=float(timing["fmax_mhz"]),
        wns_ns=float(timing["WNS"]),
    )


#: What each board backend's shell build leaves behind, relative to the
#: deployment directory, and what each piece *is*. Named here so a half-finished
#: shell build fails by saying which piece is missing, rather than producing a
#: package that dies on the card. Per board, because the runtimes need different
#: things: the V80's compiled bindings are configured by ``xfer_config.txt``,
#: where a PYNQ driver reads the overlay out of the handoff beside the bitstream
#: -- a PDI on the VCK190, a ``.bit`` on the KV260.
DEPLOYMENT: dict[str, dict[Artifact, str]] = {
    "V80": {
        Artifact(Kind.DEPLOYMENT_BITSTREAM): "bitstreams",
        Artifact(Kind.DEPLOYMENT_RUNTIME): "python",
        Artifact(Kind.DEPLOYMENT_CONFIG): os.path.join("config", "xfer_config.txt"),
        Artifact(Kind.DEPLOYMENT_REFERENCE): "reference",
    },
    "VCK190": {
        Artifact(Kind.DEPLOYMENT_BITSTREAM): os.path.join("bitstreams", "finn-accel.pdi"),
        Artifact(Kind.DEPLOYMENT_HANDOFF): os.path.join("bitstreams", "finn-accel.hwh"),
        Artifact(Kind.DEPLOYMENT_RUNTIME): "python",
        Artifact(Kind.DEPLOYMENT_REFERENCE): "reference",
    },
    "KV260_SOM": {
        Artifact(Kind.DEPLOYMENT_BITSTREAM): os.path.join("bitstreams", "finn-accel.bit"),
        Artifact(Kind.DEPLOYMENT_HANDOFF): os.path.join("bitstreams", "finn-accel.hwh"),
        Artifact(Kind.DEPLOYMENT_RUNTIME): "python",
        Artifact(Kind.DEPLOYMENT_REFERENCE): "reference",
    },
    # The same four pieces as the KV260's: two Zynq UltraScale+ cards driven by
    # the same PYNQ runtime owe the same things, and the layouts being equal is
    # a fact about the boards rather than a table shared to save four lines.
    "AUP-ZU3_8GB": {
        Artifact(Kind.DEPLOYMENT_BITSTREAM): os.path.join("bitstreams", "finn-accel.bit"),
        Artifact(Kind.DEPLOYMENT_HANDOFF): os.path.join("bitstreams", "finn-accel.hwh"),
        Artifact(Kind.DEPLOYMENT_RUNTIME): "python",
        Artifact(Kind.DEPLOYMENT_REFERENCE): "reference",
    },
}

#: The same table read as a list of paths, which is all a check for a
#: half-finished shell build needs.
DEPLOYMENT_CONTENTS = {board: tuple(parts.values()) for board, parts in DEPLOYMENT.items()}


def _deployment(output_dir: str, board: str) -> str:
    """The directory ``board``'s backend staged its artifacts into.

    ``deployment``, not ``deploy``: FINN's own ``step_deployment_package``
    writes the latter -- a bitfile and a PYNQ driver -- and a board with a shell
    of its own has no use for either.
    """
    if board not in DEPLOYMENT_CONTENTS:
        raise ValueError("no deployment layout is declared for %s" % board)
    directory = os.path.join(output_dir, DEPLOYMENT_DIR)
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


# --- ingest -----------------------------------------------------------------

_SUITE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _copy(source: str, target: str) -> None:
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if os.path.isdir(source):
        shutil.copytree(source, target, dirs_exist_ok=True)
    else:
        shutil.copy2(source, target)


def _suite_commit() -> str | None:
    """Which revision of this suite read the build, where that is knowable.

    ``Maybe``: the archive is judged by whatever repository has it later, and a
    commit it cannot name is better than one it invents.
    """
    try:
        found = subprocess.run(
            ["git", "-C", _SUITE, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return found.stdout.strip() or None


def _evidence(output_dir: str, root: str) -> Manifest:
    """Copy what the build wrote into ``evidence/``, declaring each either way.

    Never raises: a report that is not there is a result set that will not read,
    and the rest of the build is still worth having. The declaration is what
    makes the difference legible afterwards -- an entry that says why it is not
    there, rather than no entry at all.
    """
    declared: Manifest = {}
    for artifact, source in SOURCES.items():
        where = os.path.join(EVIDENCE_DIR, os.path.basename(source))
        try:
            _copy(os.path.join(output_dir, source), os.path.join(root, where))
        except OSError as absent:
            declared[artifact] = Failed("the build left no %s: %s" % (source, absent))
        else:
            declared[artifact] = Produced(where)
    return declared


def _frames(
    output_dir: str, root: str, step: VerificationStepType, batch: int
) -> tuple[Manifest, Stage[Outputs]]:
    """One verify step's frames: copied, declared one by one, and concatenated.

    The count is checked on the concatenation and not on the files: cppsim
    writes one file per frame and stitched-IP rtlsim writes the batch in one,
    and it is the frames that have to agree for the two to be comparable at all.

    A short run still leaves the frames it did write declared -- those are
    evidence -- and fails only the derived outputs, which are the thing that
    would be wrong.
    """
    manifest: Manifest = {}
    try:
        found = _verification(output_dir, step)
    except (OSError, ValueError) as unreadable:
        return manifest, Failed("the %s verification: %s" % (step.value, unreadable))
    for index, path in found:
        where = os.path.join(EVIDENCE_DIR, VERIFICATION_DIR, os.path.basename(path))
        _copy(path, os.path.join(root, where))
        manifest[verification_output(step.value, index)] = Produced(where)
    outputs = _outputs(found)
    if len(outputs) != batch:
        return manifest, Failed(
            "the %s verification produced %d frames of %d" % (step.value, len(outputs), batch)
        )
    return manifest, Produced(outputs)


def _resolver(root: str, evidence: Manifest) -> Resolver:
    """Read a copied artifact by name, or fail saying which one was not copied.

    The parsers reach the evidence through this and not through ``output_dir``,
    so what a result set was derived from is the bytes the archive carries, and
    an archive can be re-read on a machine the build directory never existed on.
    """

    def at(artifact: Artifact) -> str:
        stage = evidence.get(artifact)
        if stage is None:
            raise StageFailed("nothing ingested %s" % key(artifact))
        return os.path.join(root, require(stage))

    return at


def _set(root: str, result_set: ResultSet, stage: Stage, dump: Callable) -> Manifest:
    """A result set written out, or every artifact of it declared ``Failed``.

    The reason is repeated across the set's artifacts rather than recorded once,
    because resolution is per artifact: whichever piece a later reader asks for,
    it gets told the same thing about why the set is not there.
    """
    if isinstance(stage, Failed):
        return {artifact: stage for artifact in CONTENTS[result_set]}
    return dump(root, stage.value)


def _deployed(output_dir: str, root: str, board: str) -> Manifest:
    """The pieces the card is programmed and driven from, copied and declared.

    Nothing at all for a board whose shell flow is FINN's own: there is no
    backend to carry and so nothing was owed, which is not the same as a piece
    being missing and must not be declared as though it were.

    A board *having* a backend is the other half, and it is not the same claim:
    it says a shell can be built for this card, not that this build asked for
    one. ``AUP-ZU3_8GB`` is where the two come apart -- it is the baseline a
    dozen specs build on, and only the ones injecting its shell steps stage
    anything. So the question is whether a shell build ran, which the directory
    it would have staged into answers: absent, nothing was owed; present and
    short, the pieces missing from it are declared ``Failed`` by name, which is
    what that message is for.
    """
    parts = DEPLOYMENT.get(board)
    if parts is None or not os.path.isdir(os.path.join(output_dir, DEPLOYMENT_DIR)):
        return {}
    declared: Manifest = {}
    for artifact, part in parts.items():
        where = os.path.join(DEPLOYMENT_DIR, part)
        try:
            _copy(os.path.join(output_dir, DEPLOYMENT_DIR, part), os.path.join(root, where))
        except OSError as absent:
            declared[artifact] = Failed("%s's shell build left no %s: %s" % (board, part, absent))
        else:
            declared[artifact] = Produced(where)
    return declared


def ingest(spec, output_dir: str, archives: str, returncode: int = 0, force: bool = False) -> str:
    """Read a finished build into an archive directory. Returns its path.

    The build leg's one boundary, and the only thing in the suite that knows
    where FINN puts anything. Everything after it resolves a path out of a
    manifest, which is what lets the two legs that follow run on machines with
    no FINN, no build directory and no copy of this spec.

    Nothing here raises for a build that came back short: each result set is
    read on its own and a failure is declared, so a design that would not
    synthesise still arrives with its estimate and its simulation intact.

    Nested under the commit that built it -- ``<archives>/<name>/<sha>/<name>/``
    -- so that pointing ``--archives`` straight at a ``history/`` tree already
    gives :mod:`plotting.history` the layout it reads, with no separate staging
    step. A build ``git`` cannot name nests under ``untracked`` instead, which
    sorts out of that tree the same way a build the history point disagrees
    with does.
    """
    sha = _suite_commit()
    root = os.path.join(archives, spec.name, sha or "untracked", spec.name)
    os.makedirs(root, exist_ok=True)
    if os.path.exists(os.path.join(root, fragment_name("build"))) and not force:
        raise FileExistsError("%s already holds a build; pass force to overwrite it" % root)

    device = spec.config.device
    evidence = _evidence(output_dir, root)
    at = _resolver(root, evidence)

    # True when it cannot be read: the flag withdraws the board throughput
    # claim, and a design whose memory probe is unreadable is one we cannot say
    # rtlsim modelled -- so it should cost the claim rather than make it.
    probed = _stage(lambda: bool(_load(at(Artifact(Kind.EXTERNAL_MEMORY)))["external"]), returncode)
    external_memory = True if isinstance(probed, Failed) else probed.value

    facts = Facts(
        name=spec.name,
        board=device.board,
        clock_period_ns=device.clock_period_ns,
        target_fps=spec.config.target_fps,
        batch=N_INPUTS,
        external_memory=external_memory,
        build_id=os.path.basename(os.path.normpath(output_dir)),
        suite_commit=sha,
    )
    write_facts(root, facts)

    cppsim, cppsim_outputs = _frames(output_dir, root, CPPSIM, facts.batch)
    rtlsim, rtlsim_outputs = _frames(output_dir, root, RTLSIM, facts.batch)

    manifest: Manifest = {Artifact(Kind.FACTS): Produced(FACTS_PATH)}
    manifest |= evidence | cppsim | rtlsim
    manifest |= _set(
        root,
        ResultSet.ANALYTIC,
        _stage(lambda: _analytic(at, require(cppsim_outputs)), returncode),
        dump_analytic,
    )
    manifest |= _set(
        root,
        ResultSet.SIMULATION,
        _stage(lambda: _simulation(at, require(rtlsim_outputs)), returncode),
        dump_simulation,
    )
    manifest |= _set(
        root,
        ResultSet.HARDWARE,
        _stage(lambda: _hardware(at), returncode),
        dump_hardware,
    )
    manifest |= _deployed(output_dir, root, device.board)

    write_manifest(root, "build", manifest)
    return root
