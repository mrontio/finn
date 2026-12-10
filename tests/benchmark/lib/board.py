# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The zip: what the build sends, and what the card does with it.

``benchmark`` ends at a :class:`BoardPackage`. The machine holding the card has
no FINN, no build directory and no copy of this suite, so everything the two
board hypotheses need travels inside the archive: the bitstream, the runtime
that executes it, the frames to push through it, and the three results in
``results/`` that say what it should have done.

Nothing carries a :class:`~lib.report.BoardResult` back. The card's report is
its own output, which is why :func:`run_package` is reachable only from the
``__main__.py`` staged into the package and never from :mod:`benchmark`.

Like :mod:`lib.report`, and for the same reason, nothing here imports FINN.
"""

import importlib
import json
import os
import shutil
import zipfile
from dataclasses import dataclass

from .report import (
    BOARD_CYCLES,
    FRAME_DRIFT,
    HARDWARE_TOL,
    RESULTS_DIR,
    Agreed,
    AnalyticResult,
    BoardHypothesis,
    BoardResult,
    BoardSemanticConservation,
    Evidence,
    Failed,
    HardwareResult,
    Produced,
    Refuted,
    SimulationPredictsBoard,
    SimulationResult,
    Verdict,
    differing_frames,
    dump_results,
    load_results,
    max_relative_drift,
    render,
    within,
)

# --- the two machines ------------------------------------------------------


@dataclass(frozen=True)
class Deployment:
    """Where a board backend's build step left its artifacts, and whose they are.

    One directory rather than the five paths the type specification names: the
    layout inside it is fixed and :func:`lib.result._deployment` checks it, so
    there is nothing for a caller to get wrong by passing the pieces apart.
    """

    name: str
    board: str
    directory: str
    clock_period_ns: float


@dataclass(frozen=True)
class V80Host:
    """Which card, and how deep its queue."""

    pci_bus: str  # "e2", as the shell's xfer_config.txt has it
    queue_max: int


@dataclass(frozen=True)
class PynqHost:
    """Nothing: on a Versal the card *is* the host.

    PYNQ runs on the device's own APU and resolves the overlay out of the
    ``.hwh`` beside the PDI, so there is no bus to name and no queue to size.
    An empty constructor rather than reusing :class:`V80Host` with ignored
    fields -- a package carried to a VCK190 has nothing to get wrong.
    """


#: What the machine holding the card has to be told about it. A sum, because
#: the two cards are attached differently and neither one's answer is a
#: degenerate case of the other's.
HostConfig = V80Host | PynqHost

BatchSize = int


@dataclass(frozen=True)
class BoardPackage:
    path: str


@dataclass(frozen=True)
class BoardReport:
    result: BoardResult
    verdicts: list[Verdict[BoardHypothesis]]


#: The boards whose shell flow is their own, and the module that drives each
#: one's card.
#: A module rather than a record of functions: ``execute`` is the only member
#: anything on the card calls, and naming it lazily is what keeps the build
#: steps -- which import FINN -- out of the package.
BACKENDS = {
    "V80": "boards.v80.execute",
    "VCK190": "boards.vck190.execute",
    "KV260_SOM": "boards.kv260.execute",
}


def backend_for(board: str) -> str | None:
    """``None`` where FINN's own shell flow is the whole story."""
    return BACKENDS.get(board)


# --- what the build sends --------------------------------------------------

#: Staged into the archive beside the deployment, so the card can read a result
#: and reach a verdict without this suite being installed.
HARNESS = (
    os.path.join("lib", "__init__.py"),
    os.path.join("lib", "report.py"),
    os.path.join("lib", "board.py"),
)

#: Build-machine diagnostics. Nothing on the card reads them and they are
#: megabytes of Vivado reports; no dead bytes, for the same reason as no dead
#: code.
NOT_PACKAGED = ("logs", "reports")

_SUITE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _stage_tree(archive: zipfile.ZipFile, source: str, prefix: str) -> None:
    for root, directories, files in os.walk(source):
        directories.sort()
        for name in sorted(files):
            path = os.path.join(root, name)
            archive.write(path, os.path.join(prefix, os.path.relpath(path, source)))


def package_board(
    deployment: Deployment,
    analytic: AnalyticResult,
    simulation: SimulationResult,
    hardware: HardwareResult,
) -> BoardPackage:
    """Zip the deployment and the three results it is to be judged against.

    The archive lands beside the deployment, which is under ``FINN_BUILD_DIR``
    and will not outlive the build host's scratch -- copy it somewhere durable
    before the directory is swept.
    """
    backend = backend_for(deployment.board)
    if backend is None:
        raise ValueError("no board backend for %s" % deployment.board)

    results = os.path.join(deployment.directory, RESULTS_DIR)
    dump_results(results, analytic, simulation, hardware)

    path = os.path.join(os.path.dirname(deployment.directory), "%s.zip" % deployment.name)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(os.path.join(_SUITE, "lib", "board_main.py"), "__main__.py")
        for part in HARNESS:
            archive.write(os.path.join(_SUITE, part), part)
        archive.write(
            os.path.join(_SUITE, *backend.split(".")) + ".py",
            os.path.join(*backend.split(".")) + ".py",
        )
        archive.writestr(
            "package.json",
            json.dumps(
                {
                    "name": deployment.name,
                    "board": deployment.board,
                    "backend": backend,
                    "clock_period_ns": deployment.clock_period_ns,
                },
                indent=2,
            ),
        )
        _stage_tree(archive, results, RESULTS_DIR)
        for entry in sorted(os.listdir(deployment.directory)):
            if entry in NOT_PACKAGED or entry == RESULTS_DIR:
                continue
            source = os.path.join(deployment.directory, entry)
            target = os.path.join("deployment", entry)
            if os.path.isdir(source):
                _stage_tree(archive, source, target)
            else:
                archive.write(source, target)
    shutil.rmtree(results)
    return BoardPackage(path)


# --- what the card does with it --------------------------------------------


def package_json(root: str) -> dict:
    """What :func:`package_board` wrote about the build this package came from."""
    with open(os.path.join(root, "package.json")) as source:
        return json.load(source)


def host_for(root: str, pci_bus: str, queue_max: int) -> HostConfig:
    """The host configuration the packaged board's backend expects.

    Read off the package rather than asked for on the command line: whoever
    carries a zip to a card should not have to know which of the two kinds of
    attachment it was built for, and the V80 arguments are meaningless to a
    VCK190, whose PYNQ runtime runs on the card's own APU.
    """
    board = package_json(root)["board"]
    return V80Host(pci_bus=pci_bus, queue_max=queue_max) if board == "V80" else PynqHost()


def compare_board(
    analytic: AnalyticResult,
    simulation: SimulationResult,
    hardware: HardwareResult,
    board: BoardResult,
) -> list[Verdict[BoardHypothesis]]:
    """Two hypotheses about what the card did, one verdict each.

    ``analytic`` is not compared against: the estimate's job was to predict the
    simulation, and it was judged on that on the build machine. It travels so
    the evidence can name what was expected end to end.

    Both sides of the throughput claim are cycle counts, so neither
    ``achieved_clock_mhz`` nor ``wns_ns`` enters the comparison -- they are
    reported as the fmax the design was signed off at and the slack it was
    signed off with. Converting either side to a frequency would mix that
    out-of-context fmax with the clock the shell actually implements, and be
    wrong in both directions.

    That claim is also the one the design can take itself out of. rtlsim drives
    a design's external memory interfaces from a model with no contention, no
    refresh and no other master on the bus, so for a design that reaches
    off-chip the simulated cycle count is not a prediction of the card's and
    there is nothing to refute. Semantic conservation is not withdrawn with it:
    where the weights were read from has no bearing on what the card computed.
    """
    measured, predicted = board.cycles.steady_state, simulation.cycles.steady_state
    throughput = Evidence(
        BOARD_CYCLES,
        measured=measured,
        reference=predicted,
        unit="cycles/frame",
        tolerance=HARDWARE_TOL,
        note="estimated %d, fmax %.1f MHz (WNS %.3f ns)"
        % (analytic.cycles.steady_state, hardware.achieved_clock_mhz, hardware.wns_ns),
    )

    differ = differing_frames(simulation.outputs, board.outputs)
    if differ is None:
        note = "%d rtlsim frames, %d from the board" % (
            len(simulation.outputs),
            len(board.outputs),
        )
    elif differ:
        note = "rtlsim and the board differ on frames %s" % differ
    else:
        note = "%d frames, rtlsim for rtlsim" % len(board.outputs)
    frames = Evidence(
        FRAME_DRIFT,
        measured=max_relative_drift(board.outputs, simulation.outputs),
        unit="relative drift",
        tolerance=0.0,
        note=note,
    )

    return [
        Verdict(
            SimulationPredictsBoard(),
            Failed(
                "the design reaches off-chip, which rtlsim does not model: "
                + render(throughput)
            )
            if hardware.external_memory
            else Produced(
                Agreed(throughput)
                if within(measured, predicted, HARDWARE_TOL)
                else Refuted(throughput)
            ),
        ),
        Verdict(
            BoardSemanticConservation(),
            Produced(Agreed(frames) if differ == [] else Refuted(frames)),
        ),
    ]


def run_package(root: str, host: HostConfig, batch_size: BatchSize) -> BoardReport:
    """Run the extracted package on the card and judge what came back.

    ``root`` is the *extracted* package, not the zip: ``v80_rt`` is a C
    extension and ``zipimport`` will not load one out of an archive.
    """
    package = package_json(root)
    analytic, simulation, hardware = load_results(os.path.join(root, RESULTS_DIR))
    backend = importlib.import_module(package["backend"])
    board = backend.execute(os.path.join(root, "deployment"), host, batch_size)
    return BoardReport(board, compare_board(analytic, simulation, hardware, board))
