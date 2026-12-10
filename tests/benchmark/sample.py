# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""One complete archive, fabricated end to end, to read and to design against.

::

    python tests/benchmark/sample.py [DEST]        # default: <repo>/sample_archive

Writes three things, which are the three legs' outputs for one imaginary model:

``<DEST>/sample_model/``
    the archive after all three legs, holding all four result sets and the
    ``report.json`` the judge wrote into it.
``<DEST>/sample_model.zip``
    what the build host handed the card: the same directory, plus the harness
    the card runs and the ``deployment/`` it programs itself from.
``<DEST>/sample_model_run.zip``
    what the card handed back: the same again, with ``deployment/`` pruned and
    the pruning *declared* rather than silently absent.

Every byte is written by the functions the real legs use -- :func:`lib.result.ingest`,
:func:`lib.pack.stage_harness`, :func:`lib.pack.pack`, :func:`lib.board_main.board_run`,
:func:`lib.judge.judge` -- so the sample cannot drift from the schema. If
:class:`lib.archive.Kind` gains a member or :class:`lib.archive.Facts` changes
shape, this script writes the new thing or stops working; it does not quietly
go on describing the old one.

The only fiction is the input and the card. The FINN build directory is
fabricated rather than synthesised, and the card is a stub returning a fixed
measurement -- but the numbers in it are *coherent*, not arbitrary:
``analytic/cycles.json`` holds what ``evidence/estimate_network_performance.json``
implies, because the real parser is what put it there. They are chosen so every
hypothesis is agreed except the one about flip-flops, which is withdrawn
because ``node_res_estimation`` has no model for FF and so the archive has
nothing to hold synthesis to. A sample where everything agreed would not show
what a withdrawal looks like.
"""

import json
import numpy as np
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bench  # noqa: E402
from benchmark import BenchmarkSpec  # noqa: E402
from lib.board import PynqHost  # noqa: E402
from lib.board_main import board_run  # noqa: E402
from lib.config import CPPSIM, RTLSIM, Config, Device, N_INPUTS  # noqa: E402
from lib.judge import judge  # noqa: E402
from lib.pack import pack, stage_harness  # noqa: E402
from lib.report import BoardResult, Cycles  # noqa: E402
from lib.result import ingest  # noqa: E402
from lib.steps import EXTERNAL_MEMORY_REPORT  # noqa: E402

NAME = "sample_model"
BOARD = "VCK190"
CLOCK_NS = 5.0
TARGET_FPS = 100

#: Small enough to open in a REPL and look at, which is the point of a sample.
#: A real BERT frame is (128, 384); nothing in the schema knows the difference.
SHAPE = (16, 24)

# --- the numbers ------------------------------------------------------------
#
# Written once here and read back out of the archive by the parsers, so the
# evidence and the result sets cannot say different things. The budget is
# 1e9 / (5.0 * 100) = 2,000,000 cycles per frame.

ANALYTIC_LATENCY = 1_980_000
ANALYTIC_STEADY = 1_850_000
SIMULATION_LATENCY = 2_010_000
SIMULATION_STEADY = 1_923_456
BOARD_STEADY = 1_975_000  # 2.7% off the simulation: inside HARDWARE_TOL

#: What the estimate claims, and what synthesis actually used. LUT and BRAM are
#: each 6.25% under, which is inside UTILISATION_TOL and so agreed; FF is
#: absent from the estimate, which is why its verdict is withdrawn.
ESTIMATED = {"LUT": 180_000, "BRAM_18K": 420, "URAM": 24, "DSP": 1_100}
SYNTHESISED = {"LUT": 192_000, "FF": 243_000, "BRAM_18K": 448, "URAM": 24, "DSP": 1_100}


def _frames() -> tuple[np.ndarray, ...]:
    """The reference output, one array per frame.

    Every result set carries these unchanged: cppsim, rtlsim and the card all
    produce exactly them, so both semantic-conservation hypotheses see a drift
    of zero. A sample that drifted would be a sample about drift.
    """
    rng = np.random.default_rng(0)
    return tuple(rng.uniform(-8, 8, SHAPE).astype(np.float32) for _ in range(N_INPUTS))


def _reports() -> dict:
    """The five FINN reports the build leg reads, as FINN writes them.

    ``post_synth_resources`` is keyed by instance and includes ``(top)``, which
    is the shell around the accelerator; the parser takes the partition and not
    the total, because the hypothesis is about the design FINN built and not
    about the wrapper it was dropped into.
    """
    return {
        "report/estimate_network_performance.json": {
            "critical_path_cycles": ANALYTIC_LATENCY,
            "max_cycles": ANALYTIC_STEADY,
        },
        "report/estimate_layer_resources.json": {"total": ESTIMATED},
        "report/rtlsim_performance.json": {
            "cycles": SIMULATION_LATENCY + (N_INPUTS - 1) * SIMULATION_STEADY,
            "latency_cycles": SIMULATION_LATENCY,
            "steady_state_cycles": (N_INPUTS - 1) * SIMULATION_STEADY,
            "steady_state_frames": N_INPUTS - 1,
        },
        "report/post_synth_resources.json": {
            "(top)": {k: v * 2 for k, v in SYNTHESISED.items()},
            "StreamingDataflowPartition_0_MVAU_0": SYNTHESISED,
        },
        "report/ooc_synth_and_timing.json": {"fmax_mhz": 212.5, "WNS": 0.294},
        # a fact about the design, not a number synthesis produced: it lives in
        # facts.json, and False is what lets the throughput claim be made at all
        "report/" + EXTERNAL_MEMORY_REPORT: {"external": False},
    }


def _build_tree(root: str, frames: tuple[np.ndarray, ...]) -> str:
    """What a finished FINN build leaves behind, in miniature.

    The verification outputs are named the way the verify steps name them --
    ``verify_<step>_<frame>_SUCCESS.npy`` -- because that shape is the one glob
    in the suite and a sample that spelled them differently would be a sample
    of something ingest never sees. cppsim writes one file per frame; stitched
    rtlsim verifies the batch in one go and writes one file holding all of them.
    """
    os.makedirs(os.path.join(root, "report"), exist_ok=True)
    for where, payload in _reports().items():
        with open(os.path.join(root, where), "w") as out:
            json.dump(payload, out, indent=2)
    np.save(os.path.join(root, "expected_output.npy"), np.stack(frames))

    verification = os.path.join(root, "verification_output")
    os.makedirs(verification, exist_ok=True)
    for index, frame in enumerate(frames):
        np.save(
            os.path.join(verification, "verify_%s_%d_SUCCESS.npy" % (CPPSIM.value, index)),
            frame[np.newaxis],
        )
    np.save(
        os.path.join(verification, "verify_%s_0_SUCCESS.npy" % RTLSIM.value),
        np.stack(frames),
    )

    _deployment(os.path.join(root, "deployment"))
    return root


def _deployment(root: str) -> None:
    """What ``boards.vck190.build`` stages: a PL PDI, its handoff, the driver.

    Placeholder bytes. The card is stubbed here, so nothing reads them -- but
    they have to *exist*, because the deployment is declared by path and an
    archive that cannot program a card is one the board leg refuses by name.
    """
    for part in ("bitstreams", "python", "reference", "logs"):
        os.makedirs(os.path.join(root, part), exist_ok=True)
    with open(os.path.join(root, "bitstreams", "finn-accel.pdi"), "wb") as out:
        out.write(b"<a PL programming image>")
    with open(os.path.join(root, "bitstreams", "finn-accel.hwh"), "w") as out:
        out.write("<hwh/>\n")
    with open(os.path.join(root, "python", "driver.py"), "w") as out:
        out.write("io_shape_dict = {}\n")
    # megabytes on a real build, and nothing on the card reads them: pack drops
    # this subtree, and the sample carries it so you can see that it does
    with open(os.path.join(root, "logs", "vivado.log"), "w") as out:
        out.write("a build log the card has no use for\n")


def _spec() -> BenchmarkSpec:
    return BenchmarkSpec(
        name=NAME,
        onnx=lambda: None,
        config=Config(
            target_fps=TARGET_FPS,
            device=Device(board=BOARD, clock_period_ns=CLOCK_NS),
            mlo=None,
            verification=np.zeros((N_INPUTS,) + SHAPE, dtype=np.float32),
        ),
    )


def _card(frames: tuple[np.ndarray, ...]):
    """A stub card: the ``backend`` seam the real path goes through too."""
    measured = BoardResult(
        cycles=Cycles(
            total=SIMULATION_LATENCY + (N_INPUTS - 1) * BOARD_STEADY,
            latency=SIMULATION_LATENCY,
            steady_state=BOARD_STEADY,
        ),
        outputs=frames,
    )
    return SimpleNamespace(execute=lambda deployment, host, batch: measured)


def sample(dest: str) -> str:
    """Write the three artifacts into ``dest``. Returns the archive directory.

    The legs run in order and through the real functions, including the trip
    out to the card and back: the board result in the finished archive got
    there by being packed into a zip, measured, packed into a second zip and
    merged back on by the judge, which is the only way to be sure the sample
    shows what that round trip actually produces.
    """
    frames = _frames()
    with tempfile.TemporaryDirectory(prefix="sample_archive_") as work:
        # leg 1: the build host
        root = ingest(
            _spec(), _build_tree(os.path.join(work, "build"), frames), os.path.join(work, "a")
        )
        stage_harness(root, BOARD)
        package = pack(root, root + ".zip")

        # leg 2: the card
        returned = board_run(
            package, PynqHost(), backend=_card(frames), work=os.path.join(work, "card")
        )

        # leg 3: the repo. archive_for merges the card's leg onto the build's
        merged = bench.archive_for(returned, os.path.join(work, "judged"))
        judge(merged)

        os.makedirs(dest, exist_ok=True)
        out = os.path.join(dest, NAME)
        if os.path.exists(out):
            shutil.rmtree(out)
        shutil.copytree(merged.root, out)
        for zipped in (package, returned):
            shutil.copy2(zipped, os.path.join(dest, os.path.basename(zipped)))
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    default = os.path.join(os.environ.get("FINN_ROOT", os.getcwd()), "sample_archive")
    out = sample(os.path.abspath(argv[0] if argv else default))
    print(out)
    with open(os.path.join(out, "report.json")) as written:
        report = json.load(written)
    for verdict in report["verdicts"]:
        print("%-8s %-34s %s" % (verdict["state"], verdict["hypothesis"], verdict["said"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
