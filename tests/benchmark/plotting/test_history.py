# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The history-tree parser, against hand-built commit directories.

Small local builders rather than importing ``test_benchmark.py``'s private
fixtures: this package is a looser, separate reader and should not reach into
the suite's own test module for its archive shape.
"""

import os
import subprocess

import numpy as np

from lib.archive import (
    Artifact,
    Facts,
    Kind,
    ResultSet,
    dump_analytic,
    dump_hardware,
    dump_simulation,
    present,
    write_facts,
    write_manifest,
)
from lib.pack import pack
from lib.report import (
    AnalyticResult,
    Cycles,
    HardwareResult,
    Produced,
    SimulationResult,
    Utilisation,
)

from plotting import history

_SUITE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _real_commits(count: int = 2) -> list[str]:
    """Real commit shas from this repository, oldest first.

    ``commit_time`` resolves a sha against this repository's own log, so a
    fabricated hex string will not do -- the tree's directory names have to be
    commits that actually exist here.
    """
    out = subprocess.run(
        ["git", "-C", _SUITE, "log", "--format=%H", "-n", str(count)],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    assert len(out) == count, "repository has fewer than %d commits" % count
    return list(reversed(out))


def _facts(**overrides) -> Facts:
    return Facts(**(
        dict(
            name="model", board="VCK190", clock_period_ns=5.0, target_fps=100,
            batch=2, external_memory=False, build_id="0123456789ab",
        ) | overrides
    ))


def _frames(count: int = 2) -> tuple:
    return tuple(np.arange(4, dtype=np.int8) + frame for frame in range(count))


def _analytic(steady: int = 100) -> AnalyticResult:
    return AnalyticResult(
        cycles=Cycles(total=steady * 2, latency=steady, steady_state=steady),
        utilisation=Utilisation(lut=1000, ff=None, bram=10, uram=0, dsp=4),
        outputs=_frames(),
    )


def _simulation(steady: int = 100) -> SimulationResult:
    return SimulationResult(
        cycles=Cycles(total=steady * 2, latency=steady, steady_state=steady), outputs=_frames(),
    )


def _hardware() -> HardwareResult:
    return HardwareResult(
        utilisation=Utilisation(lut=1050, ff=2000, bram=11, uram=0, dsp=4),
        achieved_clock_mhz=250.0, wns_ns=1.0,
    )


def _build_archive(root: str, *, suite_commit: str, build_id: str = "0123456789ab") -> None:
    os.makedirs(root, exist_ok=True)
    build: dict = {
        Artifact(Kind.FACTS): Produced(
            os.path.basename(write_facts(root, _facts(build_id=build_id, suite_commit=suite_commit)))
        )
    }
    build |= dump_analytic(root, _analytic())
    build |= dump_simulation(root, _simulation())
    build |= dump_hardware(root, _hardware())
    write_manifest(root, "build", build)


def _write_commit_point(history_root: str, model: str, sha: str, tmp_path, **kw) -> None:
    """One ``history/<model>/<sha>/<model>.zip`` -- no board leg."""
    commit_dir = os.path.join(history_root, model, sha)
    os.makedirs(commit_dir, exist_ok=True)
    build_root = os.path.join(str(tmp_path), "build_" + sha)
    _build_archive(build_root, suite_commit=kw.pop("suite_commit", sha), **kw)
    pack(build_root, os.path.join(commit_dir, model + ".zip"))


def test_series_is_ordered_by_commit_time_not_directory_listing(tmp_path):
    older, newer = _real_commits(2)
    history_root = os.path.join(str(tmp_path), "history")
    # Written in reverse so a directory-order bug would be caught.
    _write_commit_point(history_root, "model", newer, tmp_path)
    _write_commit_point(history_root, "model", older, tmp_path)

    work = os.path.join(str(tmp_path), "work")
    points = history.load_series(history_root, "model", work=work)

    assert [point.commit for point in points] == [older, newer]
    assert points[0].when < points[1].when


def test_a_suite_commit_mismatch_is_refused_and_does_not_kill_the_series(tmp_path):
    good, mismatched = _real_commits(2)
    history_root = os.path.join(str(tmp_path), "history")
    _write_commit_point(history_root, "model", good, tmp_path)
    # Directory named `mismatched`, but facts.json inside claims `good`.
    _write_commit_point(history_root, "model", mismatched, tmp_path, suite_commit=good)

    work = os.path.join(str(tmp_path), "work")
    points = history.load_series(history_root, "model", work=work)

    assert [point.commit for point in points] == [good]


def test_a_commit_with_only_the_build_leg_still_loads(tmp_path):
    (sha,) = _real_commits(1)
    history_root = os.path.join(str(tmp_path), "history")
    _write_commit_point(history_root, "model", sha, tmp_path)

    work = os.path.join(str(tmp_path), "work")
    points = history.load_series(history_root, "model", work=work)

    assert len(points) == 1
    assert ResultSet.BOARD not in present(points[0].archive)
