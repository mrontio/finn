# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The history tree: one archive per commit, per model, and how to read it.

Not written by anything here -- the layout is a contract with whatever CI job
populates it, stated here so the two sides agree on it:

    history/
      <model-name>/
        <commit-sha>/
          <model-name>.zip        # the build leg, required
          <model-name>_run.zip    # the board leg, optional

``<commit-sha>`` is the only thing that names a point in time, and it must
equal the ``suite_commit`` inside that point's own ``facts.json`` -- a point
whose directory name and whose archive disagree about which commit it is is
refused by name, the same way ``bench._merge`` refuses a run zip measured
against a different build. Order in time is never the directory listing: it
comes from this repository's own commit history
(``git log --format=%cI <sha>``), because a commit's hash carries no
timestamp of its own.

This reuses the suite's own merge, not a second copy of it: each point is
handed to ``bench.archive_for``, the same arrow a human run of
``bench.py judge`` goes through. The two zips here are exactly the
``<name>.zip`` / ``<name>_run.zip`` pair that already travels, so no new
on-disk convention is invented -- only a layer of ``<model>/<commit>/``
directories on top of it, one level the suite itself has no reason to know
about.
"""

import logging
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bench  # noqa: E402 -- the suite's own archive_for, reused rather than reimplemented
from lib.archive import Archive, Facts  # noqa: E402
from lib.archive import facts as _facts  # noqa: E402
from lib.board_main import RUN_SUFFIX  # noqa: E402
from lib.judge import Verdict  # noqa: E402
from lib.judge import verdicts as _verdicts  # noqa: E402
from lib.pack import unpack  # noqa: E402
from lib.report import Failed, Hypothesis  # noqa: E402

LOG = logging.getLogger(__name__)

#: This suite's own repository, for resolving a ``suite_commit`` to a time.
#: Any directory inside the repository does: ``git log`` walks up to find it.
_SUITE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass(frozen=True)
class HistoryPoint:
    """One commit's judged archive, ready for a curve to be read out of it."""

    commit: str
    when: datetime
    archive: Archive
    verdicts: list[Verdict[Hypothesis]]


def discover_models(history_root: str) -> list[str]:
    """Every model the history tree holds a point for, sorted by name."""
    if not os.path.isdir(history_root):
        raise FileNotFoundError("%s is not a history tree" % history_root)
    return sorted(
        entry
        for entry in os.listdir(history_root)
        if os.path.isdir(os.path.join(history_root, entry))
    )


def discover_commits(history_root: str, model: str) -> list[str]:
    """The raw commit-sha directory names under ``history_root/model``.

    Unordered: a listing is not a timeline, and a caller asking for this
    directly rather than through :func:`load_series` is not owed one.
    """
    root = os.path.join(history_root, model)
    if not os.path.isdir(root):
        raise FileNotFoundError("%s has no history for %s" % (history_root, model))
    return sorted(
        entry for entry in os.listdir(root) if os.path.isdir(os.path.join(root, entry))
    )


def commit_time(sha: str, repo_root: str = _SUITE) -> datetime:
    """When ``sha`` was committed, per this repository's own history.

    ``suite_commit`` names a commit in the repository the suite lives in, not
    in whatever repository a model's weights came from -- confirmed against
    this repository's own log before this module trusted it as a timeline.
    """
    out = subprocess.run(
        ["git", "-C", repo_root, "log", "-1", "--format=%cI", sha],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if not out:
        raise ValueError("%s is not a commit %s knows about" % (sha, repo_root))
    return datetime.fromisoformat(out)


def _stage(model: str, commit_dir: str, raw: str) -> str:
    """The build leg unpacked, the run leg (if any) placed beside it.

    ``bench.archive_for`` expects its run zip beside an *unpacked* build
    directory of the same stem, not beside the build zip -- this is the one
    piece of translation between "two zips in a directory" and what the
    suite's own merge already knows how to read.
    """
    build_zip = os.path.join(commit_dir, model + ".zip")
    if not os.path.isfile(build_zip):
        raise FileNotFoundError("%s has no %s.zip" % (commit_dir, model))
    target = os.path.join(raw, model)
    unpack(build_zip, target)

    run_zip = os.path.join(commit_dir, model + RUN_SUFFIX)
    if os.path.isfile(run_zip):
        shutil.copy2(run_zip, target + RUN_SUFFIX)
    return target


def load_point(history_root: str, model: str, sha: str, work: str) -> HistoryPoint | None:
    """One commit's archive, merged, judged and timestamped -- or ``None``.

    ``None`` and a logged reason, not an exception: a history tree spans many
    commits and one that will not open or whose facts disagree with its own
    directory name must not blank the series the other points still tell.
    """
    commit_dir = os.path.join(history_root, model, sha)
    point_work = os.path.join(work, sha)
    raw, merged = os.path.join(point_work, "raw"), os.path.join(point_work, "merged")
    try:
        target = _stage(model, commit_dir, raw)
        archive = bench.archive_for(target, merged)
    except (FileNotFoundError, ValueError, OSError) as broken:
        LOG.warning("%s/%s: %s", model, sha, broken)
        return None

    stage = _facts(archive)
    if isinstance(stage, Failed):
        LOG.warning("%s/%s: %s", model, sha, stage.reason)
        return None
    read: Facts = stage.value
    if read.suite_commit != sha:
        LOG.warning(
            "%s/%s: facts.json names suite_commit %r, the directory says %r",
            model, sha, read.suite_commit, sha,
        )
        return None

    try:
        when = commit_time(sha)
    except (subprocess.CalledProcessError, ValueError) as broken:
        LOG.warning("%s/%s: %s", model, sha, broken)
        return None

    return HistoryPoint(commit=sha, when=when, archive=archive, verdicts=_verdicts(archive))


def load_series(
    history_root: str, model: str, work: str | None = None
) -> list[HistoryPoint]:
    """Every readable point for ``model``, oldest first.

    A fresh temporary directory per call unless ``work`` is given: each point
    is unpacked and merged beneath it, and two calls sharing one ``work``
    would be two series racing to stage the same commit into the same place.

    Not cleaned up here: each returned point's ``archive`` resolves its
    artifacts under ``work``, and a curve read out of it later still needs
    those files on disk. The caller owns ``work``'s lifetime -- clean it up
    once every curve this series feeds has been read, not before.
    """
    work = work or tempfile.mkdtemp(prefix="bench_history_")
    points = [
        point
        for sha in discover_commits(history_root, model)
        if (point := load_point(history_root, model, sha, work)) is not None
    ]
    return sorted(points, key=lambda point: point.when)
