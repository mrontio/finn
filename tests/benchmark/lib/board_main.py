# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The board leg: ``board_run :: ZipOnDisk -> ZipOnDisk``.

Carried to the machine holding the card inside the archive it measures, staged
there as ``__main__.py`` and run as ``python <name>.zip --pci-bus e2``. It
unpacks itself first: ``v80_rt`` is a C extension, and ``zipimport`` loads
Python modules out of an archive but not shared objects.

The input zip is opened read-only and the result is packed *beside* it, as
``<name>_run.zip``. A leg that wrote back into what it was given would leave no
way to tell a second run from a different build, and the build host's evidence
is the thing every verdict is re-derivable from.

What comes back is everything except ``deployment/``: the card was given a
bitstream so that it could program itself once, and shipping it home again
would double the archive to say nothing. The pruning is declared rather than
silent -- those manifest entries come back ``Failed`` with
:data:`lib.pack.PRUNED` -- so running the returned zip on the card fails by
explaining itself rather than by a ``FileNotFoundError`` on a bitstream.

The card measures; it does not judge. Every hypothesis is a claim about one
archive and is reached by :mod:`lib.judge` back at the repo, so what this
prints is the cycle count it got and the file it wrote, and its exit status
says only whether the measurement happened.
"""

import argparse
import os
import sys
import tempfile

from lib.archive import (
    CONTENTS,
    DEPLOYMENT_DIR,
    FACTS_PATH,
    Artifact,
    Kind,
    Manifest,
    ResultSet,
    board,
    dump_board,
    open_archive,
    read_facts,
    resolve,
    write_manifest,
)
from lib.board import BatchSize, HostConfig, host_for, run_board
from lib.pack import pack, size, unpack
from lib.report import Failed

#: What the card's leg is owed: the two artifacts the Board result set is made
#: of, and the record of what it was measured under. Declared together, so a
#: card that came back with nothing says so three times rather than leaving the
#: judge to notice an absence.
OWED = CONTENTS[ResultSet.BOARD] + (Artifact(Kind.BOARD_RUN),)

RUN_SUFFIX = "_run.zip"


def run_path(package: str) -> str:
    """Where ``board_run`` will put its answer: beside what it was given.

    Beside rather than inside: the two zips are a pair, and an operator who
    copies the directory back has both the evidence the build produced and the
    measurement the card added to it.
    """
    directory, name = os.path.split(os.path.abspath(package))
    stem = name[: -len(".zip")] if name.endswith(".zip") else name
    return os.path.join(directory, stem + RUN_SUFFIX)


def _programmable(root: str) -> None:
    """Refuse an archive whose deployment is gone, saying which leg took it.

    The returned zip is everything but ``deployment/``, so pointing the card at
    one is the easiest mistake to make and the hardest to read off a traceback.
    The pruning was declared when it happened and the declaration is what this
    reads: no path is reconstructed and no bitstream is stat-ed to find out.
    """
    archive = open_archive(root)
    deployment = [
        artifact
        for fragment in archive.fragments.values()
        for artifact in fragment
        if artifact.kind.value.startswith("deployment")
    ]
    if not deployment:
        raise ValueError("%s declares no deployment: there is nothing here to program" % root)
    for artifact in sorted(deployment, key=lambda part: part.kind.value):
        found = resolve(archive, artifact)
        if isinstance(found, Failed):
            raise ValueError(found.reason)


def _conditions(host: HostConfig, batch: BatchSize) -> dict:
    """What the measurement was taken under, as the card saw it."""
    return {
        "host": type(host).__name__,
        "attachment": vars(host),
        "batch_size": batch,
    }


def _measure(root: str, host: HostConfig, batch: BatchSize, backend) -> Manifest:
    """The card's run, as the declaration it leaves behind either way.

    A card that raises has still produced a fact about this archive -- that the
    measurement was owed and did not appear -- and the judge is owed it by
    name. The exception's text is the reason, because the thing that went wrong
    is on the other side of a driver this suite does not own.
    """
    try:
        result = run_board(root, host, batch, backend)
    except Exception as failure:
        reason = "the card returned no measurement: %s: %s" % (
            type(failure).__name__,
            failure,
        )
        return {artifact: Failed(reason) for artifact in OWED}
    return dump_board(root, result, _conditions(host, batch))


def board_run(
    package: str,
    host: HostConfig,
    batch_size: BatchSize | None = None,
    backend=None,
    work: str | None = None,
) -> str:
    """Run ``package`` on the card and pack the answer beside it. Returns that path.

    ``batch_size`` defaults to the batch the build was verified over, off
    ``facts.json``: the hypothesis compares the card's per-frame cycles against
    a simulation of exactly those frames, and a default read from the facts is
    one the leg cannot get wrong by counting something.

    Raises ``ValueError``, having written nothing, when the archive holds no
    deployment to program -- which is what a zip that has already been round
    the card looks like.

    ``work`` is where the archive is unpacked to, and the caller may name it to
    keep it -- the zip that comes back is the whole of what travels, but the
    directory is what a tired operator looks in.
    """
    root = unpack(package, work or tempfile.mkdtemp(prefix="board_run_"))
    return run_unpacked(root, package, host, batch_size, backend)


def run_unpacked(
    root: str,
    package: str,
    host: HostConfig,
    batch_size: BatchSize | None = None,
    backend=None,
) -> str:
    """:func:`board_run` once the archive is already a directory.

    Apart from it because ``host`` is read *off* the unpacked archive, and a
    leg that extracted a bitstream twice to learn which card it was for would
    be paying tens of megabytes for a question ``facts.json`` answers.
    """
    _programmable(root)
    batch = read_facts(os.path.join(root, FACTS_PATH)).batch if batch_size is None else batch_size
    write_manifest(root, "board", _measure(root, host, batch, backend))
    return pack(root, run_path(package), exclude=(DEPLOYMENT_DIR,))


def _package() -> str:
    """The zip this is running out of, which is the archive it measures."""
    archive = getattr(globals().get("__loader__"), "archive", None)
    if archive is None:
        raise SystemExit("run this as `python <name>.zip`: there is no package around this")
    return archive


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--pci-bus", default="e2", help="V80 only: the card's bus, in hex (default: e2)"
    )
    parser.add_argument(
        "--queue-max", type=int, default=100, help="V80 only: qdma qmax (default: 100)"
    )
    parser.add_argument("--batch-size", type=int, help="default: the batch in facts.json")
    parser.add_argument("--work", help="where to unpack to (default: a temporary directory)")
    args = parser.parse_args(argv)

    package = _package()
    root = unpack(package, args.work or tempfile.mkdtemp(prefix="board_run_"))
    # The runtime the backend imports lives in the archive, so the archive goes
    # on the path. Here and not in the judge, which must keep the repo's own
    # tolerances: the card runs what it was sent, the repo judges with its own.
    sys.path.insert(0, root)

    try:
        out = run_unpacked(
            root, package, host_for(root, args.pci_bus, args.queue_max), args.batch_size
        )
    except ValueError as refused:
        print(refused, file=sys.stderr)
        return 1

    measured = board(open_archive(root))
    if isinstance(measured, Failed):
        print(measured.reason, file=sys.stderr)
        print("%s written (%d bytes), without a measurement" % (out, size(out)), file=sys.stderr)
        return 1
    print("%d cycles/frame" % measured.value.cycles.steady_state)
    print("%s written (%d bytes)" % (out, size(out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
