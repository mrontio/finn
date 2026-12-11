# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The two legs that run on a machine with a repository: build, and judge.

::

    python bench.py build bert_l1_int8 --archives A
        -> A/bert_l1_int8/<sha>/bert_l1_int8/ + A/bert_l1_int8/<sha>/bert_l1_int8.zip
    python bert_l1_int8.zip --pci-bus e2
        -> bert_l1_int8_run.zip, beside it   (on the card)
    python bench.py judge A/bert_l1_int8/<sha>/bert_l1_int8_run.zip
        -> report.json in the archive

``<sha>`` is the commit ``build`` ran at, so pointing ``--archives`` straight
at a ``history/`` tree already gives :mod:`plotting.history` the layout it
reads, with no separate staging step.

The middle line is the card's and is not here: it has no FINN, no repository
and no tolerances, and what it runs travels inside the archive
(:mod:`lib.board_main`).

``judge`` imports *this* repository's ``lib`` and never the travelled copy, so
one set of tolerances decides a run even when the archive came back from a card
that was handed an older one. It never puts an archive root on ``sys.path``.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile

from lib.archive import FACTS_PATH, Archive, open_archive, read_facts
from lib.board_main import RUN_SUFFIX
from lib.judge import judge
from lib.pack import unpack

BOARD_FRAGMENT = "manifest.board.json"
BOARD_DIR = "board"


def _build(args: argparse.Namespace) -> int:
    from benchmark import benchmark, discover  # noqa: PLC0415 -- imports FINN

    specs = {spec.name: spec for spec in discover()}
    if args.model not in specs:
        print("no such model: %s (have %s)" % (args.model, ", ".join(sorted(specs))), file=sys.stderr)
        return 2
    root = benchmark(specs[args.model], os.path.abspath(args.archives), args.force)
    print(root)
    package = root + ".zip"
    if os.path.isfile(package):
        print(package)
    return 0


def _merge(build_root: str, run_package: str, work: str) -> str:
    """The build archive with the card's leg laid into a copy of it.

    The run zip holds the build's evidence too -- it is the archive it was cut
    from -- but only the card's leg is taken across: ``manifest.board.json`` and
    the ``board/`` it declares. Unpacking the whole thing over the build would
    replace the build's own declaration with the pruned copy the card was sent,
    and a leg that edits another's fragment is the thing the archive is built
    not to do.

    ``build_id`` is compared first, before a byte of anything else is trusted:
    two archives that agree about nothing else will still both hold a
    ``facts.json``, and a card that ran a different build has to be caught by
    name rather than by a verdict that looks plausible.
    """
    merged = os.path.join(work, os.path.basename(os.path.normpath(build_root)))
    returned = unpack(run_package, os.path.join(work, "returned"))

    built = read_facts(os.path.join(build_root, FACTS_PATH))
    measured = read_facts(os.path.join(returned, FACTS_PATH))
    if built.build_id != measured.build_id:
        raise ValueError(
            "%s was measured against build %s, and %s is build %s"
            % (run_package, measured.build_id, build_root, built.build_id)
        )

    if os.path.exists(merged):
        shutil.rmtree(merged)
    shutil.copytree(build_root, merged)
    shutil.copy2(os.path.join(returned, BOARD_FRAGMENT), os.path.join(merged, BOARD_FRAGMENT))
    card = os.path.join(returned, BOARD_DIR)
    if os.path.isdir(card):
        shutil.copytree(card, os.path.join(merged, BOARD_DIR), dirs_exist_ok=True)
    return merged


def _partner(run_package: str) -> str:
    """The build archive a ``<name>_run.zip`` belongs to, by name, beside it."""
    directory, package = os.path.split(os.path.abspath(run_package))
    return os.path.join(directory, package[: -len(RUN_SUFFIX)])


def archive_for(target: str, work: str) -> Archive:
    """The archive ``judge`` is to decide, whichever half it was pointed at.

    A directory is judged where it is, so ``report.json`` lands beside the
    evidence it was reached from. A ``<name>_run.zip`` is merged onto the
    ``<name>/`` beside it, under ``work``, because the card's leg alone holds
    no estimate to hold the measurement to.
    """
    if os.path.isdir(target):
        beside = os.path.normpath(target) + RUN_SUFFIX
        if os.path.isfile(beside):
            return open_archive(_merge(target, beside, work))
        return open_archive(target)
    if target.endswith(RUN_SUFFIX) and os.path.isdir(_partner(target)):
        return open_archive(_merge(_partner(target), target, work))
    return open_archive(unpack(target, os.path.join(work, "archive")))


def _judge(args: argparse.Namespace) -> int:
    """Decide the nine, print them, and say so in the exit status.

    Printed out of the report rather than from a second pass: a line on the
    terminal that could disagree with the file beside it is worse than no line
    at all.
    """
    work = args.work or tempfile.mkdtemp(prefix="bench_judge_")
    os.makedirs(work, exist_ok=True)
    path = judge(archive_for(args.target, work))

    with open(path) as written:
        report = json.load(written)
    for verdict in report["verdicts"]:
        print("%-8s %-34s %s" % (verdict["state"], verdict["hypothesis"], verdict["said"]))
    print(path)

    states = [verdict["state"] for verdict in report["verdicts"]]
    if "refuted" in states:
        return 1
    return 1 if args.strict and "failed" in states else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    legs = parser.add_subparsers(dest="leg", required=True)

    build = legs.add_parser("build", help="run one model's FINN build into an archive")
    build.add_argument("model", help="a model directory's spec name, e.g. bert_l1_int8")
    build.add_argument("--archives", default="archives", help="where the archive goes")
    build.add_argument(
        "--force", action="store_true", help="overwrite an archive that already holds a build"
    )
    build.set_defaults(leg=_build)

    verdict = legs.add_parser("judge", help="decide every hypothesis over one archive")
    verdict.add_argument("target", help="an archive directory, a zip, or a <name>_run.zip")
    verdict.add_argument("--work", help="where a zip is unpacked to (default: a temporary directory)")
    verdict.add_argument(
        "--strict", action="store_true", help="exit non-zero on a withdrawn hypothesis too"
    )
    verdict.set_defaults(leg=_judge)

    args = parser.parse_args(argv)
    return args.leg(args)


if __name__ == "__main__":
    sys.exit(main())
