# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The executable inside the board package, staged into it as ``__main__.py``.

Carried to the machine holding the card and run as ``python <name>.zip
--pci-bus e2``. It extracts itself first: ``v80_rt`` is a C extension, and
``zipimport`` loads Python modules out of an archive but not shared objects.

It is the whole of what the card reports. The verdicts are printed for whoever
is at the terminal, written as JSON for the record, and summed up in the exit
status; none of it travels back to the build that produced the package.
"""

import argparse
import json
import os
import sys
import tempfile
import zipfile


def _extract() -> str:
    """The package as a directory, extracting it first if we are inside it."""
    loader = globals().get("__loader__")
    archive = getattr(loader, "archive", None)
    if archive is None:
        return os.path.dirname(os.path.abspath(__file__))
    root = tempfile.mkdtemp(prefix="board_package_")
    with zipfile.ZipFile(archive) as package:
        package.extractall(root)
    return root


def _frames(root: str) -> int:
    """How many frames the simulation was given, as the batch to match it with.

    The hypothesis compares per-frame cycle counts against a simulation of
    ``N_INPUTS`` frames, and the package carries those frames rather than the
    number, so the default is read off them.
    """
    import numpy as np

    return len(np.load(os.path.join(root, "deployment", "reference", "input.npy")))


def main(argv: list[str] | None = None) -> int:
    root = _extract()
    sys.path.insert(0, root)

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--pci-bus", default="e2", help="V80 only: the card's bus, in hex (default: e2)"
    )
    parser.add_argument(
        "--queue-max", type=int, default=100, help="V80 only: qdma qmax (default: 100)"
    )
    parser.add_argument("--batch-size", type=int, help="default: the frames in reference/")
    parser.add_argument("--report", default="board_report.json")
    args = parser.parse_args(argv)

    from lib.board import host_for, run_package
    from lib.report import Agreed, Failed, render

    report = run_package(
        root,
        host_for(root, args.pci_bus, args.queue_max),
        args.batch_size if args.batch_size is not None else _frames(root),
    )

    # A withdrawn hypothesis is not a refuted one: a design that reaches
    # off-chip takes itself out of the throughput claim, and exiting non-zero
    # over that would report a failure the numbers never alleged.
    refuted = False
    verdicts = []
    for verdict in report.verdicts:
        stage = verdict.outcome
        withdrawn = isinstance(stage, Failed)
        evidence = stage.reason if withdrawn else render(stage.value.evidence)
        held = not withdrawn and isinstance(stage.value, Agreed)
        refuted = refuted or not (held or withdrawn)
        name = type(verdict.hypothesis).__name__
        label = "NO VERDICT" if withdrawn else "AGREED" if held else "REFUTED"
        print("[%s] %s: %s" % (label, name, evidence))
        verdicts.append(
            {
                "hypothesis": name,
                "agreed": None if withdrawn else held,
                "evidence": evidence,
            }
        )

    with open(args.report, "w") as out:
        json.dump(
            {
                "cycles": {
                    "total": report.result.cycles.total,
                    "latency": report.result.cycles.latency,
                    "steady_state": report.result.cycles.steady_state,
                },
                "verdicts": verdicts,
            },
            out,
            indent=2,
        )
    print("\n%s written" % args.report)
    return 1 if refuted else 0


if __name__ == "__main__":
    sys.exit(main())
