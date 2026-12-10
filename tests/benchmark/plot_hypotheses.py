# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""One PNG per hypothesis, per model, out of a populated history tree.

::

    python plot_hypotheses.py history/ --model bert_l1_int8 --out plots/
    python plot_hypotheses.py history/ --out plots/        # every model discovered

See ``plotting.history`` for what a history tree looks like and
``plotting.curves`` for which curves each hypothesis's plot carries. This
script only wires those together with :func:`plotting.plots.render`; it reads
a tree someone else populated and writes nothing back into it.
"""

import argparse
import os
import shutil
import sys
import tempfile

from plotting import curves, history, plots


def _plot_model(history_root: str, model: str, out_root: str) -> int:
    work = tempfile.mkdtemp(prefix="bench_plot_")
    try:
        points = history.load_series(history_root, model, work=work)
        if not points:
            print("%s: no readable points in %s" % (model, history_root), file=sys.stderr)
            return 1

        out_dir = os.path.join(out_root, model)
        specs = curves.build_plot_specs(model, points)
        specs.append(curves.fps_error_series(model, points))
        for spec in specs:
            path = os.path.join(out_dir, spec.title.replace(" ", "_") + ".png")
            plots.render(spec, path)
            print(path)
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("history_root", help="a history/ tree (see plotting.history)")
    parser.add_argument("--model", help="plot only this model (default: every model discovered)")
    parser.add_argument("--out", default="plots", help="where the PNGs go")
    args = parser.parse_args(argv)

    models = [args.model] if args.model else history.discover_models(args.history_root)
    status = 0
    for model in models:
        status |= _plot_model(args.history_root, model, args.out)
    return status


if __name__ == "__main__":
    sys.exit(main())
