# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""One :class:`~plotting.curves.PlotSpec` rendered to a PNG.

Colors are assigned by what a series *is*, fixed across every figure this
module draws -- "Analytic" is the same blue on every plot, never re-picked per
chart -- rather than cycled per plot, per the categorical-color rule: identity
lives in color, and an entity that changed color between two figures would be
read as two different things. Values and axis text stay in the chart's own ink
roles; color is reserved for what a mark's identity needs it for. Palette,
roles and mark specs are the validated defaults from the ``dataviz`` skill
(``references/palette.md``): the first four categorical slots in their
documented, CVD-validated order, plus the eighth (red) for the one-series
"error" charts, which never appear beside another series and so need no pair
validated.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .curves import PlotSpec, Series

#: Fixed by entity, not by position in a given figure's series list -- the
#: categorical rule the dataviz skill states: color follows the entity, never
#: its rank within one chart.
_SERIES_COLOR = {
    "Analytic": "#2a78d6",  # categorical slot 1 (blue)
    "Simulation": "#eb6834",  # slot 2 (orange)
    "Board": "#1baf7a",  # slot 3 (aqua)
    "Hardware": "#eda100",  # slot 4 (yellow)
    "error": "#e34948",  # slot 8 (red) -- always alone in its chart
}

_SURFACE = "#fcfcfb"
_INK_PRIMARY = "#0b0b0b"
_INK_SECONDARY = "#52514e"
_INK_MUTED = "#898781"
_GRIDLINE = "#e1e0d9"
_BASELINE = "#c3c2b7"

_LINE_WIDTH = 2.0
_MARKER_SIZE = 8.0


def _plot_series(ax, x, series: Series) -> None:
    color = _SERIES_COLOR[series.label]
    if series.style == "scatter":
        ax.scatter(
            x, series.values, label=series.label, color=color, s=_MARKER_SIZE**2,
            edgecolors=_SURFACE, linewidths=0.5, zorder=3,
        )
        return
    ax.plot(
        x, series.values, label=series.label, color=color, linewidth=_LINE_WIDTH,
        linestyle="--" if series.style == "dashed" else "-",
        marker="o", markersize=_MARKER_SIZE / 2, zorder=3,
    )


def render(spec: PlotSpec, out_path: str) -> str:
    """Draw ``spec`` to ``out_path`` (a ``.png``). Returns ``out_path``.

    A gap (``None``) in a series breaks its line rather than interpolating
    across it or dropping the point from the x-axis -- matplotlib does this
    for free when a value is ``None``/``nan``, which is why curve extraction
    leaves gaps as ``None`` instead of skipping them.
    """
    fig, ax = plt.subplots(figsize=(9, 5), facecolor=_SURFACE)
    ax.set_facecolor(_SURFACE)

    x_pos = list(range(len(spec.x)))
    for series in spec.series:
        _plot_series(ax, x_pos, series)

    if spec.reference is not None:
        line_style = "--" if spec.reference_label else ":"
        ax.axhline(spec.reference, color=_BASELINE, linewidth=1.2, linestyle=line_style, zorder=1)
        if spec.reference_label:
            ax.annotate(
                spec.reference_label, xy=(0, spec.reference), xycoords=("axes fraction", "data"),
                xytext=(-8, 0), textcoords="offset points", ha="right", va="center",
                color=_INK_SECONDARY, fontsize=9, annotation_clip=False,
            )

    ax.set_yscale(spec.y_scale)
    ax.set_title("%s -- %s" % (spec.model, spec.title), color=_INK_PRIMARY, fontsize=13, loc="left")
    ax.set_ylabel(spec.y_label, color=_INK_SECONDARY)
    ax.set_xlabel("commit", color=_INK_SECONDARY)

    ax.grid(axis="y", color=_GRIDLINE, linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_BASELINE)
    ax.spines["bottom"].set_color(_BASELINE)
    ax.tick_params(colors=_INK_MUTED)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(spec.x, rotation=30, ha="right")

    # One series needs no legend box -- the title already names it.
    if len(spec.series) > 1:
        legend = ax.legend(frameon=False, loc="best", labelcolor=_INK_SECONDARY)
        for handle in legend.legend_handles:
            handle.set_alpha(1.0)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=_SURFACE)
    plt.close(fig)
    return out_path
