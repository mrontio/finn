# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""One plot's worth of curves, per hypothesis, out of a :class:`HistoryPoint` series.

Not read out of ``report.json``'s ``Evidence`` -- a verdict's evidence is only
the two numbers *that hypothesis* compared, and a trend wants every result set
the hypothesis touches, whichever way it came out. Each row below names the
result-set readers a hypothesis's own :func:`lib.judge.evaluate` reaches for and
pulls the same field straight off them, independent of the verdict.

A reader that resolves to :class:`~lib.report.Failed` for a point -- an
archive that never got a board run, a resource FINN's own estimator has no
model for -- is a gap in that curve (``None``), not a dropped point and not an
interpolated one: the gap is itself something worth seeing on a trend.
"""

from dataclasses import dataclass
from typing import Callable, Literal

from lib.archive import Archive, analytic, board, cycle_budget, facts, hardware, simulation
from lib.report import (
    Produced,
    Resource,
    SEMANTIC_TOL,
    max_relative_drift,
    name as hypothesis_name,
    used,
)
from lib.report import (
    AnalyticPredictsLatency,
    AnalyticPredictsThroughput,
    AnalyticPredictsUtilisation,
    BoardSemanticConservation,
    FpsTarget,
    SimulationPredictsBoard,
    SimulationSemanticConservation,
)

from .history import HistoryPoint

Style = Literal["dashed", "solid", "scatter"]
Reader = Callable[[Archive], "float | None"]


@dataclass(frozen=True)
class Series:
    """One curve: a label to put in the legend, and a value per commit."""

    label: str
    style: Style
    values: list["float | None"]


@dataclass(frozen=True)
class PlotSpec:
    """Everything :func:`plotting.plots.render` needs for one figure."""

    model: str
    title: str
    x: list[str]                       # commit hash (abbreviated), one per point
    series: list[Series]
    y_label: str
    y_scale: Literal["linear", "symlog"] = "linear"
    reference: "float | None" = None
    reference_label: "str | None" = None  # annotates the reference line at the y-axis


@dataclass(frozen=True)
class _Source:
    label: str
    style: Style
    read: Reader


def _cycles_field(reader, field: str) -> Reader:
    def read(archive: Archive) -> "float | None":
        stage = reader(archive)
        return float(getattr(stage.value.cycles, field)) if isinstance(stage, Produced) else None

    return read


def _utilisation_field(reader, resource: Resource) -> Reader:
    def read(archive: Archive) -> "float | None":
        stage = reader(archive)
        return used(stage.value.utilisation, resource) if isinstance(stage, Produced) else None

    return read


def _outputs_drift(reader_left, reader_right) -> Reader:
    """``error`` for the two semantic-conservation hypotheses.

    The same elementwise relative-error metric :func:`lib.judge.evaluate`
    already compares to a tolerance (``np.allclose``'s own quantity) -- read
    directly off the two sides' outputs rather than re-derived, and surfaced
    as "error" here rather than ``report.json``'s "drift" phrasing.
    """

    def read(archive: Archive) -> "float | None":
        left, right = reader_left(archive), reader_right(archive)
        if not (isinstance(left, Produced) and isinstance(right, Produced)):
            return None
        return max_relative_drift(left.value.outputs, right.value.outputs)

    return read


#: Throughput and latency are read off the same three sources and differ only
#: by which ``Cycles`` field -- the three-way Analytic/Simulation/Board split
#: the user's set table names for hypotheses 1-3.
def _cycle_sources(field: str) -> tuple[_Source, ...]:
    return (
        _Source("Analytic", "dashed", _cycles_field(analytic, field)),
        _Source("Simulation", "solid", _cycles_field(simulation, field)),
        _Source("Board", "solid", _cycles_field(board, field)),
    )


def _utilisation_sources(resource: Resource) -> tuple[_Source, ...]:
    return (
        _Source("Analytic", "dashed", _utilisation_field(analytic, resource)),
        _Source("Hardware", "solid", _utilisation_field(hardware, resource)),
    )


@dataclass(frozen=True)
class _Row:
    hypothesis: object
    sources: tuple[_Source, ...]
    y_label: str
    reference: "float | None" = None


#: The nine hypotheses (``AnalyticPredictsUtilisation`` spelled out over the
#: three resources FINN's own estimator covers -- LUT, RAM, DSP -- as the user
#: enumerated them, not all six ``Resource`` members).
_ROWS: tuple[_Row, ...] = (
    _Row(FpsTarget(), _cycle_sources("steady_state"), "cycles/frame"),
    _Row(AnalyticPredictsThroughput(), _cycle_sources("steady_state"), "cycles/frame"),
    _Row(AnalyticPredictsLatency(), _cycle_sources("latency"), "cycles of latency"),
    *(
        _Row(AnalyticPredictsUtilisation(resource), _utilisation_sources(resource), resource.value)
        for resource in (Resource.LUT, Resource.RAM, Resource.DSP)
    ),
    _Row(
        SimulationPredictsBoard(),
        (
            _Source("Simulation", "solid", _cycles_field(simulation, "steady_state")),
            _Source("Board", "solid", _cycles_field(board, "steady_state")),
        ),
        "cycles/frame",
    ),
    _Row(
        SimulationSemanticConservation(),
        (_Source("error", "solid", _outputs_drift(analytic, simulation)),),
        "relative error",
        reference=SEMANTIC_TOL,
    ),
    _Row(
        BoardSemanticConservation(),
        (_Source("error", "solid", _outputs_drift(simulation, board)),),
        "relative error",
        reference=0.0,  # exact: lib.judge.evaluate holds the board to rtlsim's own frames
    ),
)


def _series(points: list[HistoryPoint], sources: tuple[_Source, ...]) -> list[Series]:
    return [
        Series(label=source.label, style=source.style, values=[source.read(p.archive) for p in points])
        for source in sources
    ]


def build_plot_specs(model: str, points: list[HistoryPoint]) -> list[PlotSpec]:
    """One :class:`PlotSpec` per hypothesis, in the suite's own stated order."""
    x = [point.commit[:7] for point in points]
    return [
        PlotSpec(
            model=model,
            title=hypothesis_name(row.hypothesis),
            x=x,
            series=_series(points, row.sources),
            y_label=row.y_label,
            reference=row.reference,
        )
        for row in _ROWS
    ]


def fps_error_series(model: str, points: list[HistoryPoint]) -> PlotSpec:
    """How far each source's steady-state cycle count sits from the FPS budget.

    Percent error relative to ``cycle_budget(facts)``, scattered rather than
    lined: this is not a trend of a quantity but a per-commit, per-source
    reading of one -- Analytic, Simulation and Board each either side of 0%,
    which is where the target itself sits, called out with a dashed line
    annotated "0%" at the y-axis.
    """
    x, series_values = [], {"Analytic": [], "Simulation": [], "Board": []}
    reads = {label: _cycles_field(reader, "steady_state") for label, reader in (
        ("Analytic", analytic), ("Simulation", simulation), ("Board", board),
    )}
    for point in points:
        known = facts(point.archive)
        if not isinstance(known, Produced):
            continue
        budget = cycle_budget(known.value)
        x.append(point.commit[:7])
        for label, read in reads.items():
            value = read(point.archive)
            series_values[label].append(None if value is None else 100.0 * (value - budget) / budget)

    return PlotSpec(
        model=model,
        title="fps_target (error)",
        x=x,
        series=[Series(label=label, style="scatter", values=values) for label, values in series_values.items()],
        y_label="% error vs. target",
        y_scale="linear",
        reference=0.0,
        reference_label="0%",
    )
