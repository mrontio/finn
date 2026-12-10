# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Curve extraction: spot-checking the hypothesis -> reader table, not all nine
exhaustively, plus the FPS-error percentage math.
"""

import os
from datetime import datetime, timezone

import numpy as np

from lib.archive import (
    Artifact,
    Facts,
    Kind,
    dump_analytic,
    dump_board,
    dump_hardware,
    dump_simulation,
    open_archive,
    write_facts,
    write_manifest,
)
from lib.archive import Archive
from lib.report import (
    AnalyticResult,
    BoardResult,
    Cycles,
    HardwareResult,
    Produced,
    SimulationResult,
    Utilisation,
)

from plotting import curves
from plotting.history import HistoryPoint


def _facts(**overrides) -> Facts:
    return Facts(**(
        dict(
            name="model", board="VCK190", clock_period_ns=5.0, target_fps=100,
            batch=2, external_memory=False, build_id="0123456789ab",
        ) | overrides
    ))


def _frames(count: int = 2) -> tuple:
    return tuple(np.arange(4, dtype=np.int8) + frame for frame in range(count))


def _archive(tmp_path, name: str, *, steady=100, lut=1000, hw_lut=1050, board=None) -> Archive:
    root = os.path.join(str(tmp_path), name)
    os.makedirs(root, exist_ok=True)
    build: dict = {
        Artifact(Kind.FACTS): Produced(os.path.basename(write_facts(root, _facts())))
    }
    build |= dump_analytic(root, AnalyticResult(
        cycles=Cycles(total=steady * 2, latency=steady, steady_state=steady),
        utilisation=Utilisation(lut=lut, ff=None, bram=10, uram=0, dsp=4),
        outputs=_frames(),
    ))
    build |= dump_simulation(root, SimulationResult(
        cycles=Cycles(total=steady * 2, latency=steady, steady_state=steady), outputs=_frames(),
    ))
    build |= dump_hardware(root, HardwareResult(
        utilisation=Utilisation(lut=hw_lut, ff=2000, bram=11, uram=0, dsp=4),
        achieved_clock_mhz=250.0, wns_ns=1.0,
    ))
    write_manifest(root, "build", build)
    if board is not None:
        write_manifest(root, "board", dump_board(root, board, {"batch": 2}))
    return open_archive(root)


def _point(archive, when: datetime) -> HistoryPoint:
    return HistoryPoint(commit=when.isoformat(), when=when, archive=archive, verdicts=[])


def test_build_plot_specs_has_one_spec_per_hypothesis(tmp_path):
    points = [_point(_archive(tmp_path, "a"), datetime(2026, 1, 1, tzinfo=timezone.utc))]
    specs = curves.build_plot_specs("model", points)
    assert len(specs) == 9


def test_throughput_row_pulls_steady_state_cycles_from_all_three_sources(tmp_path):
    board = BoardResult(Cycles(total=400, latency=200, steady_state=200), outputs=_frames())
    points = [_point(_archive(tmp_path, "a", steady=100, board=board), datetime(2026, 1, 1, tzinfo=timezone.utc))]
    specs = curves.build_plot_specs("model", points)
    throughput = next(s for s in specs if s.title.startswith("analytic_predicts_throughput"))
    by_label = {series.label: series.values for series in throughput.series}
    assert by_label["Analytic"] == [100.0]
    assert by_label["Simulation"] == [100.0]
    assert by_label["Board"] == [200.0]
    assert throughput.series[0].style == "dashed"  # Analytic always dashed


def test_a_missing_board_result_is_a_gap_not_a_dropped_point(tmp_path):
    points = [_point(_archive(tmp_path, "a"), datetime(2026, 1, 1, tzinfo=timezone.utc))]
    specs = curves.build_plot_specs("model", points)
    throughput = next(s for s in specs if s.title.startswith("analytic_predicts_throughput"))
    by_label = {series.label: series.values for series in throughput.series}
    assert by_label["Board"] == [None]
    assert by_label["Analytic"] == [100.0]


def test_utilisation_row_reads_lut_from_analytic_and_hardware(tmp_path):
    points = [_point(_archive(tmp_path, "a", lut=1000, hw_lut=1050), datetime(2026, 1, 1, tzinfo=timezone.utc))]
    specs = curves.build_plot_specs("model", points)
    lut = next(s for s in specs if "lut" in s.title)
    by_label = {series.label: series.values for series in lut.series}
    assert by_label["Analytic"] == [1000.0]
    assert by_label["Hardware"] == [1050.0]


def test_semantic_conservation_rows_carry_their_tolerance_as_reference(tmp_path):
    points = [_point(_archive(tmp_path, "a"), datetime(2026, 1, 1, tzinfo=timezone.utc))]
    specs = curves.build_plot_specs("model", points)
    sim_conservation = next(s for s in specs if s.title == "simulation_semantic_conservation")
    assert sim_conservation.reference == 0.10
    assert sim_conservation.series[0].label == "error"
    assert sim_conservation.series[0].values == [0.0]  # identical frames -> zero drift


def test_fps_error_series_is_a_percentage_either_side_of_zero(tmp_path):
    # cycle_budget = clock_period_ns * target_fps' cycle budget; steady=100 vs whatever budget comes out.
    points = [_point(_archive(tmp_path, "a", steady=100), datetime(2026, 1, 1, tzinfo=timezone.utc))]
    spec = curves.fps_error_series("model", points)
    assert spec.y_scale == "linear"
    assert spec.reference == 0.0
    assert spec.reference_label == "0%"
    assert {series.label for series in spec.series} == {"Analytic", "Simulation", "Board"}
    assert all(series.style == "scatter" for series in spec.series)
    board_series = next(s for s in spec.series if s.label == "Board")
    assert board_series.values == [None]  # no board leg in this archive
