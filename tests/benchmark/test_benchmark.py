# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The benchmark hypotheses, asserted against one build per model.

Every model directory exporting a ``SPEC`` is collected automatically. The fast
tests at the top check the harness itself and need no toolchain.

Each hypothesis is its own test over a shared build, so a model that misses one
still reports a verdict on all the others.
"""

import pytest

import bench
import hashlib
import json
import numpy as np
import os
import shutil
import sys
import zipfile
from boards.v80.execute import _xfer_config
from lib.archive import (
    CONTENTS,
    REQUIRES,
    SCHEMA,
    Archive,
    Artifact,
    Facts,
    Kind,
    ResultSet,
    cycle_budget,
    dump_analytic,
    dump_board,
    dump_hardware,
    dump_simulation,
    key,
    missing,
    open_archive,
    parse_key,
    present,
    read_facts,
    read_manifest,
    resolve,
    verification_output,
    write_facts,
    write_manifest,
)
from lib.archive import analytic as analytic_of
from lib.archive import board as board_of
from lib.archive import facts as facts_of
from lib.archive import hardware as hardware_of
from lib.archive import report as report_of
from lib.archive import simulation as simulation_of
from lib.board import BACKENDS, Deployment, PynqHost, V80Host, backend_for
from lib.board_main import OWED, board_run, run_path
from lib.pack import PRUNED, pack, stage_harness, unpack
from lib.judge import evaluate, judge
from lib.config import CPPSIM, RTLSIM, Config, Device, N_INPUTS
from lib.report import (
    ESTIMATED,
    SEMANTIC_TOL,
    UTILISATION_TOL,
    Agreed,
    AnalyticPredictsLatency,
    AnalyticPredictsThroughput,
    AnalyticPredictsUtilisation,
    AnalyticResult,
    BoardResult,
    HYPOTHESES,
    BoardSemanticConservation,
    Cycles,
    Failed,
    FpsTarget,
    HardwareResult,
    Outcome,
    Produced,
    Refuted,
    Resource,
    SimulationPredictsBoard,
    SimulationResult,
    SimulationSemanticConservation,
    Hypothesis,
    Stage,
    StageFailed,
    Utilisation,
    counted_cycles,
    differing_frames,
    max_relative_drift,
    name,
    ram_kib,
    render,
    within,
)
from lib.result import (
    DEPLOYMENT,
    DEPLOYMENT_CONTENTS,
    SOURCES,
    _accelerator,
    _deployment,
    _suite_commit,
    _verification,
    ingest,
)
from lib.steps import (
    EXTERNAL_MEMORY_REPORT,
    MEMORY_ANCHOR,
    REFERENCE_ANCHOR,
    STEP_OWNER,
    STOCK,
    Phase,
    Step,
    StepInjection,
    _after_with_memory,
    _anchor_name,
    _before_with_reference,
    _fires,
    _record_external_memory,
    _resolve_steps,
)
from lib.util import uniform_frames
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.util.basic import qonnx_make_model
from types import SimpleNamespace
from typing import Any, TypeVar, assert_never, get_args

from benchmark import BenchmarkSpec, benchmark, discover

T = TypeVar("T")


def expect(stage: Stage[T]) -> T:
    match stage:
        case Produced(value):
            return value
        case Failed(reason):
            pytest.fail(reason)
        case _:
            assert_never(stage)


def assert_agreed(stage: Stage[Outcome]) -> None:
    """One verdict, as a pytest assertion.

    The evidence is the message either way: a failing hypothesis should name
    the two numbers that refuted it without anyone re-running the build.
    """
    outcome = expect(stage)
    assert isinstance(outcome, Agreed), render(outcome.evidence)


def assert_decided(hypothesis: Hypothesis, archive: Archive) -> None:
    """One hypothesis over one archive, decided or skipped for want of evidence.

    Absent evidence skips and unreadable evidence fails, which is the one place
    pytest and ``report.json`` differ: the record has to *state* that the card
    has not run, while a build host going red over a card that has not run yet
    would report a failure the numbers never alleged. A set that was written
    and will not read is a defect either way.
    """
    absent = missing(hypothesis, archive)
    if absent:
        pytest.skip(
            "%s needs %s, which no leg of this archive wrote"
            % (name(hypothesis), ", ".join(result.value for result in absent))
        )
    assert_agreed(evaluate(hypothesis, archive))


# --- the harness itself ----------------------------------------------------

_CUSTOM = Step("step_custom", lambda model, cfg: model)


def _one_node_model(attrs: dict) -> ModelWrapper:
    """A graph of one layer carrying ``attrs``, for the memory probe to read."""
    tensor = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
    node = helper.make_node(
        "MVAU_hls",
        ["x"],
        ["y"],
        name="the_layer",
        domain="finn.custom_op.fpgadataflow.hls",
        backend="fpgadataflow",
        **attrs,
    )
    graph = helper.make_graph([node], "probe", [tensor], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])])
    return ModelWrapper(qonnx_make_model(graph))


def resolved(injection: StepInjection) -> list[Any]:
    return [s if isinstance(s, str) else s.__name__ for s in _resolve_steps(injection)]


def test_default_pipeline_is_untouched():
    assert resolved(StepInjection()) == [phase.value for phase in Phase]


def test_replacing_a_phase_keeps_the_others_whole():
    steps = resolved(StepInjection(instead={Phase.OPTIMIZE_MODEL: (_CUSTOM,)}))
    assert steps[0] == Phase.PREPARE_MODEL.value
    assert steps[1] == "step_custom"
    assert steps[2] == Phase.CONVERT_TO_HARDWARE.value


def test_replacing_a_step_expands_only_its_phase():
    steps = resolved(StepInjection(instead={STOCK["step_qonnx_to_finn"]: (_CUSTOM,)}))
    assert steps[:2] == ["step_custom", "step_tidy_up"]
    assert steps[2] == Phase.OPTIMIZE_MODEL.value


@pytest.mark.parametrize(
    "injection",
    [
        # an anchor FINN does not know would silently never fire
        StepInjection(before={Step("step_tidyup", lambda m, c: m): ()}),
        # phases that branch on the model cannot be taken apart
        StepInjection(instead={STOCK["step_hw_ipgen"]: (_CUSTOM,)}),
        # the step injected around is gone, so the injection would be dropped
        StepInjection(
            before={STOCK["step_streamline"]: (_CUSTOM,)},
            instead={Phase.OPTIMIZE_MODEL: (_CUSTOM,)},
        ),
    ],
)
def test_unsound_injections_are_rejected(injection):
    with pytest.raises(ValueError):
        resolved(injection)


def test_every_stock_step_belongs_to_a_phase():
    assert set(STOCK) == set(STEP_OWNER)


def test_frames_sit_in_their_datatype():
    frames = uniform_frames((3, 32, 32), DataType["UINT8"], seed=0)
    assert frames.shape == (N_INPUTS, 3, 32, 32)
    assert frames.min() >= 0 and frames.max() <= 255


def test_frames_are_constant_per_seed():
    shape, dtype = (4,), DataType["UINT8"]
    assert np.array_equal(
        uniform_frames(shape, dtype, seed=7), uniform_frames(shape, dtype, seed=7)
    )
    assert not np.array_equal(
        uniform_frames(shape, dtype, seed=1), uniform_frames(shape, dtype, seed=2)
    )


def test_utilisation_reads_the_accelerator_without_its_interface():
    """The built side must cover what the estimate covers, and no more.

    ``(top)`` carries the shell and the DMA engines as well, and comparing it
    against a layer estimate made the hypothesis unmeetable for every model.
    """
    resources = {
        "(top)": {"LUT": 9000, "BRAM_36K": 5},
        # FINN gives the IODMA a partition of its own and puts the width
        # converter feeding it in there too: both are interface
        "StreamingDataflowPartition_0_IODMA_hls_0": {"LUT": 1000, "BRAM_36K": 2},
        "StreamingDataflowPartition_0_StreamingDataWidthConverter_rtl_0": {"LUT": 100},
        "StreamingDataflowPartition_1_MVAU_hls_0": {"LUT": 600, "BRAM_36K": 1},
        "StreamingDataflowPartition_1_MVAU_hls_1": {"LUT": 200, "BRAM_18K": 1},
        "StreamingDataflowPartition_2_IODMA_hls_0": {"LUT": 1000},
    }
    assert _accelerator(resources) == {"LUT": 800, "BRAM_36K": 1, "BRAM_18K": 1}


def test_utilisation_needs_something_to_read():
    with pytest.raises(ValueError):
        _accelerator({"(top)": {"LUT": 9000}})


def test_the_reference_step_has_somewhere_to_run():
    steps = resolved(StepInjection())
    anchor = _anchor_name(REFERENCE_ANCHOR)
    assert _fires(anchor, steps)
    before = _before_with_reference(StepInjection(), steps)
    assert [fn.__name__ for fn in before[anchor]] == ["step_reference_output"]


def test_a_spec_that_replaces_the_reference_anchor_is_rejected():
    injection = StepInjection(instead={Phase.CONVERT_TO_HARDWARE: (_CUSTOM,)})
    with pytest.raises(ValueError):
        _before_with_reference(injection, resolved(injection))


def test_the_memory_probe_has_somewhere_to_run():
    """Its anchor is a step inside a phase no spec may expand, so it always fires."""
    steps = resolved(StepInjection())
    anchor = _anchor_name(MEMORY_ANCHOR)
    assert _fires(anchor, steps)
    after = _after_with_memory(StepInjection(), steps)
    assert [fn.__name__ for fn in after[anchor]] == ["step_record_external_memory"]


def test_the_memory_probe_runs_after_what_a_spec_injected():
    """The probe reads the graph the spec's own deviations left behind."""
    injection = StepInjection(after={MEMORY_ANCHOR: (_CUSTOM,)})
    after = _after_with_memory(injection, resolved(injection))
    assert [fn.__name__ for fn in after[_anchor_name(MEMORY_ANCHOR)]] == [
        "step_custom",
        "step_record_external_memory",
    ]


@pytest.mark.parametrize(
    "mem_mode,mem_type,external",
    [
        ("internal_embedded", "", False),
        ("internal_decoupled", "", False),
        ("external", "", True),
        ("external_mem", "", True),
        ("dynamic", "", True),
        # MLO says it the other way: the loop names where its bodies stream from
        ("", "DDR", True),
        ("", "HBM", True),
        ("", "", False),
    ],
)
def test_the_probe_names_the_memory_the_design_reaches(
    tmp_path, monkeypatch, mem_mode, mem_type, external
):
    attrs = {k: v for k, v in (("mem_mode", mem_mode), ("mem_type", mem_type)) if v}
    model = _one_node_model(attrs)
    cfg = SimpleNamespace(output_dir=str(tmp_path))
    monkeypatch.setattr("lib.steps.is_fpgadataflow_node", lambda node: True)
    monkeypatch.setattr(
        "lib.steps.getCustomOp",
        lambda node: SimpleNamespace(
            get_nodeattr_types=lambda: {k: () for k in attrs},
            get_nodeattr=attrs.get,
        ),
    )

    assert _record_external_memory(model, cfg) is model
    with open(os.path.join(str(tmp_path), "report", EXTERNAL_MEMORY_REPORT)) as report:
        recorded = json.load(report)
    assert recorded["external"] is external
    assert recorded["nodes"] == (["the_layer"] if external else [])


# --- the verdicts, and the package that carries them -----------------------
#
# Everything below reaches a verdict from results stood up by hand, so the
# arithmetic the hypotheses turn on is checked without a build -- and so is the
# machinery the card depends on, which nothing on this host can run.


def _frames(count: int = 2, dtype=np.int8) -> tuple[np.ndarray, ...]:
    return tuple(np.arange(4, dtype=dtype) + frame for frame in range(count))


def _analytic_result(steady: int = 100, latency: int | None = None, **utilisation) -> AnalyticResult:
    totals = dict(lut=1000, ff=None, bram=10, uram=0, dsp=4) | utilisation
    return AnalyticResult(
        cycles=_cycles(steady, latency),
        utilisation=Utilisation(**totals),
        outputs=_frames(),
    )


def _simulation_result(
    steady: int = 100, outputs=None, latency: int | None = None
) -> SimulationResult:
    return SimulationResult(
        cycles=_cycles(steady, latency),
        outputs=_frames() if outputs is None else outputs,
    )


def _scaled_analytic(factor: float) -> AnalyticResult:
    "cppsim frames that are the rtlsim ones off by a fixed relative amount."
    analytic = _analytic_result()
    scaled = tuple(frame * factor for frame in _frames())
    return AnalyticResult(analytic.cycles, analytic.utilisation, scaled)


def _cycles(steady: int, latency: int | None) -> Cycles:
    "Latency defaults to the steady state, so a test naming one says only that."
    return Cycles(total=steady * 2, latency=steady if latency is None else latency, steady_state=steady)


def _hardware_result(**utilisation) -> HardwareResult:
    totals = dict(lut=1050, ff=2000, bram=11, uram=0, dsp=4) | utilisation
    return HardwareResult(
        utilisation=Utilisation(**totals), achieved_clock_mhz=250.0, wns_ns=1.0
    )


def _board_result(steady: int, outputs=None) -> BoardResult:
    return BoardResult(
        cycles=_cycles(steady, None), outputs=_frames() if outputs is None else outputs
    )


def _facts(**overrides) -> Facts:
    return Facts(
        **(
            dict(
                name="model",
                board="VCK190",
                clock_period_ns=5.0,
                target_fps=100,
                batch=2,
                external_memory=False,
                build_id="0123456789ab",
            )
            | overrides
        )
    )


def _archive(tmp_path, *, facts=None, board=None, **results) -> Archive:
    """An archive holding the three build sets, and the card's if asked for.

    The sets are the same hand-made ones the verdicts are decided from above, so
    a test can say what it is about by naming only the set it changes. A set
    given as ``Failed`` is *declared* failed rather than left out, which is how
    a real leg records a result that would not read.
    """
    root = str(tmp_path)
    produced = dict(
        analytic=_analytic_result(), simulation=_simulation_result(), hardware=_hardware_result()
    ) | results
    dump = dict(analytic=dump_analytic, simulation=dump_simulation, hardware=dump_hardware)
    build: dict = {
        Artifact(Kind.FACTS): Produced(
            os.path.basename(write_facts(root, _facts() if facts is None else facts))
        )
    }
    for which, result in produced.items():
        if isinstance(result, Failed):
            build |= {artifact: result for artifact in CONTENTS[ResultSet[which.upper()]]}
        else:
            build |= dump[which](root, result)
    write_manifest(root, "build", build)
    if board is not None:
        measured = BoardResult(Cycles(200, 100, 100), _frames()) if board is True else board
        write_manifest(root, "board", dump_board(root, measured, {"batch": 2}))
    return open_archive(root)


def test_a_hypothesis_over_a_missing_result_has_no_verdict(tmp_path):
    """A result that would not read is not a refutation of anything."""
    archive = _archive(tmp_path, analytic=Failed("no report"), board=True)
    verdict = evaluate(AnalyticPredictsThroughput(), archive)
    assert isinstance(verdict, Failed) and "no report" in verdict.reason


def test_a_hypothesis_over_a_result_set_nobody_wrote_has_no_verdict(tmp_path):
    """And neither is a card that has not run yet.

    The two read differently on purpose: "the estimate would not parse" names a
    build that went wrong, and "there is no board result" names a leg that has
    not happened. Refuting either would allege something the numbers do not.
    """
    verdict = evaluate(SimulationPredictsBoard(), _archive(tmp_path))
    assert isinstance(verdict, Failed) and "board result" in verdict.reason


def test_an_unestimated_resource_has_no_verdict(tmp_path):
    """There is no analytic FF model, so no claim about FF can be refuted."""
    verdict = evaluate(AnalyticPredictsUtilisation(Resource.FF), _archive(tmp_path))
    assert isinstance(verdict, Failed)


def test_a_design_that_reaches_off_chip_withdraws_the_throughput_claim(tmp_path):
    """rtlsim drives external memory from a model with no contention, no refresh
    and no other master on the bus, so for a design that goes off-chip the
    simulated cycle count is not a prediction of the card's.

    Conservation is not withdrawn with it: where the weights were read from has
    no bearing on what was computed.
    """
    archive = _archive(tmp_path, facts=_facts(external_memory=True), board=True)
    withdrawn = evaluate(SimulationPredictsBoard(), archive)
    assert isinstance(withdrawn, Failed) and "off-chip" in withdrawn.reason
    assert "cycles/frame" in withdrawn.reason  # it still says what it measured
    assert isinstance(expect(evaluate(BoardSemanticConservation(), archive)), Agreed)


def test_the_two_kinds_of_block_are_counted_in_the_same_unit():
    """A BRAM-18K is 2.25 KiB and a URAM 36 KiB, so sixteen of one is one of the other."""
    assert ram_kib(Utilisation(None, None, 16, 0, None)) == 36.0
    assert ram_kib(Utilisation(None, None, 0, 1, None)) == 36.0
    assert ram_kib(Utilisation(None, None, 4, 2, None)) == 81.0
    # a design with no URAM at all still has a RAM figure
    assert ram_kib(Utilisation(None, None, 8, None, None)) == 18.0
    assert ram_kib(Utilisation(None, None, None, None, None)) is None


def _budget(cycles: float) -> Facts:
    """Facts whose clock and target come to exactly ``cycles`` per frame.

    :class:`FpsTarget` carries no budget of its own any more -- it is derived
    from the facts the build was configured with -- so a test that wants a
    particular ceiling states the device that asks for it.
    """
    return _facts(target_fps=1_000_000, clock_period_ns=1000.0 / cycles)


@pytest.mark.parametrize(
    "hypothesis,archive,agreed",
    [
        (FpsTarget(), dict(facts=_budget(125), board=True), True),
        # the budget is a ceiling, not a bound to clear
        (FpsTarget(), dict(facts=_budget(100), board=True), True),
        (FpsTarget(), dict(facts=_budget(80), board=True), False),
        (AnalyticPredictsThroughput(), dict(board=True), True),
        (
            AnalyticPredictsThroughput(),
            dict(analytic=_analytic_result(steady=200), board=True),
            False,
        ),
        # the two cycle claims are decided apart: same steady state, different fill
        (AnalyticPredictsLatency(), dict(analytic=_analytic_result(latency=105), board=True), True),
        (
            AnalyticPredictsLatency(),
            dict(analytic=_analytic_result(latency=200), board=True),
            False,
        ),
        (
            AnalyticPredictsThroughput(),
            dict(analytic=_analytic_result(latency=200), board=True),
            True,
        ),
        (AnalyticPredictsUtilisation(Resource.DSP), {}, True),
        # 1000 estimated against 1050 built is within 10%; 2000 is not
        (AnalyticPredictsUtilisation(Resource.LUT), {}, True),
        (AnalyticPredictsUtilisation(Resource.LUT), dict(analytic=_analytic_result(lut=2000)), False),
        # 10 BRAM-18K is 22.5 KiB against the 11 built, 24.75 KiB: within 10%
        (AnalyticPredictsUtilisation(Resource.RAM), {}, True),
        # one URAM is 36 KiB, which 22.5 KiB of BRAM does not come near
        (
            AnalyticPredictsUtilisation(Resource.RAM),
            dict(hardware=_hardware_result(bram=0, uram=1)),
            False,
        ),
        # BRAM spent one side and URAM the other is the same memory either way
        (
            AnalyticPredictsUtilisation(Resource.RAM),
            dict(
                analytic=_analytic_result(bram=0, uram=1),
                hardware=_hardware_result(bram=16, uram=0),
            ),
            True,
        ),
        (SimulationSemanticConservation(), {}, True),
        (
            SimulationSemanticConservation(),
            dict(simulation=_simulation_result(outputs=_frames(count=1))),
            False,
        ),
        (
            SimulationSemanticConservation(),
            dict(simulation=_simulation_result(outputs=_frames(dtype=np.int16))),
            True,  # equal values in a wider type are the same frame
        ),
        (
            SimulationSemanticConservation(),
            dict(analytic=_scaled_analytic(1.0 + SEMANTIC_TOL / 2)),
            True,
        ),
        (
            SimulationSemanticConservation(),
            dict(analytic=_scaled_analytic(1.0 + 2 * SEMANTIC_TOL)),
            False,
        ),
        # the card's two, decided from the same archive as the rest
        (SimulationPredictsBoard(), dict(board=_board_result(102)), True),
        (SimulationPredictsBoard(), dict(board=_board_result(200)), False),
        (BoardSemanticConservation(), dict(board=_board_result(102)), True),
        (
            BoardSemanticConservation(),
            # rtlsim is reproduced exactly or not at all: half a bit is a refutation
            dict(board=_board_result(102, outputs=_frames(count=2, dtype=np.int16))),
            True,
        ),
        (
            BoardSemanticConservation(),
            dict(board=_board_result(102, outputs=_frames(count=1))),
            False,
        ),
    ],
)
def test_a_hypothesis_states_the_numbers_that_decided_it(tmp_path, hypothesis, archive, agreed):
    outcome = expect(evaluate(hypothesis, _archive(tmp_path, **archive)))
    assert isinstance(outcome, Agreed if agreed else Refuted)
    assert render(outcome.evidence)


@pytest.mark.parametrize(
    "hypothesis,archive,measured,reference,unit,tolerance",
    [
        (FpsTarget(), dict(facts=_budget(125), board=True), 100, 125, "cycles/frame", None),
        (AnalyticPredictsThroughput(), dict(board=True), 100, 100, "cycles/frame", 0.10),
        (AnalyticPredictsLatency(), dict(board=True), 100, 100, "cycles of latency", 0.10),
        (AnalyticPredictsUtilisation(Resource.LUT), {}, 1000, 1050, "lut", 0.10),
        (AnalyticPredictsUtilisation(Resource.RAM), {}, 22.5, 24.75, "ram", 0.10),
        (SimulationSemanticConservation(), {}, 0.0, None, "relative drift", 0.10),
        (
            SimulationPredictsBoard(),
            dict(board=_board_result(102)),
            102,
            100,
            "cycles/frame",
            0.05,
        ),
        (
            BoardSemanticConservation(),
            dict(board=_board_result(102)),
            0.0,
            None,
            "relative drift",
            0.0,
        ),
    ],
)
def test_the_evidence_names_the_two_numbers_it_compared(
    tmp_path, hypothesis, archive, measured, reference, unit, tolerance
):
    """The evidence is a record, so a reader of the report parses it.

    ``reference`` is the yardstick in every arm -- the denominator ``within``
    divides by -- and ``measured`` the quantity under test. Pinning the pair per
    hypothesis is what stops the two silently swapping.
    """
    evidence = expect(evaluate(hypothesis, _archive(tmp_path, **archive))).evidence
    assert (evidence.measured, evidence.reference) == (measured, reference)
    assert (evidence.unit, evidence.tolerance) == (unit, tolerance)


def test_a_tolerance_is_measured_against_the_reference(tmp_path):
    """324 KiB estimated against 360 KiB built sits exactly on the 10% line.

    One way round that is agreement and the other is a refutation, so this is
    the case that catches the denominator being flipped -- which no amount of
    comfortably-inside-tolerance fixture would.
    """
    outcome = expect(
        evaluate(
            AnalyticPredictsUtilisation(Resource.RAM),
            _archive(
                tmp_path,
                analytic=_analytic_result(bram=144, uram=0),
                hardware=_hardware_result(bram=0, uram=10),
            ),
        )
    )
    evidence = outcome.evidence
    assert (evidence.measured, evidence.reference) == (324.0, 360.0)
    assert isinstance(outcome, Agreed)
    assert not within(evidence.reference, evidence.measured, UTILISATION_TOL)


@pytest.mark.parametrize(
    "hypothesis,archive,sentence",
    [
        (FpsTarget(), dict(facts=_budget(125), board=True), "100 cycles/frame simulated, 125 allowed"),
        (
            AnalyticPredictsThroughput(),
            dict(board=True),
            "estimated 100 cycles/frame, simulated 100 (+0.0%)",
        ),
        (
            AnalyticPredictsLatency(),
            dict(board=True),
            "estimated 100 cycles of latency, simulated 100 (+0.0%)",
        ),
        (AnalyticPredictsUtilisation(Resource.LUT), {}, "lut: estimated 1000, built 1050 (-4.8%)"),
        (AnalyticPredictsUtilisation(Resource.RAM), {}, "ram: estimated 22.5, built 24.75 (-9.1%)"),
        (
            SimulationSemanticConservation(),
            {},
            "2 frames, cppsim against rtlsim: worst relative drift 0, allowed 0.1",
        ),
        (
            SimulationPredictsBoard(),
            dict(board=_board_result(102)),
            "simulated 100 cycles/frame, measured 102 (+2.0%); "
            "estimated 100, fmax 250.0 MHz (WNS 1.000 ns)",
        ),
        (
            BoardSemanticConservation(),
            dict(board=_board_result(102)),
            "2 frames, the board against rtlsim: worst relative drift 0, allowed 0",
        ),
    ],
)
def test_render_says_the_evidence_in_one_line(tmp_path, hypothesis, archive, sentence):
    """What a reader at a terminal sees, derived from the record rather than
    stored beside it, so the prose cannot drift from the numbers under it."""
    assert render(expect(evaluate(hypothesis, _archive(tmp_path, **archive))).evidence) == sentence


def test_a_hypothesis_is_named_the_same_in_the_report_as_in_the_specification():
    """The name is what a consumer of ``report.json`` keys on, so it is derived
    from the claim rather than written down a second place that can disagree."""
    assert name(FpsTarget()) == "fps_target"
    assert name(AnalyticPredictsUtilisation(Resource.RAM)) == "analytic_predicts_utilisation:ram"
    assert len({name(hypothesis) for hypothesis in HYPOTHESES}) == len(HYPOTHESES)


def test_the_report_says_what_it_could_not_decide(tmp_path):
    """Nine entries whatever the archive holds.

    A report that listed only what it could decide would be silent about what
    it could not, and "the card has not run" is the thing a record of a
    half-finished benchmark most has to say.
    """
    archive = _archive(tmp_path)
    path = judge(archive)
    with open(path) as source:
        written = json.load(source)

    assert os.path.basename(path) == os.path.basename(expect(report_of(open_archive(archive.root))))
    assert written["present"] == ["analytic", "simulation", "hardware"]
    assert written["facts"]["name"] == "model"
    said = {entry["hypothesis"]: entry for entry in written["verdicts"]}
    assert len(said) == len(HYPOTHESES)
    assert said["analytic_predicts_utilisation:lut"]["state"] == "agreed"
    assert said["analytic_predicts_utilisation:lut"]["evidence"]["measured"] == 1000
    assert said["simulation_predicts_board"]["state"] == "failed"
    assert "board" in said["simulation_predicts_board"]["said"]


def test_the_worst_drift_is_what_the_tolerance_thresholds():
    """The number ``np.allclose(rtol=tol, atol=0.0)`` decides on, reported.

    ``None`` where the two sides are not comparable at all, which is not the
    same as agreeing: a frame count that does not match has no drift to state.
    """
    frames = _frames()
    assert max_relative_drift(frames, frames) == 0.0
    assert max_relative_drift(frames, _frames(count=1)) is None
    assert max_relative_drift((np.zeros(4),), (np.zeros(3),)) is None
    scaled = tuple(frame * (1.0 + SEMANTIC_TOL / 2) for frame in frames)
    assert max_relative_drift(scaled, frames) == pytest.approx(SEMANTIC_TOL / 2)
    # a reference element of zero the other side missed is infinitely far off
    assert max_relative_drift((np.ones(2),), (np.zeros(2),)) == float("inf")


# --- the archive -----------------------------------------------------------
#
# A directory three machines write into and none of them edits another's work.
# Everything here is over a fabricated one: what the legs put in it is their
# business, and this is the algebra that holds whatever they put.


@pytest.mark.parametrize(
    "artifact",
    [Artifact(Kind.FACTS), Artifact(Kind.DEPLOYMENT_HANDOFF), verification_output("cppsim", 10)],
)
def test_an_artifact_is_its_manifest_key(artifact):
    """The key is the schema, so it has to survive the round trip exactly."""
    assert parse_key(key(artifact)) == artifact


def test_resolution_is_the_union_of_the_fragments(tmp_path):
    """Two legs, two declarations, one archive that answers for both."""
    archive = _archive(tmp_path, board=True)
    assert set(archive.fragments) == {"board", "build"}
    for artifact in (Artifact(Kind.ANALYTIC_CYCLES), Artifact(Kind.BOARD_OUTPUTS)):
        assert isinstance(resolve(archive, artifact), Produced)
    assert present(archive) == set(ResultSet)


def test_two_legs_declaring_one_artifact_is_a_failure(tmp_path):
    """Not last-writer-wins: the legs have disjoint jobs, so an overlap means
    this archive is a merge of two builds that were never the same build."""
    _archive(tmp_path)
    write_manifest(str(tmp_path), "board", {Artifact(Kind.ANALYTIC_CYCLES): Produced("x.json")})
    outcome = resolve(open_archive(str(tmp_path)), Artifact(Kind.ANALYTIC_CYCLES))
    assert isinstance(outcome, Failed) and "merges two builds" in outcome.reason


def test_what_was_owed_and_what_nobody_owed_do_not_read_the_same(tmp_path):
    """Three ways to have nothing, and a record that says which."""
    write_manifest(
        str(tmp_path),
        "build",
        {
            Artifact(Kind.RTLSIM_PERFORMANCE): Failed("the build did not write it"),
            Artifact(Kind.FACTS): Produced("facts.json"),
        },
    )
    archive = open_archive(str(tmp_path))
    reasons = {
        kind: resolve(archive, Artifact(kind)).reason
        for kind in (Kind.RTLSIM_PERFORMANCE, Kind.FACTS, Kind.REPORT)
    }
    assert "the build did not write it" in reasons[Kind.RTLSIM_PERFORMANCE]
    assert "which is not there" in reasons[Kind.FACTS]
    assert "no leg declares" in reasons[Kind.REPORT]


def test_the_facts_are_refused_when_they_are_not_this_schema(tmp_path):
    """``external_memory`` moved out of the hardware result, so an archive from
    before that reads as a design that never touched off-chip memory."""
    facts = _facts()
    path = write_facts(str(tmp_path), facts)
    assert read_facts(path) == facts
    assert cycle_budget(facts) == pytest.approx(2.0e6)

    with open(path) as source:
        payload = json.load(source)
    with open(path, "w") as out:
        json.dump(payload | {"schema": SCHEMA - 1}, out)
    with pytest.raises(ValueError):
        read_facts(path)


def test_every_hypothesis_declares_what_it_needs():
    """The matrix the suite was specified by, kept answerable for every member.

    A hypothesis absent from ``REQUIRES`` would raise rather than report, and
    one that declares nothing would be judged against an empty archive.
    """
    stated = set(get_args(Hypothesis))
    assert stated == set(REQUIRES)
    assert all(REQUIRES.values())
    assert set(CONTENTS) == set(ResultSet)


def test_a_hypothesis_names_the_result_sets_its_archive_has_not_got(tmp_path):
    """A build-only archive can decide four of the nine and must say so for the
    other five, rather than refuting them for want of a card."""
    archive = _archive(tmp_path)
    assert present(archive) == set(ResultSet) - {ResultSet.BOARD}
    assert missing(AnalyticPredictsUtilisation(Resource.LUT), archive) == []
    assert missing(SimulationPredictsBoard(), archive) == [ResultSet.BOARD]
    assert missing(FpsTarget(), archive) == [ResultSet.BOARD]


def test_the_result_sets_survive_the_archive_unchanged(tmp_path):
    """The frames the card compares are rtlsim's own, bit for bit.

    ``ff`` is ``None`` on every analytic result there is and has to stay
    ``None`` rather than become a zero; a float that round-tripped through
    decimal text would not compare equal; and ``arr_10`` sorts before ``arr_2``
    as text, so frame 10 is only the eleventh frame if it is read by number.
    """
    frames = tuple(np.arange(3, dtype=np.int8) + frame for frame in range(12))
    written = AnalyticResult(Cycles(300, 100, 7), Utilisation(1, None, 2, 3, 4), frames)
    archive = _archive(
        tmp_path,
        analytic=written,
        simulation=_simulation_result(outputs=frames),
        hardware=_hardware_result(),
    )

    read = expect(analytic_of(archive))
    assert read.cycles == written.cycles
    assert read.utilisation == written.utilisation and read.utilisation.ff is None
    assert differing_frames(read.outputs, frames) == []
    assert read.outputs[0].dtype == np.int8
    assert np.array_equal(expect(simulation_of(archive)).outputs[10], frames[10])
    assert expect(hardware_of(archive)) == _hardware_result()


def test_the_report_is_reached_like_anything_else(tmp_path):
    """The whole of what this suite offers whatever parses it next: a path,
    through the manifest, so nothing downstream learns the layout."""
    archive = _archive(tmp_path)
    assert isinstance(report_of(archive), Failed)

    (tmp_path / "report.json").write_text("{}")
    write_manifest(str(tmp_path), "judge", {Artifact(Kind.REPORT): Produced("report.json")})
    assert report_of(open_archive(str(tmp_path))) == Produced(str(tmp_path / "report.json"))


def test_a_board_with_no_backend_is_not_packaged():
    assert backend_for("Pynq-Z1") is None


def test_every_backend_module_is_there():
    """``run_board`` imports the backend by name on the card, not here."""
    suite = os.path.dirname(os.path.abspath(__file__))
    for module in BACKENDS.values():
        assert os.path.isfile(os.path.join(suite, *module.split(".")) + ".py")


def _deployment_tree(root) -> Deployment:
    for part in ("bitstreams", "python", "config", "reference", "logs"):
        (root / "deployment" / part).mkdir(parents=True)
    (root / "deployment" / "bitstreams" / "design_top.pdi").write_bytes(b"pdi")
    (root / "deployment" / "config" / "xfer_config.txt").write_text("pci_bus=21\nmode=mm\n")
    (root / "deployment" / "logs" / "vivado.log").write_text("x" * 1000)
    return Deployment(
        name="model", board="V80", directory=str(root / "deployment"), clock_period_ns=4.0
    )


def _vck190_deployment_tree(root) -> Deployment:
    """What ``boards.vck190.build`` stages: a PL PDI, its handoff and the driver."""
    for part in ("bitstreams", "python", "reference", "logs"):
        (root / "deployment" / part).mkdir(parents=True)
    (root / "deployment" / "bitstreams" / "finn-accel.pdi").write_bytes(b"pdi")
    (root / "deployment" / "bitstreams" / "finn-accel.hwh").write_text("<hwh/>")
    (root / "deployment" / "python" / "driver.py").write_text("io_shape_dict = {}\n")
    (root / "deployment" / "logs" / "vivado.log").write_text("x" * 1000)
    return Deployment(
        name="model", board="VCK190", directory=str(root / "deployment"), clock_period_ns=5.0
    )


def _kv260_deployment_tree(root) -> Deployment:
    """What ``boards.kv260.build`` stages: the same shape, a ``.bit`` not a PDI."""
    for part in ("bitstreams", "python", "reference", "logs"):
        (root / "deployment" / part).mkdir(parents=True)
    (root / "deployment" / "bitstreams" / "finn-accel.bit").write_bytes(b"bit")
    (root / "deployment" / "bitstreams" / "finn-accel.hwh").write_text("<hwh/>")
    (root / "deployment" / "python" / "driver.py").write_text("io_shape_dict = {}\n")
    (root / "deployment" / "logs" / "vivado.log").write_text("x" * 1000)
    return Deployment(
        name="model", board="KV260_SOM", directory=str(root / "deployment"), clock_period_ns=10.0
    )


def _aup_zu3_deployment_tree(root) -> Deployment:
    """What ``boards.aup_zu3.build`` stages: the KV260's tree, a different card.

    Two Zynq UltraScale+ boards driven by the same PYNQ runtime owe the same
    four pieces, so the trees differ only in the board the deployment names.
    """
    staged = _kv260_deployment_tree(root)
    return Deployment(
        name=staged.name,
        board="AUP-ZU3_8GB",
        directory=staged.directory,
        clock_period_ns=staged.clock_period_ns,
    )


def _packed(tmp_path, board: str, exclude: tuple[str, ...] = ()) -> tuple[str, set[str]]:
    """An ingested archive, staged and zipped; the zip's path and its names."""
    root = ingest(_spec(board), _build_tree(tmp_path / "build", board), str(tmp_path / "a"))
    stage_harness(root, board)
    out = pack(root, str(tmp_path / "model.zip"), exclude)
    with zipfile.ZipFile(out) as package:
        return out, set(package.namelist())


def test_the_archive_holds_everything_the_card_needs(tmp_path):
    """The card has no FINN, no build directory and no copy of this suite."""
    _, names = _packed(tmp_path, "V80")

    assert {"__main__.py", "facts.json", "manifest.build.json"} <= names
    assert {"lib/report.py", "lib/archive.py", "lib/board.py", "lib/pack.py"} <= names
    assert "boards/v80/execute.py" in names
    assert {"analytic/cycles.json", "simulation/outputs.npz", "hardware/utilisation.json"} <= names
    assert "deployment/bitstreams/design_top.pdi" in names
    # the FINN-free claim, asserted rather than implied: these import FINN and
    # the machine holding the card has none
    assert not {"lib/result.py", "lib/config.py", "lib/steps.py"} & names
    # build-machine diagnostics are megabytes and nothing on the card reads them
    assert not any(name.startswith("deployment/logs/") for name in names)


def test_the_vck190_archive_carries_its_own_backend(tmp_path):
    """A different card, a different runtime: PYNQ reads the overlay off the handoff."""
    _, names = _packed(tmp_path, "VCK190")

    assert "boards/vck190/execute.py" in names
    assert "boards/v80/execute.py" not in names
    # the shell build imports FINN and has already run; only the runtime travels
    assert "boards/vck190/build.py" not in names
    assert {
        "deployment/bitstreams/finn-accel.pdi",
        "deployment/bitstreams/finn-accel.hwh",
    } <= names


def test_the_kv260_archive_carries_its_own_backend(tmp_path):
    """The same PYNQ runtime as the VCK190, over a bitstream rather than a PDI."""
    _, names = _packed(tmp_path, "KV260_SOM")

    assert "boards/kv260/execute.py" in names
    assert "boards/vck190/execute.py" not in names
    assert "boards/kv260/build.py" not in names
    assert {
        "deployment/bitstreams/finn-accel.bit",
        "deployment/bitstreams/finn-accel.hwh",
    } <= names


def test_the_aup_zu3_archive_carries_its_own_backend(tmp_path):
    """The same runtime as the KV260's, and still the AUP-ZU3's own copy of it.

    The two Zynq boards' deployments are shaped alike, so this is the test that
    says which backend travelled: a card is sent the runtime for the card it
    is, and nothing resolves one board's execute module off another's name.
    """
    _, names = _packed(tmp_path, "AUP-ZU3_8GB")

    assert "boards/aup_zu3/execute.py" in names
    assert "boards/kv260/execute.py" not in names
    assert "boards/aup_zu3/build.py" not in names
    assert {
        "deployment/bitstreams/finn-accel.bit",
        "deployment/bitstreams/finn-accel.hwh",
    } <= names


def test_the_archive_round_trips_unchanged(tmp_path):
    """A zip is the transport encoding of a directory, and nothing more.

    Every result set has to read the same on the far side: the card compares
    frames bit for bit, ``ff`` is ``None`` on every analytic result there is
    and has to survive as ``None`` rather than become a zero, and
    ``external_memory`` decides on the card whether a claim is made at all.
    """
    out, _ = _packed(tmp_path, "VCK190")
    there = open_archive(unpack(out, str(tmp_path / "card")))
    here = open_archive(str(tmp_path / "a" / "model"))

    assert present(there) == present(here)
    assert expect(facts_of(there)) == expect(facts_of(here))
    assert expect(analytic_of(there)).utilisation.ff is None
    assert expect(hardware_of(there)) == expect(hardware_of(here))
    for read in (analytic_of, simulation_of):
        # field by field: a tuple of arrays has no truth value to compare on
        assert expect(read(there)).cycles == expect(read(here)).cycles
        assert differing_frames(expect(read(there)).outputs, expect(read(here)).outputs) == []
    # a frame that round-tripped through decimal text would not compare equal
    frames = expect(analytic_of(there)).outputs
    assert differing_frames(frames, _frames(count=N_INPUTS)) == []
    assert frames[0].dtype == np.int8


def test_what_was_left_out_of_a_package_says_so(tmp_path):
    """A pruned subtree is declared, not silently absent.

    The card is sent the deployment and returns everything but it, so a second
    run against what came back has no bitstream to program. It should be told
    that, rather than discover it as a ``FileNotFoundError`` three imports in.
    """
    out, names = _packed(tmp_path, "VCK190", exclude=("deployment",))
    assert not any(name.startswith("deployment/") for name in names)

    there = open_archive(unpack(out, str(tmp_path / "card")))
    pruned = resolve(there, Artifact(Kind.DEPLOYMENT_BITSTREAM))
    assert isinstance(pruned, Failed) and PRUNED in pruned.reason
    # and the archive it was packed from still has every byte of it
    here = open_archive(str(tmp_path / "a" / "model"))
    assert isinstance(resolve(here, Artifact(Kind.DEPLOYMENT_BITSTREAM)), Produced)
    # pruning the deployment costs none of the evidence a verdict is reached on
    assert present(there) == present(here)


def test_an_archive_with_no_backend_is_not_packed(tmp_path):
    """Nothing to send: FINN's own shell flow is the whole story for these."""
    root = ingest(_spec("Pynq-Z1"), _build_tree(tmp_path / "build", "V80"), str(tmp_path / "a"))
    with pytest.raises(ValueError):
        stage_harness(root, "Pynq-Z1")


# --- the board leg: zip -> zip ---------------------------------------------


def _card(cycles=Cycles(600, 120, 160), frames=None):
    """A card, as the one thing anything on the far side calls it for.

    The ``backend`` seam the real path takes too: a module with an ``execute``,
    named lazily so the build steps -- which import FINN -- never travel.
    """
    outputs = _frames(count=N_INPUTS) if frames is None else frames
    return SimpleNamespace(
        execute=lambda deployment, host, batch: BoardResult(cycles=cycles, outputs=outputs)
    )


def _on_the_card(tmp_path, board="VCK190", backend=None, **kwargs) -> tuple[str, str]:
    """A built archive carried to a card and run. The two zips, in order."""
    root = ingest(_spec(board), _build_tree(tmp_path / "build", board), str(tmp_path / "a"))
    stage_harness(root, board)
    # beside the archive, as ``benchmark`` packs it: the judge finds the two
    # halves by name, and a zip somewhere else is a pair that cannot be rejoined
    package = pack(root, root + ".zip")
    out = board_run(
        package,
        PynqHost(),
        backend=_card() if backend is None else backend,
        work=str(tmp_path / "card"),
        **kwargs,
    )
    return package, out


def _digest(path: str) -> str:
    with open(path, "rb") as source:
        return hashlib.sha256(source.read()).hexdigest()


def test_the_card_packs_its_answer_beside_what_it_was_given(tmp_path):
    """``board_run :: ZipOnDisk -> ZipOnDisk``, and the input is read-only.

    A leg that wrote back into what it was given would leave no way to tell a
    second run from a different build, and the build host's evidence is what
    every verdict has to stay re-derivable from.
    """
    package, out = _on_the_card(tmp_path)
    assert out == run_path(package) == str(tmp_path / "a" / "model_run.zip")
    assert os.path.isfile(out)

    before = _digest(package)
    again = board_run(package, PynqHost(), backend=_card(), work=str(tmp_path / "twice"))
    assert again == out and _digest(package) == before


def test_what_the_card_sends_home_is_the_measurement_and_not_the_bitstream(tmp_path):
    """Everything but ``deployment/``: it was sent to program the card once."""
    _, out = _on_the_card(tmp_path)
    with zipfile.ZipFile(out) as returned:
        names = set(returned.namelist())

    assert not any(name.startswith("deployment/") for name in names)
    assert {"board/cycles.json", "board/outputs.npz", "board/run.json"} <= names
    # the evidence it was judged from comes home with it
    assert {"facts.json", "evidence/rtlsim_performance.json"} <= names
    assert {"manifest.build.json", "manifest.board.json"} <= names


def test_the_card_declares_what_it_measured_and_nothing_else(tmp_path):
    """One fragment per leg: the card writes its own and never edits the build's."""
    _, out = _on_the_card(tmp_path)
    card = open_archive(unpack(out, str(tmp_path / "home")))

    assert set(card.fragments["board"]) == set(OWED)
    assert not set(card.fragments["board"]) & set(card.fragments["build"])
    assert isinstance(board_of(card), Produced)
    assert expect(board_of(card)).cycles == Cycles(600, 120, 160)
    assert present(card) == set(ResultSet)


def test_the_card_measures_the_batch_the_simulation_used(tmp_path):
    """Read off ``facts.json``, not counted off a directory.

    The hypothesis holds the card's per-frame cycles to a simulation of exactly
    those frames, so the default is the one number both legs were given rather
    than one this leg reconstructs.
    """
    seen = []
    backend = SimpleNamespace(
        execute=lambda deployment, host, batch: seen.append(batch)
        or BoardResult(cycles=Cycles(1, 1, 1), outputs=_frames(count=N_INPUTS))
    )
    _on_the_card(tmp_path, backend=backend)
    assert seen == [N_INPUTS]

    seen.clear()
    _on_the_card(tmp_path / "again", backend=backend, batch_size=7)
    assert seen == [7]


def test_a_card_that_returned_nothing_says_so_by_name(tmp_path):
    """A failure on the card is a fact about the archive, not an absence.

    "Nobody owed this" and "this was owed and did not appear" must not read the
    same, so the leg declares all three of its artifacts ``Failed`` and the
    judge withdraws the board hypotheses rather than never hearing of them.
    """
    def broken(deployment, host, batch):
        raise RuntimeError("no device at e2")

    _, out = _on_the_card(tmp_path, backend=SimpleNamespace(execute=broken))
    card = open_archive(unpack(out, str(tmp_path / "home")))

    assert set(card.fragments["board"]) == set(OWED)
    withdrawn = board_of(card)
    assert isinstance(withdrawn, Failed) and "no device at e2" in withdrawn.reason
    # and the three sets the build produced are untouched by it
    assert present(card) == set(ResultSet) - {ResultSet.BOARD}


def test_an_archive_that_has_already_been_round_the_card_refuses(tmp_path):
    """Explaining itself, rather than a ``FileNotFoundError`` on a bitstream."""
    _, out = _on_the_card(tmp_path)
    with pytest.raises(ValueError) as refused:
        board_run(out, PynqHost(), backend=_card(), work=str(tmp_path / "twice"))

    assert PRUNED in str(refused.value)
    # nothing written: the measurement it already holds is not overwritten
    assert not os.path.exists(run_path(out))


def test_the_card_leaves_the_builds_own_declaration_alone(tmp_path):
    """The build fragment comes home as it went out, bar the pruning it was told."""
    package, out = _on_the_card(tmp_path)
    with zipfile.ZipFile(package) as sent, zipfile.ZipFile(out) as returned:
        before = json.loads(sent.read("manifest.build.json"))
        after = json.loads(returned.read("manifest.build.json"))

    moved = {key for key in before if before[key] != after[key]}
    assert moved and all(key.startswith("deployment") for key in moved)
    assert all(after[key] == {"failed": PRUNED} for key in moved)


@pytest.mark.parametrize(
    "tree,board",
    [
        (_deployment_tree, "V80"),
        (_vck190_deployment_tree, "VCK190"),
        (_kv260_deployment_tree, "KV260_SOM"),
        (_aup_zu3_deployment_tree, "AUP-ZU3_8GB"),
    ],
)
def test_a_deployment_is_checked_against_its_own_board(tmp_path, tree, board):
    """A backend's layout is checked against every layout that differs from it.

    The V80 and the VCK190 are the near misses worth having here: the VCK190's
    tree differs from the two Zynq boards' in the one artifact PYNQ opens, so a
    layout read off the wrong board would still find a driver, a handoff and a
    reference directory. The two Zynq boards owe the same four pieces and are
    not told apart by their trees -- which is a fact about the cards, and is
    why the comparison is against the layouts that differ rather than against
    the other boards.
    """
    tree(tmp_path)
    assert _deployment(str(tmp_path), board) == str(tmp_path / "deployment")
    for other, contents in DEPLOYMENT_CONTENTS.items():
        if contents == DEPLOYMENT_CONTENTS[board]:
            continue
        with pytest.raises(FileNotFoundError):
            _deployment(str(tmp_path), other)


def test_a_board_with_no_declared_layout_is_not_read(tmp_path):
    with pytest.raises(ValueError):
        _deployment(str(tmp_path), "Pynq-Z1")


def _spec(board: str) -> BenchmarkSpec:
    return BenchmarkSpec(
        name="model",
        onnx=lambda: None,
        config=Config(
            target_fps=100,
            device=Device(board=board, clock_period_ns=4.0),
            mlo=None,
            verification=np.zeros((N_INPUTS, 1), dtype=np.float32),
        ),
    )


# --- ingest ----------------------------------------------------------------
#
# The one boundary where a FINN path is spelled. Everything downstream resolves
# out of a manifest, so these are the tests that stand in for the build: what
# ingest declares is the whole of what the other two legs can ever see.


def _build_tree(root, board: str = "VCK190", omit: tuple[str, ...] = ()) -> str:
    """What a finished FINN build leaves behind, in miniature.

    ``omit`` drops a report by its :data:`SOURCES` path, which is how a build
    that came back short is written down -- Vivado having failed leaves the
    estimate and the simulation exactly where they were.
    """
    reports = {
        "report/estimate_network_performance.json": {
            "critical_path_cycles": 100,
            "max_cycles": 100,
        },
        "report/estimate_layer_resources.json": {
            "total": {"LUT": 1000, "BRAM_18K": 10, "URAM": 0, "DSP": 4}
        },
        "report/rtlsim_performance.json": {
            "cycles": 300,
            "latency_cycles": 100,
            "steady_state_cycles": 200,
            "steady_state_frames": 2,
        },
        "report/post_synth_resources.json": {
            "(top)": {"LUT": 9999, "BRAM_18K": 99, "URAM": 0, "DSP": 99},
            "StreamingDataflowPartition_0_MVAU_0": {
                "LUT": 1000,
                "BRAM_18K": 10,
                "URAM": 0,
                "DSP": 4,
            },
        },
        "report/ooc_synth_and_timing.json": {"fmax_mhz": 200.0, "WNS": 0.25},
        "report/" + EXTERNAL_MEMORY_REPORT: {"external": False},
    }
    (root / "report").mkdir(parents=True, exist_ok=True)
    for where, payload in reports.items():
        if where in omit:
            continue
        (root / where).write_text(json.dumps(payload))
    np.save(str(root / "expected_output.npy"), np.zeros((N_INPUTS, 4), dtype=np.int8))

    (root / "verification_output").mkdir(exist_ok=True)
    frames = _frames(count=N_INPUTS)
    for index, frame in enumerate(frames):
        np.save(
            str(root / "verification_output" / ("verify_%s_%d_SUCCESS.npy" % (CPPSIM.value, index))),
            frame[np.newaxis],
        )
    # stitched-IP rtlsim verifies the batch at once, so one file holds them all
    np.save(
        str(root / "verification_output" / ("verify_%s_0_SUCCESS.npy" % RTLSIM.value)),
        np.stack(frames),
    )

    {
        "VCK190": _vck190_deployment_tree,
        "KV260_SOM": _kv260_deployment_tree,
        "AUP-ZU3_8GB": _aup_zu3_deployment_tree,
    }.get(board, _deployment_tree)(root)
    return str(root)


def test_a_build_is_ingested_into_an_archive_that_outlives_it(tmp_path):
    """Every result set, read out of the copied evidence rather than the build.

    The build directory is scratch under ``FINN_BUILD_DIR``; the archive is
    what the card and the judge are given, so what they can resolve has to be
    everything the hypotheses read.
    """
    output_dir = _build_tree(tmp_path / "build")
    root = ingest(_spec("VCK190"), output_dir, str(tmp_path / "archives"))
    archive = open_archive(root)

    sha = _suite_commit() or "untracked"
    assert root == str(tmp_path / "archives" / "model" / sha / "model")
    assert present(archive) == {ResultSet.ANALYTIC, ResultSet.SIMULATION, ResultSet.HARDWARE}

    facts = expect(facts_of(archive))
    assert (facts.name, facts.board, facts.batch) == ("model", "VCK190", N_INPUTS)
    assert facts.external_memory is False
    assert facts.build_id == "build"

    analytic, simulation = expect(analytic_of(archive)), expect(simulation_of(archive))
    assert analytic.cycles == Cycles(100 + (N_INPUTS - 1) * 100, 100, 100)
    assert analytic.utilisation.lut == 1000 and analytic.utilisation.ff is None
    assert simulation.cycles == Cycles(300, 100, 100)
    assert expect(hardware_of(archive)).achieved_clock_mhz == 200.0
    # the accelerator, not the shell around it
    assert expect(hardware_of(archive)).utilisation.lut == 1000

    # the build directory is no longer needed to read any of it
    shutil.rmtree(output_dir)
    assert present(open_archive(root)) == present(archive)


def test_the_evidence_a_verdict_was_derived_from_travels_with_it(tmp_path):
    """Verbatim, under FINN's own names: the archive is re-readable without it."""
    root = ingest(_spec("VCK190"), _build_tree(tmp_path / "build"), str(tmp_path / "archives"))
    archive = open_archive(root)

    for artifact, source in SOURCES.items():
        where = expect(resolve(archive, artifact))
        assert os.path.basename(where) == os.path.basename(source)
    for artifact in DEPLOYMENT["VCK190"]:
        assert isinstance(resolve(archive, artifact), Produced)
    # every frame declared one by one, not only the concatenation
    for index in range(N_INPUTS):
        assert isinstance(
            resolve(archive, verification_output(CPPSIM.value, index)), Produced
        )


def test_a_build_that_came_back_short_keeps_the_sets_it_did_produce(tmp_path):
    """One unreadable report costs its own result set and no other.

    A design that would not meet timing is still worth its estimate and its
    simulation -- and the set it did cost says so by name, so nothing later
    mistakes it for a build that was never asked for one.
    """
    output_dir = _build_tree(tmp_path / "build", omit=("report/rtlsim_performance.json",))
    archive = open_archive(ingest(_spec("VCK190"), output_dir, str(tmp_path / "archives")))

    assert present(archive) == {ResultSet.ANALYTIC, ResultSet.HARDWARE}
    assert ResultSet.SIMULATION not in present(archive)
    # declared Failed, not omitted: the set was owed and did not appear
    for artifact in CONTENTS[ResultSet.SIMULATION]:
        assert isinstance(resolve(archive, artifact), Failed)
    unreadable = simulation_of(archive)
    assert isinstance(unreadable, Failed)
    assert "rtlsim_performance" in unreadable.reason


def test_an_unreadable_memory_probe_withdraws_the_claim_it_cannot_support(tmp_path):
    """``external_memory`` is True when it will not read.

    The flag takes a design out of the board throughput claim, and a build we
    cannot say rtlsim modelled is one the claim should not be made about. The
    safe default is the one that costs a verdict, not the one that invents it.
    """
    output_dir = _build_tree(tmp_path / "build", omit=("report/" + EXTERNAL_MEMORY_REPORT,))
    archive = open_archive(ingest(_spec("VCK190"), output_dir, str(tmp_path / "archives")))

    assert expect(facts_of(archive)).external_memory is True
    assert isinstance(resolve(archive, Artifact(Kind.EXTERNAL_MEMORY)), Failed)


def test_the_frames_are_declared_in_index_order(tmp_path):
    """Frame 10 is the eleventh frame; as text it sorts second.

    cppsim writes one file per frame, so the order they are read in is the
    order the two semantic hypotheses compare them in -- a sort by name would
    refute a design that was right from frame 2 onwards.
    """
    directory = tmp_path / "build" / "verification_output"
    directory.mkdir(parents=True)
    for index in (0, 2, 10):
        np.save(
            str(directory / ("verify_%s_%d_SUCCESS.npy" % (CPPSIM.value, index))),
            np.full(1, index, dtype=np.int8),
        )
    found = _verification(str(tmp_path / "build"), CPPSIM)
    assert [index for index, _ in found] == [0, 2, 10]


def test_a_frame_this_suite_cannot_number_is_named_rather_than_guessed(tmp_path):
    directory = tmp_path / "build" / "verification_output"
    directory.mkdir(parents=True)
    (directory / ("verify_%s_partial_SUCCESS.npy" % CPPSIM.value)).write_bytes(b"")
    with pytest.raises(ValueError, match="partial"):
        _verification(str(tmp_path / "build"), CPPSIM)


def test_a_board_finn_already_handles_declares_no_deployment(tmp_path):
    """Nothing to send: FINN's own shell flow is the whole story for these.

    No deployment artifacts at all, rather than artifacts declared ``Failed``:
    nobody owed them, which is not the same as a shell build leaving a piece
    out and must not be recorded as though it were.
    """
    output_dir = _build_tree(tmp_path / "build", board="V80")
    archive = open_archive(ingest(_spec("Pynq-Z1"), output_dir, str(tmp_path / "archives")))

    assert not any(
        artifact.kind.value.startswith("deployment")
        for fragment in archive.fragments.values()
        for artifact in fragment
    )
    assert present(archive) == {ResultSet.ANALYTIC, ResultSet.SIMULATION, ResultSet.HARDWARE}


def test_an_archive_is_not_ingested_over_twice_by_accident(tmp_path):
    """A second build into the same directory would merge two different builds."""
    output_dir = _build_tree(tmp_path / "build")
    ingest(_spec("VCK190"), output_dir, str(tmp_path / "archives"))
    with pytest.raises(FileExistsError):
        ingest(_spec("VCK190"), output_dir, str(tmp_path / "archives"))
    ingest(_spec("VCK190"), output_dir, str(tmp_path / "archives"), force=True)


def test_the_board_must_compute_what_rtlsim_computed(tmp_path):
    """Exactly, and the refutation names the frames it was wrong on."""
    wrong = _board_result(100, outputs=tuple(np.zeros(4, dtype=np.int8) for _ in range(2)))
    outcome = expect(
        evaluate(BoardSemanticConservation(), _archive(tmp_path, board=wrong))
    )
    assert isinstance(outcome, Refuted) and "[0, 1]" in render(outcome.evidence)


def test_the_cards_counters_read_back_as_cycles():
    """``latency + (N-1) * steady`` is how every other result reads, so it is how
    the CSRs are read too -- the hypothesis compares the steady states."""
    cycles = counted_cycles(1000, [400, 200, 200, 200])
    assert cycles.total == 1000
    assert cycles.steady_state == 200
    assert cycles.latency == 1000 - 3 * 200
    # one frame is all fill, and the interval is the only measurement there is
    assert counted_cycles(400, [400]) == Cycles(total=400, latency=400, steady_state=400)
    with pytest.raises(ValueError):
        counted_cycles(400, [])


def test_the_package_re_points_the_shells_config(tmp_path):
    """The shell names the card it was built beside, and bakes in a path."""
    source = tmp_path / "xfer_config.txt"
    source.write_text("pci_bus=e2\npci_device=00\nfunction=1\nmode=mm\nq_range=0:0\n")
    rewritten = _xfer_config(str(source), V80Host(pci_bus="21", queue_max=100))
    assert "pci_bus=21\n" in rewritten
    assert "pci_bus=e2" not in rewritten
    assert rewritten.splitlines()[1:] == source.read_text().splitlines()[1:]


# --- the judge leg: one archive, nine verdicts -----------------------------


def test_the_judge_merges_the_card_onto_the_build(tmp_path):
    """The two halves meet by name, and only the card's leg crosses.

    The run zip holds the build's evidence too -- it is the archive it was cut
    from -- but it was sent home without a deployment. Unpacking the whole of
    it over the build would replace the build's own declaration with that
    pruned copy, so only ``manifest.board.json`` and the ``board/`` it declares
    come across.
    """
    _, out = _on_the_card(tmp_path)
    merged = bench.archive_for(out, str(tmp_path / "work"))

    assert present(merged) == set(ResultSet)
    assert set(merged.fragments) == {"build", "board"}
    assert isinstance(resolve(merged, Artifact(Kind.DEPLOYMENT_BITSTREAM)), Produced)
    assert expect(board_of(merged)).cycles == Cycles(600, 120, 160)


def test_a_card_that_ran_a_different_build_is_caught_by_name(tmp_path):
    """Before a byte of anything else is trusted.

    Two archives that agree about nothing else still both hold a ``facts.json``
    and a ``board/``, so the only thing standing between a mismatched pair and
    a plausible-looking verdict is the identifier the build wrote.
    """
    _, out = _on_the_card(tmp_path)
    facts_path = tmp_path / "a" / "model" / "facts.json"
    stated = json.loads(facts_path.read_text()) | {"build_id": "0000deadbeef"}
    facts_path.write_text(json.dumps(stated))

    with pytest.raises(ValueError) as mismatched:
        bench.archive_for(out, str(tmp_path / "work"))
    assert "0000deadbeef" in str(mismatched.value)


def test_the_judge_never_runs_the_tolerances_that_travelled(tmp_path):
    """One set of tolerances decides a run, and they are this repository's.

    An archive carries a copy of ``lib`` so the card can run without one. If
    the judge imported *that* copy, a run would be decided by whatever
    tolerances were current on the day it was built -- and an archive would be
    able to decide its own verdicts.
    """
    _, out = _on_the_card(tmp_path)
    work = str(tmp_path / "work")
    before = list(sys.path)

    merged = bench.archive_for(out, work)
    judge(merged)

    assert sys.path == before
    assert not any(os.path.abspath(entry) == os.path.abspath(work) for entry in sys.path)
    assert not any(os.path.abspath(entry) == os.path.abspath(merged.root) for entry in sys.path)
    # the travelled copy is there to be shadowed by, which is what makes it a hazard
    assert os.path.isfile(os.path.join(merged.root, "lib", "report.py"))


def test_the_report_states_every_hypothesis_including_the_withdrawn(tmp_path):
    """Nine entries whatever the archive holds, and an exit status that sums them."""
    _, out = _on_the_card(tmp_path)
    code = bench.main(["judge", out, "--work", str(tmp_path / "work")])
    report = json.loads((tmp_path / "work" / "model" / "report.json").read_text())

    assert len(report["verdicts"]) == len(HYPOTHESES)
    assert sorted(report["present"]) == sorted(result.value for result in ResultSet)
    assert code == (1 if any(v["state"] == "refuted" for v in report["verdicts"]) else 0)


def test_a_build_only_archive_is_judged_and_says_what_it_has_not_got(tmp_path):
    """``report.json`` records the absence; only pytest skips it.

    The record has to state that the card has not run -- a report that listed
    only the hypotheses it could decide would be silent about the five it
    could not.
    """
    root = ingest(_spec("VCK190"), _build_tree(tmp_path / "build"), str(tmp_path / "a"))
    bench.main(["judge", root])
    report = json.loads((tmp_path / "a" / "model" / "report.json").read_text())

    assert report["present"] == ["analytic", "simulation", "hardware"]
    withdrawn = {v["hypothesis"] for v in report["verdicts"] if "board result" in v["said"]}
    assert withdrawn == {
        "fps_target",
        "analytic_predicts_throughput",
        "analytic_predicts_latency",
        "simulation_predicts_board",
        "board_semantic_conservation",
    }


# --- the hypotheses --------------------------------------------------------
#
# One hypothesis per test. pytest has no soft assertion -- the first ``assert``
# to fail ends its test -- so splitting the claims is what reports a verdict on
# every one of them, and names each in the JUnit/HTML report. The build they all
# read is far too expensive to repeat, hence the shared ``built`` fixture.


def _build(spec: BenchmarkSpec, archives: str) -> Archive:
    """Build ``spec`` into ``archives``, or skip every hypothesis about it."""
    try:
        # ModelWrapper asserts rather than raising when the path is not there
        spec.onnx()
    except (FileNotFoundError, AssertionError) as missing:
        pytest.skip("run models/download_models.sh: %s" % missing)
    return open_archive(benchmark(spec, archives, force=True))


@pytest.fixture(scope="session")
def archives(request, tmp_path_factory) -> str:
    """Where this session's archives are built.

    ``--archives`` or ``$BENCH_ARCHIVES`` when the evidence is to outlive the
    run -- which is what carrying it to a card and judging it later needs --
    and a session temporary directory when it is not, so the default costs
    nobody a stale directory they have to remember to empty.
    """
    named = request.config.getoption("--archives")
    if named is None:
        return str(tmp_path_factory.mktemp("archives"))
    os.makedirs(named, exist_ok=True)
    return os.path.abspath(named)


@pytest.fixture(scope="session")
def built(archives):
    """``built(spec)`` -> the one :class:`Archive` for that model.

    A build is hours of synthesis and every hypothesis reads the same one, so it
    happens once per session and its outcome -- archive, skip or crash -- is
    replayed to each hypothesis. Memoised by name rather than left to a
    parametrised fixture, so the number of builds cannot depend on the order
    pytest happens to run the hypotheses in.
    """
    cache: dict[str, Archive | BaseException] = {}

    def run(spec: BenchmarkSpec) -> Archive:
        if spec.name not in cache:
            try:
                cache[spec.name] = _build(spec, archives)
            except (Exception, pytest.skip.Exception) as outcome:
                cache[spec.name] = outcome
        outcome = cache[spec.name]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    return run


def hypothesis(test):
    """One hypothesis, asserted once per discovered model.

    ``xdist_group`` keeps every hypothesis about a model on the one worker that
    built it, since the suite is run with ``--dist=loadgroup``.
    """
    cases = [
        pytest.param(spec, marks=pytest.mark.xdist_group(spec.name), id=spec.name)
        for spec in discover()
    ]
    for mark in (
        pytest.mark.parametrize("spec", cases),
        pytest.mark.finn_examples,
        pytest.mark.vivado,
        pytest.mark.slow,
    ):
        test = mark(test)
    return test


@hypothesis
def test_fps_target(spec, built):
    """[FPS Target] the simulated design reaches ``target_fps``.

    No tolerance: the target is a floor a spec chose, and a design that misses
    it wants a ``target_fps`` it can meet or a ``StepInjection`` that gets it
    there -- not a budget quietly widened until it passed.
    """
    assert_decided(FpsTarget(), built(spec))


@hypothesis
def test_analytic_throughput_correspondence(spec, built):
    """[Analytical Throughput Correspondence] the estimate predicts the cycles/frame."""
    assert_decided(AnalyticPredictsThroughput(), built(spec))


@hypothesis
def test_analytic_latency_correspondence(spec, built):
    """[Analytical Latency Correspondence] the estimate predicts the fill cycles."""
    assert_decided(AnalyticPredictsLatency(), built(spec))


@pytest.mark.parametrize("resource", ESTIMATED, ids=lambda r: r.value)
@hypothesis
def test_utilisation_correspondence(spec, resource, built):
    """[LUT/RAM/DSP Correspondence] the estimate predicts the synthesised accelerator.

    One case per resource: a design can estimate its LUTs well and its memory
    badly, and both verdicts are worth having. RAM is the one exception to one
    case per column -- BRAM and URAM are two ways of spending the same KiB, so
    they are claimed together.

    The accelerator, not the whole design: the estimate covers the layers FINN
    generated, so the DMA engines and the shell around them are left out of the
    built side by :func:`lib.result._accelerator`.
    """
    assert_decided(AnalyticPredictsUtilisation(resource), built(spec))


@hypothesis
def test_semantic_conservation(spec, built):
    """[Semantic Conservation] cppsim and rtlsim agree within 10%, frame for frame."""
    assert_decided(SimulationSemanticConservation(), built(spec))


@hypothesis
def test_simulation_predicts_board(spec, built):
    """[Simulation Predicts Board] rtlsim's cycles/frame predict the card's.

    Skipped until the card has run: the archive is built here and measured a
    machine away, and the build host has nothing to say about a leg that has
    not happened. Withdrawn rather than refuted when the design reaches
    off-chip -- rtlsim drives DDR from a model of memory the card has not got.
    """
    assert_decided(SimulationPredictsBoard(), built(spec))


@hypothesis
def test_board_semantic_conservation(spec, built):
    """[Board Semantic Conservation] the card reproduces rtlsim's frames exactly.

    No tolerance: the card was given rtlsim's own inputs to reproduce, not to
    approximate, and a bit that moved between the simulation and the silicon is
    a defect in one of them.
    """
    assert_decided(BoardSemanticConservation(), built(spec))
