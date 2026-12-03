# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The benchmark hypotheses, asserted against one build per model.

Every model directory exporting a ``SPEC`` is collected automatically. The fast
tests at the top check the harness itself and need no toolchain.

Each hypothesis is its own test over a shared build, so a model that misses one
still reports a verdict on all the others.
"""

import pytest

import importlib
import numpy as np
import os
from lib.config import N_INPUTS
from lib.result import Failed, Produced, Stage, _accelerator
from lib.steps import (
    REFERENCE_ANCHOR,
    STEP_OWNER,
    STOCK,
    Phase,
    Step,
    StepInjection,
    _anchor_name,
    _before_with_reference,
    _fires,
    _resolve_steps,
)
from lib.util import target_cycles, uniform_frames
from qonnx.core.datatype import DataType
from typing import Any, TypeVar, assert_never

from benchmark import BenchmarkResult, BenchmarkSpec, benchmark

T = TypeVar("T")

#: How far each hypothesis allows the two sides to drift.
FPS_TARGET_TOL = 0.05
ANALYTIC_TOL = 0.10
UTILISATION_TOL = 0.10
HARDWARE_TOL = 0.05

#: The resources FINN estimates; there is no analytic FF model.
ESTIMATED_RESOURCES = ("lut", "bram", "uram", "dsp")


def discover() -> list[BenchmarkSpec]:
    """Every ``tests/benchmark/<model>/__init__.py`` that exports a spec.

    A directory holding one network exports ``SPEC``; one holding a family of
    them -- the BNN-PYNQ topologies, a model built for two boards -- exports
    ``SPECS`` instead. Both are read, so neither kind of directory has to
    pretend to be the other.
    """
    root = os.path.dirname(os.path.abspath(__file__))
    specs = []
    for entry in sorted(os.listdir(root)):
        if not os.path.isfile(os.path.join(root, entry, "__init__.py")):
            continue
        module = importlib.import_module(entry)
        declared = getattr(module, "SPECS", None) or [getattr(module, "SPEC", None)]
        specs.extend(spec for spec in declared if isinstance(spec, BenchmarkSpec))
    return specs


def expect(stage: Stage[T]) -> T:
    match stage:
        case Produced(value):
            return value
        case Failed(reason):
            pytest.fail(reason)
        case _:
            assert_never(stage)


def within(measured: float, reference: float, tolerance: float) -> bool:
    return abs(measured - reference) <= tolerance * abs(reference)


# --- the harness itself ----------------------------------------------------

_CUSTOM = Step("step_custom", lambda model, cfg: model)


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


# --- the hypotheses --------------------------------------------------------
#
# One hypothesis per test. pytest has no soft assertion -- the first ``assert``
# to fail ends its test -- so splitting the claims is what reports a verdict on
# every one of them, and names each in the JUnit/HTML report. The build they all
# read is far too expensive to repeat, hence the shared ``built`` fixture.


def _build(spec: BenchmarkSpec) -> BenchmarkResult:
    """Build ``spec``, or skip every hypothesis about it."""
    try:
        # ModelWrapper asserts rather than raising when the path is not there
        spec.onnx()
    except (FileNotFoundError, AssertionError) as missing:
        pytest.skip("run models/download_models.sh: %s" % missing)
    return benchmark(spec)


@pytest.fixture(scope="session")
def built():
    """``built(spec)`` -> the one :class:`BenchmarkResult` for that model.

    A build is hours of synthesis and every hypothesis reads the same one, so it
    happens once per session and its outcome -- result, skip or crash -- is
    replayed to each hypothesis. Memoised by name rather than left to a
    parametrised fixture, so the number of builds cannot depend on the order
    pytest happens to run the hypotheses in.
    """
    cache: dict[str, BenchmarkResult | BaseException] = {}

    def run(spec: BenchmarkSpec) -> BenchmarkResult:
        if spec.name not in cache:
            try:
                cache[spec.name] = _build(spec)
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
    """[FPS Target] the simulated design reaches ``target_fps``, less 5%."""
    simulation = expect(built(spec).simulation)
    budget = target_cycles(spec.config) / (1 - FPS_TARGET_TOL)
    assert simulation.cycles.steady_state <= budget, "%d cycles/frame simulated, %.0f allowed" % (
        simulation.cycles.steady_state,
        budget,
    )


@hypothesis
def test_analytic_throughput_correspondence(spec, built):
    """[Analytical Throughput Correspondence] the estimate predicts the simulation."""
    output = built(spec)
    analytic = expect(output.analytic)
    simulation = expect(output.simulation)
    assert within(
        analytic.cycles.steady_state, simulation.cycles.steady_state, ANALYTIC_TOL
    ), "estimated %d cycles/frame, simulated %d" % (
        analytic.cycles.steady_state,
        simulation.cycles.steady_state,
    )


@pytest.mark.parametrize("resource", ESTIMATED_RESOURCES)
@hypothesis
def test_utilisation_correspondence(spec, resource, built):
    """[Utilisation Correspondence] the estimate predicts the synthesised accelerator.

    One case per resource: a design can estimate its LUTs well and its BRAMs
    badly, and both verdicts are worth having.

    The accelerator, not the whole design: the estimate covers the layers FINN
    generated, so the DMA engines and the shell around them are left out of the
    built side by :func:`lib.result._accelerator`.
    """
    output = built(spec)
    estimated = getattr(expect(output.analytic).utilisation, resource)
    actual = getattr(expect(output.hardware).utilisation, resource)
    assert within(estimated, actual, UTILISATION_TOL), "%s: estimated %s, built %s" % (
        resource,
        estimated,
        actual,
    )


@hypothesis
def test_semantic_conservation(spec, built):
    """[Semantic Conservation] cppsim and rtlsim agree exactly, frame for frame."""
    output = built(spec)
    analytic = expect(output.analytic)
    simulation = expect(output.simulation)
    # the count first: zip would otherwise hide a short side
    assert len(analytic.outputs) == len(simulation.outputs), "%d cppsim frames, %d rtlsim" % (
        len(analytic.outputs),
        len(simulation.outputs),
    )
    differ = [
        frame
        for frame, (cppsim, rtlsim) in enumerate(zip(analytic.outputs, simulation.outputs))
        if not np.array_equal(cppsim, rtlsim)
    ]
    assert not differ, "cppsim and rtlsim differ on frames %s" % differ


@hypothesis
def test_simulation_hardware_correspondence(spec, built):
    """[Simulation:Hardware Correspondence] the simulation predicts the board."""
    output = built(spec)
    hardware = expect(output.hardware)
    # absent is not the same as failed: nothing runs the deployment package yet
    if hardware.board is None:
        pytest.skip("no board run: nothing executes the deployment package yet")
    simulation = expect(output.simulation)
    assert within(
        simulation.cycles.steady_state, hardware.board.cycles.steady_state, HARDWARE_TOL
    ), "simulated %d cycles/frame, measured %d" % (
        simulation.cycles.steady_state,
        hardware.board.cycles.steady_state,
    )
