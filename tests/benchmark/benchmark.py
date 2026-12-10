# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``benchmark(spec) -> BenchmarkResult``: one FINN build, four things to judge.

A model directory contributes a :class:`BenchmarkSpec` and nothing else. This
module turns one into a ``DataflowBuildConfig``, runs the build, hands the
output directory to :mod:`lib.result` to be read back, and -- for a board whose
shell flow is its own -- zips the lot into something the card can run.

:func:`evaluate` is the other half: a verdict on one build hypothesis, from that
same result. The two board hypotheses are not reachable from here; they are
asserted on the machine holding the card, by the package.

The pieces live next door: :mod:`lib.config` for what a spec may ask for,
:mod:`lib.steps` for the pipeline it may deviate from, :mod:`lib.result` for
what comes back, :mod:`lib.board` for the zip, :mod:`lib.report` for what a
number means, :mod:`lib.util` for the helpers a model directory uses.
"""

import numpy as np
import os
from dataclasses import dataclass, field
from lib.board import BoardPackage, Deployment, backend_for, package_board
from lib.config import (
    CPPSIM,
    GENERATE_OUTPUTS,
    MLO_FIFO_STRATEGY,
    N_INPUTS,
    RTLSIM,
    Config,
    NodeRef,
    VerificationInput,
)
from lib.report import (
    ANALYTIC_CYCLES,
    ANALYTIC_TOL,
    FPS_TARGET,
    FRAME_DRIFT,
    SEMANTIC_TOL,
    UTILISATION,
    UTILISATION_TOL,
    Agreed,
    AnalyticPredictsLatency,
    AnalyticPredictsThroughput,
    AnalyticPredictsUtilisation,
    BuildHypothesis,
    Evidence,
    Failed,
    FpsTarget,
    Outcome,
    Produced,
    Refuted,
    SimulationSemanticConservation,
    StageFailed,
    differing_frames,
    max_relative_drift,
    require,
    used,
    within,
)
from lib.result import (
    AnalyticResult,
    HardwareResult,
    SimulationResult,
    Stage,
    _analytic,
    _deployment,
    _hardware,
    _simulation,
    _stage,
)
from lib.steps import (
    StepInjection,
    _after_with_memory,
    _before_with_reference,
    _resolve_steps,
)
from qonnx.core.modelwrapper import ModelWrapper
from typing import Callable, assert_never

import finn.builder.build_dataflow as build
from finn.builder.build_dataflow_config import DataflowBuildConfig
from finn.util.basic import make_build_dir


@dataclass(frozen=True)
class BenchmarkSpec:
    "One model's complete benchmark description. The benchmark's input."

    name: str
    onnx: Callable[[], ModelWrapper]
    config: Config
    injection: StepInjection = field(default_factory=StepInjection)


@dataclass(frozen=True)
class BenchmarkResult:
    """What the build claimed, simulated, synthesised and shipped.

    The fourth is not a fourth set of numbers: the board's numbers do not exist
    yet and will never come back here. It is the zip that lets the card produce
    them, and ``Failed`` on it means the package could not be built -- a board
    with no backend, or a shell build that left a piece out.
    """

    analytic: Stage[AnalyticResult]
    simulation: Stage[SimulationResult]
    hardware: Stage[HardwareResult]
    package: Stage[BoardPackage]


def _make_cfg(
    spec: BenchmarkSpec, output_dir: str, verify_npy: tuple[str, str]
) -> DataflowBuildConfig:
    "Minimal DataflowBuildConfig constructor"
    config = spec.config
    steps = _resolve_steps(spec.injection)
    kwargs = dict(
        output_dir=output_dir,
        board=config.device.board,
        synth_clk_period_ns=config.device.clock_period_ns,
        target_fps=config.target_fps,
        generate_outputs=list(GENERATE_OUTPUTS),
        steps=steps,
        inject_steps_before=_before_with_reference(spec.injection, steps),
        inject_steps_after=_after_with_memory(spec.injection, steps),
        verify_steps=[CPPSIM, RTLSIM],
        verify_input_npy=verify_npy[0],
        verify_expected_output_npy=verify_npy[1],
        verify_batch_size=N_INPUTS,
        rtlsim_batch_size=N_INPUTS,
        enable_build_pdb_debug=False,
        save_intermediate_models=True,
    )
    if config.mlo is not None:
        start, end = config.mlo.node_range
        kwargs |= dict(
            mlo=True,
            auto_fifo_strategy=MLO_FIFO_STRATEGY,
            loop_body_hierarchy=[list(level) for level in config.mlo.hierarchy],
            loop_body_range=[NodeRef(start), NodeRef(end)],
        )
    # fpga_part, vitis_platform and shell_flow_type are left for FINN to resolve
    # from the board.
    return DataflowBuildConfig(**kwargs)


def _write_verification(verification: VerificationInput, output_dir: str) -> tuple[str, str]:
    """Put the input where the verify steps look, and name the expectation.

    cppsim verifies frame by frame and rtlsim verifies the batch at once, so only
    exactly ``N_INPUTS`` frames leave the two sides comparable. The expectation
    itself is written mid-build by :data:`lib.steps.REFERENCE`.
    """
    if len(verification) != N_INPUTS:
        raise ValueError(
            "verification input holds %d frames, the hypotheses need %d"
            % (len(verification), N_INPUTS)
        )
    paths = (
        os.path.join(output_dir, "input.npy"),
        os.path.join(output_dir, "expected_output.npy"),
    )
    np.save(paths[0], verification)
    # FINN's config check wants both files before the first step runs, so stand
    # the expectation up as something REFERENCE will overwrite and that nothing
    # could quietly verify against.
    np.save(paths[1], np.zeros((N_INPUTS, 0), dtype=np.float32))
    return paths


def _package(
    spec: BenchmarkSpec,
    output_dir: str,
    analytic: Stage[AnalyticResult],
    simulation: Stage[SimulationResult],
    hardware: Stage[HardwareResult],
) -> BoardPackage:
    """Zip the deployment together with the three results it is judged against.

    All three are required: the package exists to let the card compare itself
    against them, and one that travels without them can only report what it
    measured. :func:`lib.report.require` turns a missing one into the
    ``Failed`` :func:`lib.result._stage` reports.
    """
    device = spec.config.device
    if backend_for(device.board) is None:
        raise ValueError("%s has no board backend: nothing to package" % device.board)
    deployment = Deployment(
        name=spec.name,
        board=device.board,
        directory=_deployment(output_dir, device.board),
        clock_period_ns=device.clock_period_ns,
    )
    return package_board(
        deployment, require(analytic), require(simulation), require(hardware)
    )


def benchmark(spec: BenchmarkSpec) -> BenchmarkResult:
    """Build ``spec`` and read back what FINN claimed, simulated and synthesised.

    The build lands in a fresh directory under ``FINN_BUILD_DIR``; its path is in
    the log line FINN prints as it starts.
    """
    output_dir = make_build_dir("benchmark_%s_" % spec.name)
    model_file = os.path.join(output_dir, "model.onnx")
    spec.onnx().save(model_file)
    verify_npy = _write_verification(spec.config.verification, output_dir)

    returncode = build.build_dataflow_cfg(model_file, _make_cfg(spec, output_dir, verify_npy))

    analytic = _stage(lambda: _analytic(output_dir), returncode)
    simulation = _stage(lambda: _simulation(output_dir), returncode)
    hardware = _stage(lambda: _hardware(output_dir), returncode)
    return BenchmarkResult(
        analytic=analytic,
        simulation=simulation,
        hardware=hardware,
        package=_stage(
            lambda: _package(spec, output_dir, analytic, simulation, hardware), returncode
        ),
    )


def evaluate(hypothesis: BuildHypothesis, result: BenchmarkResult) -> Stage[Outcome]:
    """What ``result`` says about one hypothesis, and the numbers that said it.

    ``Stage``, not a bare ``Outcome``: "the estimate would not read" is not a
    refutation of what the estimate predicts, and the two must not report the
    same way. Every path through here states the comparison in the evidence,
    agreed or not -- a verdict nobody can check the arithmetic of is not worth
    carrying into the report.
    """

    def cycle_claim(field: str, unit: str) -> Stage[Outcome]:
        """The estimate against the simulation on one of the three cycle counts."""
        estimated = getattr(require(result.analytic).cycles, field)
        simulated = getattr(require(result.simulation).cycles, field)
        evidence = Evidence(
            ANALYTIC_CYCLES,
            measured=estimated,
            reference=simulated,
            unit=unit,
            tolerance=ANALYTIC_TOL,
        )
        return Produced(
            Agreed(evidence) if within(estimated, simulated, ANALYTIC_TOL) else Refuted(evidence)
        )

    try:
        match hypothesis:
            case FpsTarget(budget):
                reached = require(result.simulation).cycles.steady_state
                evidence = Evidence(
                    FPS_TARGET, measured=reached, reference=budget, unit="cycles/frame"
                )
                return Produced(Agreed(evidence) if reached <= budget else Refuted(evidence))

            case AnalyticPredictsThroughput():
                return cycle_claim("steady_state", "cycles/frame")

            case AnalyticPredictsLatency():
                return cycle_claim("latency", "cycles of latency")

            case AnalyticPredictsUtilisation(resource):
                estimated = used(require(result.analytic).utilisation, resource)
                built = used(require(result.hardware).utilisation, resource)
                if estimated is None or built is None:
                    raise StageFailed(
                        "%s: estimated %s, built %s" % (resource.value, estimated, built)
                    )
                hardware = require(result.hardware)
                evidence = Evidence(
                    UTILISATION,
                    measured=estimated,
                    reference=built,
                    unit=resource.value,
                    tolerance=UTILISATION_TOL,
                    note="fmax %.1f MHz (WNS %.3f ns)"
                    % (hardware.achieved_clock_mhz, hardware.wns_ns),
                )
                return Produced(
                    Agreed(evidence)
                    if within(estimated, built, UTILISATION_TOL)
                    else Refuted(evidence)
                )

            case SimulationSemanticConservation():
                cppsim = require(result.analytic).outputs
                rtlsim = require(result.simulation).outputs
                differ = differing_frames(cppsim, rtlsim, SEMANTIC_TOL)
                if differ is None:
                    note = "%d cppsim frames, %d rtlsim" % (len(cppsim), len(rtlsim))
                elif differ:
                    note = "cppsim and rtlsim differ on frames %s" % differ
                else:
                    note = "%d frames, cppsim against rtlsim" % len(rtlsim)
                evidence = Evidence(
                    FRAME_DRIFT,
                    measured=max_relative_drift(cppsim, rtlsim),
                    unit="relative drift",
                    tolerance=SEMANTIC_TOL,
                    note=note,
                )
                return Produced(Agreed(evidence) if differ == [] else Refuted(evidence))

            case _:
                assert_never(hypothesis)
    except StageFailed as missing:
        return Failed(str(missing))
