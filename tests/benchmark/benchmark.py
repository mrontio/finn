# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``benchmark(spec) -> BenchmarkResult``: one FINN build, three sets of numbers.

A model directory contributes a :class:`BenchmarkSpec` and nothing else. This
module turns one into a ``DataflowBuildConfig``, runs the build and hands the
output directory to :mod:`lib.result` to be read back.

The pieces live next door: :mod:`lib.config` for what a spec may ask for,
:mod:`lib.steps` for the pipeline it may deviate from, :mod:`lib.result` for
what comes back, :mod:`lib.util` for the helpers a model directory uses.
"""

import numpy as np
import os
from dataclasses import dataclass, field
from lib.config import (
    CPPSIM,
    GENERATE_OUTPUTS,
    N_INPUTS,
    RTLSIM,
    Config,
    NodeRef,
    VerificationInput,
)
from lib.result import (
    AnalyticResult,
    HardwareResult,
    SimulationResult,
    Stage,
    _analytic,
    _hardware,
    _simulation,
    _stage,
)
from lib.steps import StepInjection, _before_with_reference, _injected, _resolve_steps
from qonnx.core.modelwrapper import ModelWrapper
from typing import Callable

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
    "Analytic, simulation and hardware outputs. The benchmark's output."
    analytic: Stage[AnalyticResult]
    simulation: Stage[SimulationResult]
    hardware: Stage[HardwareResult]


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
        inject_steps_after=_injected(spec.injection.after),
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

    return BenchmarkResult(
        analytic=_stage(lambda: _analytic(output_dir), returncode),
        simulation=_stage(lambda: _simulation(output_dir), returncode),
        hardware=_stage(lambda: _hardware(output_dir), returncode),
    )
