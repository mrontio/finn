# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``benchmark(spec, archives) -> FilePath``: one FINN build, read into an archive.

A model directory contributes a :class:`BenchmarkSpec` and nothing else. This
module turns one into a ``DataflowBuildConfig``, runs the build, and hands the
output directory to :func:`lib.result.ingest`, which reads it into the archive
the other two legs go on to write into. For a board whose shell flow is its
own, the archive is then zipped -- as it stands, with no staging of its own --
into something the card can be handed.

The verdicts are not reached here, and neither are they returned. Every
hypothesis is a claim about an archive holding all four result sets and this
leg produces three of them, so what ``benchmark`` returns is a path and not a
record: the evidence outlives the pytest session that asked for it.

The pieces live next door: :mod:`lib.config` for what a spec may ask for,
:mod:`lib.steps` for the pipeline it may deviate from, :mod:`lib.result` for
what comes back, :mod:`lib.archive` for where it goes, :mod:`lib.judge` for
what it means.
"""

import importlib
import numpy as np
import os
from dataclasses import dataclass, field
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
from lib.board import backend_for
from lib.pack import pack, stage_harness
from lib.result import ingest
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


def discover() -> list[BenchmarkSpec]:
    """Every ``tests/benchmark/<model>/__init__.py`` that exports a spec.

    A directory holding one network exports ``SPEC``; one holding a family of
    them -- the BNN-PYNQ topologies, a model built for two boards -- exports
    ``SPECS`` instead. Both are read, so neither kind of directory has to
    pretend to be the other.

    Here rather than in the test module because ``bench.py`` builds the same
    specs from a command line: a second list of the models would be a list that
    could disagree with this one about which ones there are.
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


def benchmark(spec: BenchmarkSpec, archives: str, force: bool = False) -> str:
    """Build ``spec`` into ``<archives>/<name>/``. Returns the archive's path.

    The build itself lands in a fresh directory under ``FINN_BUILD_DIR``, whose
    path is in the log line FINN prints as it starts -- and which is scratch.
    What the hypotheses need is copied out of it by :func:`lib.result.ingest`,
    into a directory the card and the judge can be given.
    """
    output_dir = make_build_dir("benchmark_%s_" % spec.name)
    model_file = os.path.join(output_dir, "model.onnx")
    spec.onnx().save(model_file)
    verify_npy = _write_verification(spec.config.verification, output_dir)

    returncode = build.build_dataflow_cfg(model_file, _make_cfg(spec, output_dir, verify_npy))
    root = ingest(spec, output_dir, archives, returncode, force)

    if backend_for(spec.config.device.board) is not None:
        stage_harness(root, spec.config.device.board)
        pack(root, os.path.join(archives, "%s.zip" % spec.name))
    return root
