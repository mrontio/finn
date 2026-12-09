# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The build pipeline as data: its phases, its steps, and where a model deviates.

A model states its deviations as a :class:`StepInjection` and this module turns
them into the ``steps`` list and the two injection maps ``DataflowBuildConfig``
takes. The checks matter as much as the translation: FINN silently ignores an
injection keyed on a name that never runs, so anything unsound is rejected here
rather than disappearing mid-build.
"""

import json
import numpy as np
import os
from dataclasses import dataclass, field
from enum import Enum
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from typing import Any, Callable, Mapping

from finn.builder.build_dataflow_config import DataflowBuildConfig
from finn.builder.build_dataflow_phases import build_dataflow_phase_lookup
from finn.builder.build_dataflow_steps import build_dataflow_step_lookup
from finn.core.onnx_exec import execute_onnx
from finn.util.fpgadataflow import is_fpgadataflow_node

# --- the pipeline ----------------------------------------------------------

StepFn = Callable[[ModelWrapper, DataflowBuildConfig], ModelWrapper]


@dataclass(frozen=True)
class Step:
    """A build step: the name FINN logs and keys injection on, and the function."""

    name: str
    run: StepFn


class Phase(Enum):
    PREPARE_MODEL = "phase_prepare_model"
    OPTIMIZE_MODEL = "phase_optimize_model"
    CONVERT_TO_HARDWARE = "phase_convert_to_hardware"
    OPTIMIZE_HARDWARE = "phase_optimize_hardware"
    BUILD_HARDWARE = "phase_build_hardware"
    GENERATE_OUTPUTS = "phase_generate_outputs"


#: Where an injection attaches. ``Phase`` and ``Step`` are disjoint types, so the
#: union is the sum directly -- no ``AtPhase``/``AtStep`` constructors needed.
Anchor = Phase | Step


@dataclass(frozen=True)
class StepInjection:
    """Where a model deviates from the default pipeline, as data."""

    before: Mapping[Anchor, tuple[Step, ...]] = field(default_factory=dict)
    instead: Mapping[Anchor, tuple[Step, ...]] = field(default_factory=dict)
    after: Mapping[Anchor, tuple[Step, ...]] = field(default_factory=dict)


#: Every name FINN will accept as a step, a phase or an injection anchor.
ALL_STEPS = {**build_dataflow_step_lookup, **build_dataflow_phase_lookup}

#: Stock steps as anchors, so a spec names one instead of spelling it: FINN
#: silently ignores an injection keyed on a name it does not know.
STOCK = {name: Step(name, fn) for name, fn in build_dataflow_step_lookup.items()}

#: The steps each phase runs, in order.
PHASE_STEPS = {
    Phase.PREPARE_MODEL: ("step_qonnx_to_finn", "step_tidy_up"),
    Phase.OPTIMIZE_MODEL: ("step_streamline",),
    Phase.CONVERT_TO_HARDWARE: (
        "step_convert_to_hw",
        "step_create_dataflow_partition",
        "step_minimize_bit_width_datatype_only",
        "step_specialize_layers",
        "step_loop_rolling",
    ),
    Phase.OPTIMIZE_HARDWARE: (
        "step_target_fps_parallelization",
        "step_apply_folding_config",
        "step_minimize_bit_width",
        "step_transpose_decomposition",
        "step_set_fifo_depths",
        "step_generate_estimate_reports",
    ),
    Phase.BUILD_HARDWARE: (
        "step_assign_ddr_weight_offsets",
        "step_loop_body_set_fifo_depths",
        "step_hw_codegen",
        "step_loop_body_ipgen_and_stitch",
        "step_hw_ipgen",
    ),
    Phase.GENERATE_OUTPUTS: (
        "step_create_stitched_ip",
        "step_export_portable_rtl",
        "step_measure_rtlsim_performance",
        "step_synthesize_bitfile",
        "step_make_driver",
        "step_deployment_package",
    ),
}

#: Phases that run their steps unconditionally and in order, so one step can be
#: replaced by listing the others around it. The rest branch on the model (MLO,
#: requested outputs, loop bodies) and only run whole.
EXPANDABLE = (Phase.PREPARE_MODEL, Phase.OPTIMIZE_MODEL, Phase.CONVERT_TO_HARDWARE)

STEP_OWNER = {step: phase for phase, steps in PHASE_STEPS.items() for step in steps}
PHASE_BY_NAME = {phase.value: phase for phase in Phase}


# --- the harness's own step ------------------------------------------------


def _write_reference_output(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Run the graph on the verification input and keep that as the expectation.

    Injected just before the dataflow partition is cut, which is the last point
    at which the graph is still a whole network that executes in Python, and the
    first at which every step the model asked for has been applied.
    """
    frames = np.load(cfg.verify_input_npy)
    inp = model.graph.input[0].name
    out = model.graph.output[0].name
    shape = tuple(model.get_tensor_shape(inp))
    # frame by frame: an export with a fixed batch dimension cannot take all N
    expected = [execute_onnx(model, {inp: frame.reshape(shape)})[out] for frame in frames]
    np.save(cfg.verify_expected_output_npy, np.concatenate(expected, axis=0))
    return model


#: Where the reference output is taken, late enough to reflect the built graph.
REFERENCE = Step("step_reference_output", _write_reference_output)
REFERENCE_ANCHOR = Phase.CONVERT_TO_HARDWARE


#: ``mem_mode`` values that put a layer's weights outside the accelerator.
EXTERNAL_MEM_MODES = ("external", "external_mem", "dynamic")

#: ``FINNLoop.mem_type`` values that stream a loop body's weights off-chip.
EXTERNAL_MEM_TYPES = ("DDR", "HBM")

#: What :func:`_record_external_memory` writes, under the build's report dir.
EXTERNAL_MEMORY_REPORT = "external_memory.json"


def _reaches_off_chip(node) -> bool:
    """Whether this node's weights live outside the accelerator.

    Two ways to say the same thing, because MLO says it differently: a layer
    holding its own weights names a ``mem_mode``, where a ``FINNLoop`` names the
    ``mem_type`` the bodies it rolls stream from.
    """
    inst = getCustomOp(node)
    attrs = inst.get_nodeattr_types()
    if "mem_mode" in attrs and inst.get_nodeattr("mem_mode") in EXTERNAL_MEM_MODES:
        return True
    return "mem_type" in attrs and inst.get_nodeattr("mem_type") in EXTERNAL_MEM_TYPES


def _record_external_memory(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Write down whether the design reaches off-chip, and which layers do.

    Read off the graph rather than declared in the spec: whether weights end up
    in DDR is something the build decides -- ``step_assign_ddr_weight_offsets``
    resolves an unset ``mem_type`` from the board -- and a `Config` field saying
    otherwise would be a knob that could disagree with what was built.

    Recorded here rather than compared here: the claim it bears on is
    :class:`~lib.report.SimulationPredictsBoard`, which is decided on the card
    out of :func:`lib.report.load_results`, hours and one machine away.
    """
    external = [
        node.name
        for node in model.graph.node
        if is_fpgadataflow_node(node) and _reaches_off_chip(node)
    ]
    report = os.path.join(cfg.output_dir, "report")
    os.makedirs(report, exist_ok=True)
    with open(os.path.join(report, EXTERNAL_MEMORY_REPORT), "w") as out:
        json.dump({"external": bool(external), "nodes": external}, out, indent=2)
    return model


#: Where the memory probe runs: the first point at which both facts are settled
#: -- ``step_specialize_layers`` has chosen each layer's ``mem_mode`` and
#: ``step_assign_ddr_weight_offsets`` has resolved every ``FINNLoop``'s
#: ``mem_type`` -- and still before codegen bakes either into RTL.
MEMORY_PROBE = Step("step_record_external_memory", _record_external_memory)
MEMORY_ANCHOR = STOCK["step_assign_ddr_weight_offsets"]


# --- resolving the step injection ------------------------------------------


def _callable(step: Step) -> StepFn:
    """FINN keys injection and checkpoints on ``__name__``, so give it ours."""

    def run(model, cfg):
        return step.run(model, cfg)

    run.__name__ = step.name
    return run


def _anchor_name(anchor: Anchor) -> str:
    """The name FINN keys on. ``Phase`` is an ``Enum``, whose ``.name`` is the
    member rather than the step name, so the two cases do not collapse."""
    return anchor.value if isinstance(anchor, Phase) else anchor.name


def _check_anchors(injection: StepInjection) -> None:
    """Reject what FINN would accept and then silently ignore."""
    for anchors in (injection.before, injection.instead, injection.after):
        for anchor in anchors:
            name = _anchor_name(anchor)
            if name not in ALL_STEPS:
                raise ValueError(f"{name} is not a FINN step or phase")

    for anchor in injection.instead:
        if isinstance(anchor, Phase):
            continue
        owner = STEP_OWNER.get(anchor.name)
        if owner is None:
            raise ValueError(f"{anchor.name} is in no phase, so nothing can replace it")
        if owner not in EXPANDABLE:
            raise ValueError(
                f"{anchor.name} cannot be replaced: {owner.value} branches on the model, "
                "replace the whole phase instead"
            )


def _resolve_phase(phase: Phase, instead: dict[Anchor, tuple[Step, ...]]) -> list[Any]:
    replacement = instead.pop(phase, None)
    if replacement is not None:
        return [_callable(step) for step in replacement]

    inner = {
        anchor.name: instead.pop(anchor)
        for anchor in list(instead)
        if isinstance(anchor, Step) and STEP_OWNER[anchor.name] is phase
    }
    if not inner:
        return [phase.value]

    resolved: list[Any] = []
    for name in PHASE_STEPS[phase]:
        resolved.extend([_callable(step) for step in inner[name]] if name in inner else [name])
    return resolved


def _fires(name: str, steps: list[Any]) -> bool:
    """Whether an injection keyed on ``name`` has anything left to attach to."""
    for step in steps:
        if not isinstance(step, str):
            continue
        if step == name or name in PHASE_STEPS.get(PHASE_BY_NAME.get(step), ()):
            return True
    return False


def _resolve_steps(injection: StepInjection) -> list[Any]:
    """The ``steps`` list: the six phases in order, with ``instead`` applied.

    A phase whose steps are untouched stays a phase name; one with a step
    replaced is expanded into its step names, since FINN accepts both.
    """
    _check_anchors(injection)
    instead = dict(injection.instead)
    steps: list[Any] = []
    for phase in Phase:
        steps.extend(_resolve_phase(phase, instead))
    assert not instead, "unconsumed instead anchors: %s" % sorted(map(_anchor_name, instead))

    for anchors in (injection.before, injection.after):
        for anchor in anchors:
            name = _anchor_name(anchor)
            if not _fires(name, steps):
                raise ValueError(
                    f"{name} no longer runs, so the steps injected around it "
                    "would be dropped silently"
                )
    return steps


def _injected(anchors: Mapping[Anchor, tuple[Step, ...]]) -> dict[str, list[StepFn]]:
    return {
        _anchor_name(anchor): [_callable(step) for step in steps]
        for anchor, steps in anchors.items()
    }


def _with_harness(
    anchors: Mapping[Anchor, tuple[Step, ...]],
    steps: list[Any],
    anchor: Anchor,
    harness: Step,
    purpose: str,
) -> dict[str, list[StepFn]]:
    """A spec's injection map with one of the harness's own steps appended.

    Appended rather than prepended: the spec's deviations are what the harness
    is there to observe, so it looks at the graph they left behind.
    """
    name = _anchor_name(anchor)
    if not _fires(name, steps):
        raise ValueError(f"{name} does not run, so there is nowhere to {purpose}")
    injected = _injected(anchors)
    injected.setdefault(name, []).append(_callable(harness))
    return injected


def _before_with_reference(injection: StepInjection, steps: list[Any]) -> dict[str, list[StepFn]]:
    """The spec's ``before`` map, with the harness's reference step appended."""
    return _with_harness(
        injection.before, steps, REFERENCE_ANCHOR, REFERENCE, "take the reference output"
    )


def _after_with_memory(injection: StepInjection, steps: list[Any]) -> dict[str, list[StepFn]]:
    """The spec's ``after`` map, with the harness's memory probe appended."""
    return _with_harness(
        injection.after, steps, MEMORY_ANCHOR, MEMORY_PROBE, "record the memory the design reaches"
    )
