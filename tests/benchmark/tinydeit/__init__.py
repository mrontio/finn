# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""TinyDeiT, 3-bit weights and activations, on a VCK190.

Unlike every other model here, the export is already a FINN hardware graph: its
nineteen top-level nodes are all ``fpgadataflow`` layers, and the encoder is
already a ``FINNLoop`` over fifty more. Nothing is left for the first three
phases to do, so this spec is
mostly a statement of where the model *enters* the pipeline -- at
``phase_convert_to_hardware``, with the two phases before it emptied -- and of
the two things the harness assumes about a model that an already-converted one
breaks. :func:`_already_rolled` and :func:`_executable_in_python` are those two.

The ONNX model is **not** committed. Copy a prepared TinyDeiT export to
:data:`MODEL`; until then every hypothesis about this model skips.
"""

from boards.shell import shell_steps
from lib.config import MLO, Config, Device
from lib.steps import Phase, Step, StepInjection
from lib.util import suite_dir, uniform_frames
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper

from finn.transformation.fpgadataflow.compile_cppsim import CompileCppSim
from finn.transformation.fpgadataflow.prepare_cppsim import PrepareCppSim
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode

from benchmark import BenchmarkSpec

#: The user-supplied prepared TinyDeiT export. Not in the repo.
MODEL = ("tinydeit", "tinydeit_w3a3_prepared.onnx")


def _already_rolled(model, cfg):
    """Tell ``step_loop_rolling`` there is nothing to roll.

    The export arrives with its encoder already in a ``FINNLoop``, and
    ``step_loop_rolling`` does not check: it branches on ``cfg.mlo`` alone and
    would run ``SetLoopBoundary`` and ``LoopExtraction`` over a graph that has
    already been through both. With neither the hierarchy nor the range set it
    logs and returns the model untouched, which is the whole of what this model
    wants from that step.

    ``cfg.mlo`` itself has to stay true -- see :data:`ROLLED` -- so the knobs are
    cleared rather than the flag. A per-model requirement stated in the model
    directory instead of widened into :class:`~lib.config.Config`, the same way
    ``bert`` states ``preserve_thresh_shape``.
    """
    cfg.loop_body_hierarchy = None
    cfg.loop_body_range = None
    return model


def _executable_in_python(model, cfg):
    """Make the graph something ``execute_onnx`` will run.

    The harness takes the expected output by executing the model in Python just
    before the dataflow partition is cut. Every RTL layer defaults to an empty
    ``exec_mode`` and refuses: ``MVAU_rtl``, ``Thresholding_rtl`` and
    ``SelectToken_rtl`` raise, ``LayerNorm_rtl`` and the elementwise ops write no
    output at all. In ``cppsim`` each falls back to the Python model of its
    hardware parent. Twelve encoder iterations of NumPy come to about ten
    seconds a frame, so the reference step costs half a minute.

    The three ``DuplicateStreams_hls`` are the exception, and the reason for the
    other two transformations. An HLS layer has no Python model to fall back to:
    ``cppsim`` means its generated C++, compiled and run, and without it
    ``HLSBackend.execute_node`` looks for an input ``.npy`` under an unset
    ``code_gen_dir_cppsim``. They are the only HLS layers in the model, they
    only copy their input to each output, and generating and compiling three of
    those costs seconds.

    ``apply_to_subgraphs``: ``FINNLoop`` runs its body through ``execute_onnx``
    in turn, so the layers inside the loop need all three as much as the ones
    around it -- and the three ``DuplicateStreams_hls`` are all inside it. This
    is what the cppsim verification step does for itself before it runs, so
    leaving the attribute, the code and the executable behind costs nothing.
    """
    model = model.transform(SetExecMode("cppsim"), apply_to_subgraphs=True)
    model = model.transform(PrepareCppSim(), apply_to_subgraphs=True)
    return model.transform(CompileCppSim(), apply_to_subgraphs=True)


#: Both run before ``phase_convert_to_hardware``, and so before the harness's own
#: reference step, which is appended after whatever a spec injects there.
ALREADY_ROLLED = Step("step_already_rolled", _already_rolled)
EXECUTABLE = Step("step_executable_in_python", _executable_in_python)

#: The card this is built for. Named here because the shell build is read off
#: it: which steps wrap FINN's stitched IP into a deployment belongs to the
#: board rather than to TinyDeiT, and any spec naming a VCK190 gets the same.
BOARD = Device(board="VCK190", clock_period_ns=5.0)

#: MLO, stated for a model that is already rolled: the values are never read.
#:
#: ``cfg.mlo`` has to be true. It is what ``step_loop_body_set_fifo_depths`` and
#: ``step_assign_ddr_weight_offsets`` branch on, and without it the loop body
#: gets neither FIFO depths nor DDR weight offsets. Everything else asks the
#: graph (``is_mlo``), which this one answers for itself. ``Config`` is closed,
#: so the only way to set the flag is to pass an :class:`~lib.config.MLO`, and
#: FINN's config checks then insist both fields be present. They are checked
#: before the first step runs and read only by ``step_loop_rolling``, which
#: :func:`_already_rolled` has cleared them for by the time it looks.
ROLLED = MLO(hierarchy=(), node_range=("", ""))

#: Normalised images: the graph opens with a Shuffle into NHWC and a
#: Thresholding, so it takes the float frames an unquantized input would.
VERIFICATION = uniform_frames((3, 224, 224), DataType["FLOAT32"], seed=0)


SPEC = BenchmarkSpec(
    name="tinydeit_w3a3",
    onnx=lambda: ModelWrapper(suite_dir(*MODEL)),
    config=Config(
        target_fps=10,
        # VCK190 is DDR-only, so the FINNLoop's mem_type resolves to "DDR"; the
        # Versal flow reads its golden reference shell from deps/pynq_golden,
        # which the container entrypoint builds when FINN_VCK190_GOLDEN=1.
        device=BOARD,
        mlo=ROLLED,
        verification=VERIFICATION,
    ),
    # The phases are emptied whole rather than step by step: expanding a phase
    # into its step names is what lets one step be replaced, and expanding
    # CONVERT_TO_HARDWARE would leave the harness's reference step -- anchored on
    # the phase -- with nothing to attach to.
    injection=StepInjection(
        instead={Phase.PREPARE_MODEL: (), Phase.OPTIMIZE_MODEL: ()},
        before={Phase.CONVERT_TO_HARDWARE: (ALREADY_ROLLED, EXECUTABLE)},
        after={Phase.GENERATE_OUTPUTS: shell_steps(BOARD.board)},
    ),
)
