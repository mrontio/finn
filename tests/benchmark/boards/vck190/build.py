# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Build the instrumented VCK190 overlay, and stage what the card needs.

The build half of the arrow, as the V80's and the two Zynq boards' are beside
it: two steps injected after ``Phase.GENERATE_OUTPUTS``, which run on the link
graph FINN's own ``step_synthesize_bitfile`` has already built. They re-run
that assembly from a vendored copy of the shell template with a cycle counter
spliced into the stream feeding the output IODMA, and stage the PDI, the
handoff, the PYNQ driver and the reference frames into ``deployment/``.

Why a second Vivado implementation rather than an edit to FINN's: the counter
is an instrument of this benchmark and upstream stays the thing being measured,
so ``shell/scripts/shell.tcl.in`` is a copy and ``lib/result._hardware`` still
reads the resource and timing reports of FINN's own uninstrumented build. That
doubles Versal implementation time for a spec that packages -- the same cost
the V80 flow already pays, for the same reason.

This module imports FINN. It is *not* copied into the package; only
``boards/vck190/execute.py`` is, which is why ``boards/vck190`` has no
``__init__.py``.
"""

import logging
import math
import os
import shlex
import shutil
from pathlib import Path
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.util.basic import get_num_default_workers

from finn.builder.build_dataflow_config import DataflowBuildConfig, DataflowOutputType
from finn.transformation.fpgadataflow.make_pynq_proj import (
    VERSAL_SHELL_MAX_AXILITE,
    check_versal_shell_clk2x,
    collect_ip_dirs,
)
from finn.util.basic import get_pynq_golden_dir, pynq_golden_files, pynq_part_map
from finn.util.launcher import ToolFailed, run_tool

from boards.vck190.execute import COUNTER
from lib.steps import Step

logger = logging.getLogger(__name__)

#: The shell is a property of the card, not of the model, so it is found off
#: this module rather than off the spec that asked for it.
SHELL_DIR = Path(__file__).resolve().parent / "shell"

#: The module the counter is instanced from: the Verilog top in
#: ``finn_perf_csr.v``, which wraps the core in ``finn_perf_csr.sv``.
COUNTER_MODULE = "finn_perf_csr"

#: Where the instrumented overlay is built, under the build's output dir.
BUILD_SUBDIR = "vck190_build"

#: The golden reference clocks the whole overlay from here; the counter ticks
#: to the same clock, which is what makes its cycles comparable to rtlsim's.
CLK_PIN = "versal_cips_0/pl0_ref_clk"
RST_PIN = "rst_pl0/peripheral_aresetn"


# --- what the counter has to be told ---------------------------------------


def _output_partition(model: ModelWrapper):
    """The dataflow partition holding the output IODMA.

    The one node nothing consumes -- which is how ``MakePYNQProject`` decides
    to call it ``odma0``. More than one would mean more than one output stream,
    and the counter watches exactly one.
    """
    sinks = [node for node in model.graph.node if model.find_consumers(node.output[0]) == []]
    if len(sinks) != 1:
        raise RuntimeError(
            "the counter watches one output stream, the link graph has %d" % len(sinks)
        )
    return sinks[0]


def _stream_shape(partition) -> tuple[int, int]:
    """``(beats per frame, TDATA bits)`` on the stream entering ``partition``.

    Measured at the partition *input* rather than at the IODMA inside it:
    ``PYNQBuild`` runs ``InsertDWC`` and ``InsertFIFO``, so the width the
    kernel presents at ``s_axis_0`` is not the width the IODMA reads. The
    counter is spliced in on that boundary, so this is the stream it sees.

    ``get_instream_width_padded`` rather than ``get_instream_width``: the
    stitched IP rounds its AXI-Stream ports up to whole bytes.
    """
    kernel = ModelWrapper(getCustomOp(partition).get_nodeattr("model"))
    entry = getCustomOp(kernel.find_consumer(kernel.graph.input[0].name))
    folded = entry.get_folded_input_shape()
    return math.prod(folded[:-1]), entry.get_instream_width_padded()


# --- the block design ------------------------------------------------------


def _config(model: ModelWrapper) -> tuple[str, int, int]:
    """The ``@CONFIG@`` recipe, with the counter spliced into the output stream.

    A port of ``MakePYNQProject.apply``'s loop rather than a call into it:
    upstream writes its recipe straight into a template and runs Vivado on it,
    so there is no seam to hook, and copying the loop is what keeps the vendored
    shell a copy of upstream's rather than a fork of its behaviour.

    Returns the recipe and the AXI-Lite and AXI-MM port counts the template
    sizes its SmartConnects from.
    """
    sink = _output_partition(model)
    beats, tdata_bits = _stream_shape(sink)

    config = [
        "# benchmark: the cycle counter, inline on the stream into the output IODMA.",
        "create_bd_cell -type module -reference %s %s" % (COUNTER_MODULE, COUNTER),
        "set_property -dict [list CONFIG.TDATA_BITS {%d} CONFIG.OLEN {%d}] "
        "[get_bd_cells %s]" % (tdata_bits, beats, COUNTER),
    ]
    idma_idx = odma_idx = aximm_idx = axilite_idx = 0
    instance_names: dict[str, str] = {}

    for node in model.graph.node:
        if node.op_type != "StreamingDataflowPartition":
            raise RuntimeError("not a link graph: %s is a %s" % (node.name, node.op_type))
        sdp_node = getCustomOp(node)
        kernel_model = ModelWrapper(sdp_node.get_nodeattr("model"))

        ipstitch_path = kernel_model.get_metadata_prop("vivado_stitch_proj")
        if ipstitch_path is None or not os.path.isdir(ipstitch_path):
            raise RuntimeError("no stitched IPI design for %s" % node.name)
        vlnv = kernel_model.get_metadata_prop("vivado_stitch_vlnv")
        if vlnv is None:
            raise RuntimeError("no vlnv for %s" % node.name)

        ip_dirs = ["list"] + collect_ip_dirs(kernel_model, ipstitch_path)
        config.append(
            "set_property ip_repo_paths [concat [get_property ip_repo_paths "
            "[current_project]] [%s]] [current_project]" % " ".join(ip_dirs)
        )
        config.append("update_ip_catalog -rebuild -scan_changes")

        ifnames = eval(kernel_model.get_metadata_prop("vivado_stitch_ifnames"))
        producer = model.find_producer(node.input[0]) if len(node.input) else None
        consumer = model.find_consumers(node.output[0])

        if producer is None:
            instance_names[node.name] = "idma%d" % idma_idx
            idma_idx += 1
        elif consumer == []:
            instance_names[node.name] = "odma%d" % odma_idx
            odma_idx += 1
        else:
            instance_names[node.name] = node.name
        name = instance_names[node.name]
        config.append("create_bd_cell -type ip -vlnv %s %s" % (vlnv, name))

        if producer is None or consumer == []:
            config.append(
                "connect_bd_intf_net [get_bd_intf_pins %s/m_axi_gmem0] "
                "[get_bd_intf_pins smartconnect_0/S%02d_AXI]" % (name, aximm_idx)
            )
            if len(ifnames["axilite"]) != 1:
                raise RuntimeError(
                    "%s is an IODMA with %d AXI-Lite interfaces" % (name, len(ifnames["axilite"]))
                )
            aximm_idx += 1
        for axilite in ifnames["axilite"]:
            config.append(
                "connect_bd_intf_net [get_bd_intf_pins %s/%s] "
                "[get_bd_intf_pins axi_interconnect_0/M%02d_AXI]" % (name, axilite, axilite_idx)
            )
            config.append("assign_axi_addr_proc %s/%s" % (name, axilite))
            axilite_idx += 1

        config.append("connect_bd_net [get_bd_pins %s/ap_clk] [get_bd_pins %s]" % (name, CLK_PIN))
        config.append("connect_bd_net [get_bd_pins %s/ap_rst_n] [get_bd_pins %s]" % (name, RST_PIN))

        for index in range(len(node.input)):
            upstream = model.find_producer(node.input[index])
            if upstream is None:
                continue
            port = list(upstream.output).index(node.input[index])
            source = "%s/m_axis_%d" % (instance_names[upstream.name], port)
            if node is sink:
                # The one stream the counter sits on. Spliced rather than
                # tapped: a monitor on an existing net is not expressible in
                # IPI, and the counter passes tdata/tlast through untouched.
                config.append(
                    "connect_bd_intf_net [get_bd_intf_pins %s] "
                    "[get_bd_intf_pins %s/s_axis]" % (source, COUNTER)
                )
                source = "%s/m_axis" % COUNTER
            config.append(
                "connect_bd_intf_net [get_bd_intf_pins %s/s_axis_%d] "
                "[get_bd_intf_pins %s]" % (name, index, source)
            )

    config += [
        "connect_bd_net [get_bd_pins %s/aclk] [get_bd_pins %s]" % (COUNTER, CLK_PIN),
        "connect_bd_net [get_bd_pins %s/aresetn] [get_bd_pins %s]" % (COUNTER, RST_PIN),
        "connect_bd_intf_net [get_bd_intf_pins %s/s_axi_control] "
        "[get_bd_intf_pins axi_interconnect_0/M%02d_AXI]" % (COUNTER, axilite_idx),
        "assign_axi_addr_proc %s/s_axi_control" % COUNTER,
    ]
    axilite_idx += 1

    if axilite_idx > VERSAL_SHELL_MAX_AXILITE:
        raise ValueError(
            "the instrumented shell needs %d AXI-Lite interfaces (%d for the design plus "
            "one for the counter) and connects at most %d"
            % (axilite_idx, axilite_idx - 1, VERSAL_SHELL_MAX_AXILITE)
        )
    return "\n".join(config) + "\n", axilite_idx, aximm_idx


def _golden_dir(board: str) -> str:
    """The golden reference the overlay is built on, checked before Vivado runs."""
    directory = get_pynq_golden_dir(board)
    missing = [f for f in pynq_golden_files if not os.path.isfile(os.path.join(directory, f))]
    if missing:
        raise RuntimeError(
            "golden reference files missing from %s: %s" % (directory, ", ".join(missing))
        )
    return directory


def _counter_sources() -> str:
    """The counter's sources, Verilog top first.

    Two files rather than one because IPI will not take a SystemVerilog file as
    the top of a module reference, so ``finn_perf_csr.v`` wraps the core.
    """
    hdl = SHELL_DIR / "hw" / "hdl"
    sources = [hdl / ("%s.v" % COUNTER_MODULE), hdl / ("%s.sv" % COUNTER_MODULE)]
    for source in sources:
        if not source.is_file():
            raise RuntimeError("the counter is missing %s" % source)
    return " ".join(str(source) for source in sources)


def _render(cfg: DataflowBuildConfig, model: ModelWrapper, build_dir: Path) -> Path:
    """Render the vendored shell template into ``build_dir``; returns the script."""
    board = cfg.board
    config, num_axilite, num_aximm = _config(model)
    workers = get_num_default_workers() or os.cpu_count()

    variables = {
        "FREQ_MHZ": int(1 / (cfg.synth_clk_period_ns * 0.001)),
        "NUM_AXILITE": num_axilite,
        "NUM_AXIMM": num_aximm,
        "BOARD": board,
        "FPGA_PART": pynq_part_map[board],
        "GOLDEN_DIR": _golden_dir(board),
        "PERF_CSR_SRCS": _counter_sources(),
        "ENABLE_DEBUG": 0,
        "NUM_WORKERS": workers,
        # Last: it is generated text, and substituting it before the others
        # would let an @KEY@-shaped instance name inside it be rewritten.
        "CONFIG": config,
    }
    template = (SHELL_DIR / "scripts" / "shell.tcl.in").read_text()
    for key, value in variables.items():
        template = template.replace("@%s@" % key, str(value))

    script = build_dir / "shell.tcl"
    script.write_text(template)
    return script


def _run_vivado(script: Path, build_dir: Path, log_file: Path) -> None:
    """One Vivado batch run, with the transcript and a replay script beside it.

    The same ``run_tool`` the V80 steps and FINN's own Versal flow use, so a
    failure points at a transcript rather than at a swallowed return code.
    """
    command = ["vivado", "-mode", "batch", "-source", str(script)]
    logger.info("%s (cwd=%s)", shlex.join(command), build_dir)
    stem = log_file.with_suffix("")
    try:
        run_tool(command, cwd=build_dir, replay=stem.with_suffix(".sh"), transcript=stem)
    except ToolFailed as failure:
        raise RuntimeError(
            "VCK190 shell build failed (vivado). See %s" % failure.transcript
        ) from failure


# --- the steps -------------------------------------------------------------


def step_vck190_hw_build(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Rebuild the overlay with the counter in it, and stage the PDI.

    ``finn-accel.pdi`` with ``finn-accel.hwh`` beside it: PYNQ resolves the
    overlay's IP -- the counter among them -- out of the handoff of the same
    stem, which is the whole of how :mod:`boards.vck190.execute` finds it.
    """
    if DataflowOutputType.BITFILE not in cfg.generate_outputs:
        logger.warning("skipping vck190_hw_build: BITFILE not in generate_outputs")
        return model

    check_versal_shell_clk2x(model, cfg.board)

    build_dir = Path(cfg.output_dir) / BUILD_SUBDIR
    build_dir.mkdir(parents=True, exist_ok=True)
    deploy_dir = Path(cfg.output_dir) / "deployment"
    log_dir = deploy_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    overlay = build_dir / "finn_link"
    # create_project refuses to write over a project a previous attempt left
    # behind, and nothing in it survives a rebuild worth keeping.
    if overlay.exists():
        shutil.rmtree(overlay)

    logger.info("Building the instrumented VCK190 overlay...")
    _run_vivado(_render(cfg, model, build_dir), build_dir, log_dir / "vck190_shell.log")

    bitstreams = deploy_dir / "bitstreams"
    bitstreams.mkdir(parents=True, exist_ok=True)
    artifacts = [
        (
            overlay / "finn_link.runs" / "impl_1" / "finn_link_wrapper_pld.pdi",
            bitstreams / "finn-accel.pdi",
        ),
        (
            overlay
            / "finn_link.gen"
            / "sources_1"
            / "bd"
            / "finn_link"
            / "hw_handoff"
            / "finn_link.hwh",
            bitstreams / "finn-accel.hwh",
        ),
    ]
    for source, target in artifacts:
        if not source.is_file():
            raise RuntimeError("the shell build left no %s" % source)
        shutil.copy(source, target)

    reports = deploy_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    for name in ("synth_report.xml", "timing_summary_routed.rpt"):
        report = build_dir / name
        if report.is_file():
            shutil.copy(report, reports / name)

    logger.info("Instrumented overlay staged in %s", bitstreams)
    return model


def step_vck190_sw_build(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Stage what runs the overlay: FINN's PYNQ driver and the reference frames.

    No compilation, unlike the V80's: the Versal runtime is PYNQ, which is
    already on the card, and ``step_make_driver`` has written the driver this
    build needs. The step exists to put it where
    :func:`lib.result._deployment` checks and :mod:`boards.vck190.execute`
    reads.
    """
    if DataflowOutputType.PYNQ_DRIVER not in cfg.generate_outputs:
        logger.warning("skipping vck190_sw_build: PYNQ_DRIVER not in generate_outputs")
        return model

    driver_dir = Path(cfg.output_dir) / "driver"
    if not driver_dir.is_dir():
        raise RuntimeError("no PYNQ driver at %s; step_make_driver did not run" % driver_dir)

    deploy_dir = Path(cfg.output_dir) / "deployment"
    shutil.copytree(driver_dir, deploy_dir / "python", dirs_exist_ok=True)

    reference = deploy_dir / "reference"
    reference.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg.verify_input_npy, reference / "input.npy")

    logger.info("Driver and reference frames staged in %s", deploy_dir)
    return model


HW_BUILD = Step("step_vck190_hw_build", step_vck190_hw_build)
SW_BUILD = Step("step_vck190_sw_build", step_vck190_sw_build)
