# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Build the instrumented AUP-ZU3 overlay, and stage what the card needs.

The build half of the arrow, as :mod:`boards.kv260.build` is for the KV260:
two steps injected after ``Phase.GENERATE_OUTPUTS``, which run on the link
graph FINN's own ``step_synthesize_bitfile`` has already built. They re-run
that assembly from a vendored copy of the Zynq shell template with a cycle
counter spliced into the stream feeding the output IODMA, and stage the
bitstream, the handoff, the PYNQ driver and the reference frames into
``deployment/``.

The board this serves is the ``xczu3eg-sfvc784-2-e`` AUP-ZU3 with 8GB of DDR
(``finn.util.basic.pynq_part_map["AUP-ZU3_8GB"]``), which is a smaller part
than the KV260's ``xck26`` on an otherwise identically shaped shell: one
``zynq_ultra_ps_e``, one HP slave port for the IODMAs and one HPM master for
the AXI-Lite. The part is read off ``cfg.board`` rather than written down here,
so the two statements of it cannot disagree; what *is* written down, in
``shell/scripts/shell.tcl.in``, is the board part and the two PS master-port
settings its preset gets wrong, both of which are properties of this board and
of nothing else.

Why a second Vivado implementation rather than an edit to FINN's: the counter
is an instrument of this benchmark and upstream stays the thing being measured,
so ``shell/scripts/shell.tcl.in`` is a copy and ``lib/result._hardware`` still
reads the resource and timing reports of FINN's own uninstrumented build. That
doubles implementation time for a spec that packages -- the same cost the V80,
VCK190 and KV260 flows already pay, for the same reason.

This module imports FINN. It is *not* copied into the package; only
``boards/aup_zu3/execute.py`` is, which is why ``boards/aup_zu3`` has no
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
    ZYNQ_SHELL_MAX_AXILITE,
    collect_ip_dirs,
)
from finn.util.basic import pynq_part_map
from finn.util.launcher import ToolFailed, run_tool

from boards.aup_zu3.execute import COUNTER
from lib.steps import Step

logger = logging.getLogger(__name__)

#: The shell is a property of the card, not of the model, so it is found off
#: this module rather than off the spec that asked for it.
SHELL_DIR = Path(__file__).resolve().parent / "shell"

#: The module the counter is instanced from: the Verilog top in
#: ``finn_perf_csr.v``, which wraps the core in ``finn_perf_csr.sv``.
COUNTER_MODULE = "finn_perf_csr"

#: Where the instrumented overlay is built, under the build's output dir.
BUILD_SUBDIR = "aup_zu3_build"

#: Everything in the overlay runs on the PS's ``pl_clk0``, which these two are
#: driven from; the counter ticks to the same clock, which is what makes its
#: cycles comparable to rtlsim's. Named off the SmartConnect rather than off
#: the PS, as upstream's Zynq branch does: the clock and reset reach the
#: kernels through it, and the reset only exists once the block automation has
#: built the reset controller.
CLK_PIN = "smartconnect_0/aclk"
RST_PIN = "smartconnect_0/aresetn"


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
    sizes its interconnect and SmartConnect from.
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
        if ifnames.get("clk2x"):
            # The shell drives one clock. A double-pumped kernel has to derive
            # its ap_clk2x internally (CreateStitchedIP clk2x_gen), as it does
            # under upstream's own Zynq flow.
            raise RuntimeError(
                "%s has an ap_clk2x input, which the shell cannot drive: "
                "stitch it with the internal clock generator" % node.name
            )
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

    if axilite_idx > ZYNQ_SHELL_MAX_AXILITE:
        raise ValueError(
            "the instrumented shell needs %d AXI-Lite interfaces (%d for the design plus "
            "one for the counter) and connects at most %d"
            % (axilite_idx, axilite_idx - 1, ZYNQ_SHELL_MAX_AXILITE)
        )
    return "\n".join(config) + "\n", axilite_idx, aximm_idx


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
    config, num_axilite, num_aximm = _config(model)
    workers = get_num_default_workers() or os.cpu_count()

    variables = {
        "FREQ_MHZ": int(1 / (cfg.synth_clk_period_ns * 0.001)),
        "NUM_AXILITE": num_axilite,
        "NUM_AXIMM": num_aximm,
        "FPGA_PART": pynq_part_map[cfg.board],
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

    The same ``run_tool`` the other boards' steps and FINN's own Zynq flow use,
    so a failure points at a transcript rather than at a swallowed return code.
    """
    command = ["vivado", "-mode", "batch", "-source", str(script)]
    logger.info("%s (cwd=%s)", shlex.join(command), build_dir)
    stem = log_file.with_suffix("")
    try:
        run_tool(command, cwd=build_dir, replay=stem.with_suffix(".sh"), transcript=stem)
    except ToolFailed as failure:
        raise RuntimeError(
            "AUP-ZU3 shell build failed (vivado). See %s" % failure.transcript
        ) from failure


def _handoff(overlay: Path) -> Path:
    """The block design's handoff, wherever this Vivado version wrote it.

    ``.gen`` or ``.srcs``: the generated-sources directory was renamed between
    versions and upstream looks in both, so a build on an older Vivado does not
    fail at the staging rather than at the synthesis.
    """
    candidates = [
        overlay / parent / "sources_1" / "bd" / "finn_link" / "hw_handoff" / "finn_link.hwh"
        for parent in ("finn_link.gen", "finn_link.srcs")
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError(
        "the shell build left no handoff: looked in %s"
        % ", ".join(str(candidate) for candidate in candidates)
    )


# --- the steps -------------------------------------------------------------


def step_aup_zu3_hw_build(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Rebuild the overlay with the counter in it, and stage the bitstream.

    ``finn-accel.bit`` with ``finn-accel.hwh`` beside it: PYNQ resolves the
    overlay's IP -- the counter among them -- out of the handoff of the same
    stem, which is the whole of how :mod:`boards.aup_zu3.execute` finds it.
    """
    if DataflowOutputType.BITFILE not in cfg.generate_outputs:
        logger.warning("skipping aup_zu3_hw_build: BITFILE not in generate_outputs")
        return model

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

    logger.info("Building the instrumented AUP-ZU3 overlay...")
    _run_vivado(_render(cfg, model, build_dir), build_dir, log_dir / "aup_zu3_shell.log")

    bitstreams = deploy_dir / "bitstreams"
    bitstreams.mkdir(parents=True, exist_ok=True)
    bitfile = overlay / "finn_link.runs" / "impl_1" / "finn_link_wrapper.bit"
    if not bitfile.is_file():
        raise RuntimeError("the shell build left no %s" % bitfile)
    shutil.copy(bitfile, bitstreams / "finn-accel.bit")
    shutil.copy(_handoff(overlay), bitstreams / "finn-accel.hwh")

    reports = deploy_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    for name in ("synth_report.xml", "timing_summary_routed.rpt"):
        report = build_dir / name
        if report.is_file():
            shutil.copy(report, reports / name)

    logger.info("Instrumented overlay staged in %s", bitstreams)
    return model


def step_aup_zu3_sw_build(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Stage what runs the overlay: FINN's PYNQ driver and the reference frames.

    No compilation, unlike the V80's: the AUP-ZU3 runtime is PYNQ, which is
    already on the card, and ``step_make_driver`` has written the driver this
    build needs. The step exists to put it where :func:`lib.result._deployment`
    checks and :mod:`boards.aup_zu3.execute` reads.
    """
    if DataflowOutputType.PYNQ_DRIVER not in cfg.generate_outputs:
        logger.warning("skipping aup_zu3_sw_build: PYNQ_DRIVER not in generate_outputs")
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


HW_BUILD = Step("step_aup_zu3_hw_build", step_aup_zu3_hw_build)
SW_BUILD = Step("step_aup_zu3_sw_build", step_aup_zu3_sw_build)
