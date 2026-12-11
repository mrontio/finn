// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: BSD-3-Clause
//
// The module the block design instances, wrapping the core in finn_perf_csr.sv.
//
// Two files rather than one because IPI will not take a SystemVerilog file as
// the top of a module reference: create_bd_cell -type module -reference
// finn_perf_csr resolves to this, and the attributes below are what let Vivado
// infer the three interfaces boards/aup_zu3/build.py connects -- s_axi_control
// off axi_interconnect_0, and s_axis/m_axis in line with the stream feeding
// the output IODMA.
//
// The interfaces are declared rather than left to name inference. Inference
// would reach the same answer for the AXI-Stream pair, but not for
// s_axi_control: PROTOCOL AXI4LITE and ADDR_WIDTH are what assign_axi_addr_proc
// reads off CONFIG.ADDR_WIDTH to size the aperture, and a guessed full AXI4
// would be connected to the interconnect as a burst master.
//
// TDATA_BITS and OLEN are parameters and not localparams because the config
// recipe sets them per build: the stream width the stitched IP presents and
// the beats per frame on it are properties of the model, not of the counter.

`timescale 1ns / 1ps

module finn_perf_csr #(
    // Width of the monitored stream, as the stitched IP presents it (padded).
    parameter integer TDATA_BITS    = 32,
    // Beats per frame on that stream.
    parameter integer OLEN          = 1,
    // Depth of the interval FIFO: frames measurable in one run.
    parameter integer MAX_INTERVALS = 256
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi_control:s_axis:m_axis, ASSOCIATED_RESET aresetn" *)
    input  wire                  aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire                  aresetn,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control AWADDR" *)
    (* X_INTERFACE_PARAMETER = "PROTOCOL AXI4LITE, ADDR_WIDTH 12, DATA_WIDTH 32, HAS_BURST 0, HAS_CACHE 0, HAS_LOCK 0, HAS_PROT 0, HAS_QOS 0, HAS_REGION 0" *)
    input  wire [11:0]           s_axi_control_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control AWVALID" *)
    input  wire                  s_axi_control_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control AWREADY" *)
    output wire                  s_axi_control_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control WDATA" *)
    input  wire [31:0]           s_axi_control_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control WSTRB" *)
    input  wire [3:0]            s_axi_control_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control WVALID" *)
    input  wire                  s_axi_control_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control WREADY" *)
    output wire                  s_axi_control_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control BRESP" *)
    output wire [1:0]            s_axi_control_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control BVALID" *)
    output wire                  s_axi_control_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control BREADY" *)
    input  wire                  s_axi_control_bready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control ARADDR" *)
    input  wire [11:0]           s_axi_control_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control ARVALID" *)
    input  wire                  s_axi_control_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control ARREADY" *)
    output wire                  s_axi_control_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control RDATA" *)
    output wire [31:0]           s_axi_control_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control RRESP" *)
    output wire [1:0]            s_axi_control_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control RVALID" *)
    output wire                  s_axi_control_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control RREADY" *)
    input  wire                  s_axi_control_rready,

    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TDATA" *)
    input  wire [TDATA_BITS-1:0] s_axis_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TLAST" *)
    input  wire                  s_axis_tlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TVALID" *)
    input  wire                  s_axis_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TREADY" *)
    output wire                  s_axis_tready,

    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis TDATA" *)
    output wire [TDATA_BITS-1:0] m_axis_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis TLAST" *)
    output wire                  m_axis_tlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis TVALID" *)
    output wire                  m_axis_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis TREADY" *)
    input  wire                  m_axis_tready
);

finn_perf_csr_core #(
    .TDATA_BITS    (TDATA_BITS),
    .OLEN          (OLEN),
    .MAX_INTERVALS (MAX_INTERVALS)
) core (
    .aclk    (aclk),
    .aresetn (aresetn),

    .s_axi_control_awaddr  (s_axi_control_awaddr),
    .s_axi_control_awvalid (s_axi_control_awvalid),
    .s_axi_control_awready (s_axi_control_awready),
    .s_axi_control_wdata   (s_axi_control_wdata),
    .s_axi_control_wstrb   (s_axi_control_wstrb),
    .s_axi_control_wvalid  (s_axi_control_wvalid),
    .s_axi_control_wready  (s_axi_control_wready),
    .s_axi_control_bresp   (s_axi_control_bresp),
    .s_axi_control_bvalid  (s_axi_control_bvalid),
    .s_axi_control_bready  (s_axi_control_bready),
    .s_axi_control_araddr  (s_axi_control_araddr),
    .s_axi_control_arvalid (s_axi_control_arvalid),
    .s_axi_control_arready (s_axi_control_arready),
    .s_axi_control_rdata   (s_axi_control_rdata),
    .s_axi_control_rresp   (s_axi_control_rresp),
    .s_axi_control_rvalid  (s_axi_control_rvalid),
    .s_axi_control_rready  (s_axi_control_rready),

    .s_axis_tdata  (s_axis_tdata),
    .s_axis_tlast  (s_axis_tlast),
    .s_axis_tvalid (s_axis_tvalid),
    .s_axis_tready (s_axis_tready),

    .m_axis_tdata  (m_axis_tdata),
    .m_axis_tlast  (m_axis_tlast),
    .m_axis_tvalid (m_axis_tvalid),
    .m_axis_tready (m_axis_tready)
);

endmodule
