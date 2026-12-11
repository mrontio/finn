// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: BSD-3-Clause
//
// Cycle counters for the Zynq UltraScale+ overlay, in the shape the V80 role
// already has them: PERF_LAT counts the whole run and PERF_INT is a FIFO of
// per-frame intervals, so boards/aup_zu3/execute.py reads the same two numbers
// boards/v80/execute.py does and lib.report.counted_cycles turns either into a
// Cycles. A copy of the KV260's, verbatim but for this header: nothing below
// is specific to either board.
//
// FINN's own Zynq shell has no counter of any kind and its driver times the
// run with time.time(), which measures the host, the DDR and the DMA launch as
// much as the accelerator. The hypothesis SimulationPredictsBoard compares
// cycles per frame against rtlsim within 5 %, and a wall clock cannot be held
// to that. This module is instead clocked by the overlay's own pl_clk0,
// started by a host write to CTRL, and advanced by frame completions in the PL.
//
// It sits inline on the stream feeding the output IODMA and counts beats: a
// frame is complete every OLEN accepted beats. Beats rather than TLAST for the
// reason the V80 shell is handed CH_CNFG_WR_LEN -- FINN's internal streams do
// not all carry TLAST, but the transfer length per frame is known at build
// time, and boards/aup_zu3/build.py renders it in.
//
// The core, not the module the block design instances: IPI will not take a
// SystemVerilog file as the top of a module reference, so finn_perf_csr.v is
// the top and carries the interface attributes, and this is what it wraps.

module finn_perf_csr_core #(
    // Width of the monitored stream, as the stitched IP presents it (padded).
    parameter int unsigned TDATA_BITS    = 32,
    // Beats per frame on that stream.
    parameter int unsigned OLEN          = 1,
    // Depth of the interval FIFO: frames measurable in one run.
    parameter int unsigned MAX_INTERVALS = 256
) (
    input  logic                  aclk,
    input  logic                  aresetn,

    input  logic [11:0]           s_axi_control_awaddr,
    input  logic                  s_axi_control_awvalid,
    output logic                  s_axi_control_awready,
    input  logic [31:0]           s_axi_control_wdata,
    input  logic [3:0]            s_axi_control_wstrb,
    input  logic                  s_axi_control_wvalid,
    output logic                  s_axi_control_wready,
    output logic [1:0]            s_axi_control_bresp,
    output logic                  s_axi_control_bvalid,
    input  logic                  s_axi_control_bready,
    input  logic [11:0]           s_axi_control_araddr,
    input  logic                  s_axi_control_arvalid,
    output logic                  s_axi_control_arready,
    output logic [31:0]           s_axi_control_rdata,
    output logic [1:0]            s_axi_control_rresp,
    output logic                  s_axi_control_rvalid,
    input  logic                  s_axi_control_rready,

    input  logic [TDATA_BITS-1:0] s_axis_tdata,
    input  logic                  s_axis_tlast,
    input  logic                  s_axis_tvalid,
    output logic                  s_axis_tready,

    output logic [TDATA_BITS-1:0] m_axis_tdata,
    output logic                  m_axis_tlast,
    output logic                  m_axis_tvalid,
    input  logic                  m_axis_tready
);

// The V80 register map, in 32-bit words rather than 64: CTRL arms the run and
// reads back done, N_RUNS is the frames to measure, PERF_LAT is the whole run
// and PERF_INT is the head of the interval FIFO, popped by writing 1 to it.
localparam int unsigned CTRL_REG     = 0;
localparam int unsigned N_RUNS_REG   = 1;
localparam int unsigned PERF_LAT_REG = 2;
localparam int unsigned PERF_INT_REG = 3;

localparam int unsigned PTR_BITS = (MAX_INTERVALS > 1) ? $clog2(MAX_INTERVALS) : 1;

// --- the stream passes through untouched -----------------------------------

assign m_axis_tdata  = s_axis_tdata;
assign m_axis_tlast  = s_axis_tlast;
assign m_axis_tvalid = s_axis_tvalid;
assign s_axis_tready = m_axis_tready;

// --- AXI4-Lite ------------------------------------------------------------

logic        aw_held, w_held;
logic [11:0] awaddr_held;
logic [31:0] wdata_held;
logic [3:0]  wstrb_held;

assign s_axi_control_bresp  = 2'b00;
assign s_axi_control_rresp  = 2'b00;
assign s_axi_control_awready = ~aw_held & ~s_axi_control_bvalid;
assign s_axi_control_wready  = ~w_held  & ~s_axi_control_bvalid;

wire aw_seen = aw_held | (s_axi_control_awvalid & s_axi_control_awready);
wire w_seen  = w_held  | (s_axi_control_wvalid  & s_axi_control_wready);
wire write   = aw_seen & w_seen & ~s_axi_control_bvalid;

wire [11:0] write_addr = aw_held ? awaddr_held : s_axi_control_awaddr;
wire [31:0] write_data = w_held  ? wdata_held  : s_axi_control_wdata;
wire [3:0]  write_strb = w_held  ? wstrb_held  : s_axi_control_wstrb;
wire [1:0]  write_reg  = write_addr[3:2];

wire arm      = write & write_strb[0] & (write_reg == CTRL_REG)     & write_data[0];
wire pop      = write & write_strb[0] & (write_reg == PERF_INT_REG) & write_data[0];
wire set_runs = write & write_strb[0] & (write_reg == N_RUNS_REG);

always_ff @(posedge aclk) begin
    if (!aresetn) begin
        aw_held <= 1'b0;
        w_held  <= 1'b0;
        s_axi_control_bvalid <= 1'b0;
    end else begin
        if (s_axi_control_awvalid & s_axi_control_awready) begin
            aw_held     <= 1'b1;
            awaddr_held <= s_axi_control_awaddr;
        end
        if (s_axi_control_wvalid & s_axi_control_wready) begin
            w_held     <= 1'b1;
            wdata_held <= s_axi_control_wdata;
            wstrb_held <= s_axi_control_wstrb;
        end
        if (s_axi_control_bvalid & s_axi_control_bready) begin
            s_axi_control_bvalid <= 1'b0;
        end
        if (write) begin
            aw_held <= 1'b0;
            w_held  <= 1'b0;
            s_axi_control_bvalid <= 1'b1;
        end
    end
end

// --- the counters ---------------------------------------------------------

logic        running;
logic [31:0] perf_lat;
logic [31:0] interval;
logic [31:0] beats;
logic [31:0] frames;
logic [31:0] n_runs;

wire beat       = running & s_axis_tvalid & m_axis_tready;
wire frame_done = beat & (beats == OLEN - 1);
wire last_frame = (frames == n_runs - 1);

logic [31:0] fifo [MAX_INTERVALS];
logic [PTR_BITS-1:0] fifo_rd, fifo_wr;
logic [PTR_BITS:0]   fifo_count;

wire push   = frame_done & (fifo_count != MAX_INTERVALS);
wire popped = pop & (fifo_count != 0);

always_ff @(posedge aclk) begin
    if (!aresetn) begin
        running  <= 1'b0;
        perf_lat <= '0;
        interval <= '0;
        beats    <= '0;
        frames   <= '0;
        n_runs   <= '0;
        fifo_rd  <= '0;
        fifo_wr  <= '0;
        fifo_count <= '0;
    end else begin
        if (set_runs) begin
            n_runs <= write_data;
        end

        if (arm) begin
            // A run starts where the previous one left off in nothing: the
            // host has written N_RUNS, the DMAs have not been launched yet,
            // and every count below is the measurement of this run alone.
            running  <= 1'b1;
            perf_lat <= '0;
            interval <= '0;
            beats    <= '0;
            frames   <= '0;
            fifo_rd  <= '0;
            fifo_wr  <= '0;
            fifo_count <= '0;
        end else begin
            if (running) begin
                perf_lat <= perf_lat + 1;
                interval <= frame_done ? '0 : interval + 1;
            end
            if (beat) begin
                beats <= frame_done ? '0 : beats + 1;
            end
            if (frame_done) begin
                frames <= frames + 1;
                if (last_frame) begin
                    running <= 1'b0;
                end
            end
            if (push) begin
                // interval + 1 counts the beat that completed the frame, which
                // the running cycle above has not reached yet.
                fifo[fifo_wr] <= interval + 1;
                fifo_wr <= fifo_wr + 1;
            end
            if (popped) begin
                fifo_rd <= fifo_rd + 1;
            end
            fifo_count <= fifo_count + {{PTR_BITS{1'b0}}, push} - {{PTR_BITS{1'b0}}, popped};
        end
    end
end

wire [31:0] head = (fifo_count != 0) ? fifo[fifo_rd] : 32'd0;
wire        done = (n_runs != 0) & ~running & (frames == n_runs);

// --- AXI4-Lite reads ------------------------------------------------------

assign s_axi_control_arready = ~s_axi_control_rvalid;

always_ff @(posedge aclk) begin
    if (!aresetn) begin
        s_axi_control_rvalid <= 1'b0;
        s_axi_control_rdata  <= '0;
    end else begin
        if (s_axi_control_arvalid & s_axi_control_arready) begin
            s_axi_control_rvalid <= 1'b1;
            case (s_axi_control_araddr[3:2])
                CTRL_REG:     s_axi_control_rdata <= {31'd0, done};
                N_RUNS_REG:   s_axi_control_rdata <= n_runs;
                PERF_LAT_REG: s_axi_control_rdata <= perf_lat;
                PERF_INT_REG: s_axi_control_rdata <= head;
                default:      s_axi_control_rdata <= '0;
            endcase
        end else if (s_axi_control_rvalid & s_axi_control_rready) begin
            s_axi_control_rvalid <= 1'b0;
        end
    end
end

endmodule
