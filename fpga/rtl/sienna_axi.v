`timescale 1ns / 100ps
// The block design's module reference (build.tcl): Vivado takes only Verilog or VHDL as a module reference's top, so this Verilog-2001
// shell passes everything to sienna_axi_core.sv, where the registers, streams and sienna_top are. Vivado infers the AXI4-Lite and
// AXI4-Stream interfaces from the port names; the attributes give the clock its buses and reset, and mark the interrupt.
module sienna_axi #(
    parameter N         = 8,
    parameter TILE_SIZE = 4,
    parameter NUM_LANES = 8,
    parameter WC_TILES  = 128,
    parameter AXIS_W    = 64,  // N words of the build's format: build.tcl sets it
    parameter OUT_DEPTH = 64
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi_ctrl:s_axis_a:s_axis_w:m_axis_out, ASSOCIATED_RESET aresetn" *)
    input  wire                aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire                aresetn,

    input  wire [11:0]         s_axi_ctrl_awaddr,
    input  wire                s_axi_ctrl_awvalid,
    output wire                s_axi_ctrl_awready,
    input  wire [31:0]         s_axi_ctrl_wdata,
    input  wire [3:0]          s_axi_ctrl_wstrb,
    input  wire                s_axi_ctrl_wvalid,
    output wire                s_axi_ctrl_wready,
    output wire [1:0]          s_axi_ctrl_bresp,
    output wire                s_axi_ctrl_bvalid,
    input  wire                s_axi_ctrl_bready,
    input  wire [11:0]         s_axi_ctrl_araddr,
    input  wire                s_axi_ctrl_arvalid,
    output wire                s_axi_ctrl_arready,
    output wire [31:0]         s_axi_ctrl_rdata,
    output wire [1:0]          s_axi_ctrl_rresp,
    output wire                s_axi_ctrl_rvalid,
    input  wire                s_axi_ctrl_rready,

    input  wire [AXIS_W-1:0]   s_axis_a_tdata,
    input  wire                s_axis_a_tvalid,
    output wire                s_axis_a_tready,
    input  wire                s_axis_a_tlast,

    input  wire [AXIS_W-1:0]   s_axis_w_tdata,
    input  wire                s_axis_w_tvalid,
    output wire                s_axis_w_tready,
    input  wire                s_axis_w_tlast,

    output wire [AXIS_W-1:0]   m_axis_out_tdata,
    output wire                m_axis_out_tvalid,
    input  wire                m_axis_out_tready,
    output wire                m_axis_out_tlast,
    output wire [AXIS_W/8-1:0] m_axis_out_tkeep,

    (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq INTERRUPT" *)
    (* X_INTERFACE_PARAMETER = "SENSITIVITY LEVEL_HIGH" *)
    output wire                irq
);
  sienna_axi_core #(
      .N(N), .TILE_SIZE(TILE_SIZE), .NUM_LANES(NUM_LANES), .WC_TILES(WC_TILES), .AXIS_W(AXIS_W), .OUT_DEPTH(OUT_DEPTH), .AXIL_AW(12)
  ) core (
      .aclk(aclk), .aresetn(aresetn),
      .s_axi_ctrl_awaddr(s_axi_ctrl_awaddr), .s_axi_ctrl_awvalid(s_axi_ctrl_awvalid), .s_axi_ctrl_awready(s_axi_ctrl_awready),
      .s_axi_ctrl_wdata(s_axi_ctrl_wdata), .s_axi_ctrl_wstrb(s_axi_ctrl_wstrb), .s_axi_ctrl_wvalid(s_axi_ctrl_wvalid),
      .s_axi_ctrl_wready(s_axi_ctrl_wready), .s_axi_ctrl_bresp(s_axi_ctrl_bresp), .s_axi_ctrl_bvalid(s_axi_ctrl_bvalid),
      .s_axi_ctrl_bready(s_axi_ctrl_bready), .s_axi_ctrl_araddr(s_axi_ctrl_araddr), .s_axi_ctrl_arvalid(s_axi_ctrl_arvalid),
      .s_axi_ctrl_arready(s_axi_ctrl_arready), .s_axi_ctrl_rdata(s_axi_ctrl_rdata), .s_axi_ctrl_rresp(s_axi_ctrl_rresp),
      .s_axi_ctrl_rvalid(s_axi_ctrl_rvalid), .s_axi_ctrl_rready(s_axi_ctrl_rready),
      .s_axis_a_tdata(s_axis_a_tdata), .s_axis_a_tvalid(s_axis_a_tvalid), .s_axis_a_tready(s_axis_a_tready), .s_axis_a_tlast(s_axis_a_tlast),
      .s_axis_w_tdata(s_axis_w_tdata), .s_axis_w_tvalid(s_axis_w_tvalid), .s_axis_w_tready(s_axis_w_tready), .s_axis_w_tlast(s_axis_w_tlast),
      .m_axis_out_tdata(m_axis_out_tdata), .m_axis_out_tvalid(m_axis_out_tvalid), .m_axis_out_tready(m_axis_out_tready),
      .m_axis_out_tlast(m_axis_out_tlast), .m_axis_out_tkeep(m_axis_out_tkeep),
      .irq(irq)
  );
endmodule
