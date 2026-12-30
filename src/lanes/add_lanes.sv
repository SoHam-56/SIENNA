`timescale 1ns / 100ps

// The residual ADD (fmt_pkg::HAS_RESIDUAL_ADD): one int8QuantizedAdder per lane on an add set's requantized beat and its hold_mem beat; the tag rides beside it for QUANT_ADD_LATENCY cycles; busy_o while a beat is inside.
module add_lanes #(
    parameter int NUM_LANES = 32,
    parameter int TAG_W     = 1,  // the beat's destination as sienna_top packs it: {bypass, bank, packed, element index}
    parameter int ZP_LANES  = 8  // lanes that share one copy of the input zero points
) (
    input  logic                       clk_i,
    input  logic                       rstn_i,
    input  logic                       valid_i,
    input  logic [NUM_LANES-1:0][fmt_pkg::DATA_WIDTH-1:0] q1_i,  // hold_mem's beat: the conv's requantized codes
    input  logic [NUM_LANES-1:0][fmt_pkg::DATA_WIDTH-1:0] q2_i,  // the add set's beat: the residual's codes through the identity requantize
    input  logic [TAG_W-1:0]           tag_i,
    input  fmt_pkg::add_params_t words_i,  // the set's ADD words, every lane (the input zero points come as copies)
    input  logic [(NUM_LANES+ZP_LANES-1)/ZP_LANES-1:0][7:0] zp1_i,  // the inputs' zero points: a copy per ZP_LANES lanes
    input  logic [(NUM_LANES+ZP_LANES-1)/ZP_LANES-1:0][7:0] zp2_i,
    output logic                       valid_o,
    output logic [NUM_LANES-1:0][fmt_pkg::DATA_WIDTH-1:0] result_o,
    output logic [TAG_W-1:0]           tag_o,
    output logic                       busy_o    // a beat entered in one of the last QUANT_ADD_LATENCY cycles
);
  localparam int QAL = fmt_pkg::QUANT_ADD_LATENCY;
  logic [NUM_LANES-1:0] done;
  logic [TAG_W-1:0] tag_q[QAL];
  logic [QAL-1:0] vq;  // valid_i delayed 1..QAL cycles, beside the tag line

  if (!fmt_pkg::HAS_RESIDUAL_ADD) begin : G_NO_ADD  // only a build with the residual ADD elaborates the adders
    $fatal(1, "add_lanes: the %s build has no residual ADD (HAS_RESIDUAL_ADD = 0)", fmt_pkg::FORMAT_NAME);
  end else if (QAL < 1) begin : G_BAD_LAT
    $fatal(1, "add_lanes: QUANT_ADD_LATENCY is %0d; the tag line needs at least one stage", QAL);
  end

  for (genvar k = 0; k < NUM_LANES; k++) begin : LANE
    int8QuantizedAdder u (
        .clk_i(clk_i), .rstn_i(rstn_i), .valid_i(valid_i), .q1_i(q1_i[k]), .q2_i(q2_i[k]), .zp1_i(zp1_i[k/ZP_LANES]),
        .zp2_i(zp2_i[k/ZP_LANES]), .m1_i(fmt_pkg::ap_in1_mantissa(words_i)), .m2_i(fmt_pkg::ap_in2_mantissa(words_i)), .shift_i(fmt_pkg::ap_shift(words_i)),
        .zpo_i(fmt_pkg::ap_out_zero_point(words_i)), .act_min_i(fmt_pkg::ap_act_min(words_i)), .act_max_i(fmt_pkg::ap_act_max(words_i)), .result_o(result_o[k]), .done_o(done[k]));
  end

  always_ff @(posedge clk_i) begin  // no reset: read only beside valid_o (D-8)
    tag_q[0] <= tag_i;
    for (int i = 1; i < QAL; i++) tag_q[i] <= tag_q[i-1];
  end
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) vq <= '0;
    else vq <= QAL'({vq, valid_i});  // elaborates at any QUANT_ADD_LATENCY >= 1
  assign tag_o   = tag_q[QAL-1];
  assign valid_o = done[0];  // every lane takes the same beats
  assign busy_o  = |vq;

`ifndef SYNTHESIS
  a_lanes_in_step: assert property (@(posedge clk_i) disable iff (!rstn_i) done == {NUM_LANES{done[0]}})
    else $error("add_lanes: the lanes' int8QuantizedAdder units are out of step");
  a_tag_lat: assert property (@(posedge clk_i) disable iff (!rstn_i) done[0] == vq[QAL-1])
    else $error("add_lanes: int8QuantizedAdder's latency is not QUANT_ADD_LATENCY = %0d, so tag_o is off its beat", QAL);
`endif

endmodule
