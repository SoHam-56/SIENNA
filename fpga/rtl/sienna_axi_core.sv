`timescale 1ns / 100ps
// sienna_top's layer contract (SET_PORT = 0) behind AXI: AXI-Lite registers, two AXI4-Stream row inputs and one result stream, for
// the PS's DMAs (build.tcl's block design). sienna_axi.v is the Verilog-2001 top the block design references; this is its body.
//
// Streams (AXIS_W = N words of the build's format, one matrix row per beat):
//   s_axis_a    the activation rows, in sienna_sched's order (sienna_sched.sv's header), raw, one row per beat.
//   s_axis_w    the weight stream as commands, each followed by its beats; the command is one beat whose bits [31:0] are
//                 [31:30] 0 ROWS:  [29:0] rows follow, each put on w_rows as it is
//                 [31:30] 1 BIAS:  BIAS_BEATS beats follow, the int8 bias record: bits [N*32-1:0] the int32 bias of each channel
//                                  (channel c at [c*32 +: 32]), then N requantize scales of SCALE_W bits (channel c at
//                                  [N*32 + c*SCALE_W +: SCALE_W], mantissa above shift); put as one bias row with w_bias_i and
//                                  w_req_scale_i (int8 builds only; a float bias is an ordinary row, sent with ROWS)
//                 [31:30] 2, 3:  refused, the beat is dropped and STATUS.w_cmd_bad set
//               Every row and bias beat is put only against a w_rows credit, so the DMA streams ahead only as far as SIENNA allows.
//   m_axis_out  the results, NUM_LANES lane links merged: a beat is AXIS_W / DW consecutive lanes' next words, so a set's stream position
//               s = j*NUM_LANES + L holds lane L's j-th word. VERSION 0x53490001 (round-robin RTL): that is window s. VERSION 0x53490002
//               (SIENNA_LANE_BLOCKS: each pooling lane puts out its own GPNAE lane's block, the identity pool's per-lane banks): window
//               L*(N*N/NUM_LANES) + j, so the driver transposes each set's N*N words (lanes x words). tlast on beat
//               OUT_BEATS of the layer (OUT_BEATS = 0: never), for the S2MM transfer's end.
//
// Registers (byte offsets; 32 bits):
//   0x00 CTRL       W   bit 0 start the layer from CFG (refused while busy: STATUS.start_refused), bit 1 clear the sticky STATUS bits,
//                       bit 2 the interrupt enable (read back)
//   0x04 STATUS     R   0 busy, 1 done (sticky), 2 coef_ready, 3 coef_refused (sticky), 4 start_refused (sticky), 5 w_cmd_bad (sticky),
//                       6 a row credit held, 7 a w row credit held, 8 a result beat waiting on tready
//   0x08 CYCLES     R   clock cycles from the start to done_o (counting while busy): the hardware time of the layer
//   0x0C OUT_BEATS  RW  result beats of the layer, for tlast
//   0x10 OUT_SENT   R   result beats sent since the start
//   0x14 COEF_ADDR  RW  the next coefficient write's address; advances by one after each COEF_DATA write
//   0x18 COEF_DATA  W   a coefficient memory write (taken only while coef_ready, else STATUS.coef_refused)
//   0x1C SETS       R   sets finished since the start (set_done_o)
//   0x20 INFO0      R   {format (0 fp32, 1 bf16, 2 int8), N, NUM_LANES, TILE_SIZE}, a byte each from the top
//   0x24 INFO1      R   {AXIS_W, CFG_WORDS}, 16 bits each
//   0x28 INFO2      R   {BIAS_BEATS, WC_TILES}, 16 bits each
//   0x2C VERSION    R   0x53490001 (results in window order) or 0x53490002 (each lane's block in turn: see m_axis_out)
//   0x100 + 4i CFG  RW  the layer configuration, CFG_BITS packed from bit 0 of word 0 in this order (LSB first):
//                       cfg_m, cfg_kb, cfg_n (DIM_W each), cfg_residual, cfg_bias, cfg_act (3), cfg_tier (2), cfg_train, cfg_seed (32),
//                       cfg_lane (lane_entry_t), cfg_add (add_params_t), cfg_pack_shift (3), cfg_pack_map (N/2 entries of
//                       log2(PACK_ENTRIES)), cfg_pack_act (entries 1.. of 3), cfg_pack_lane (entries 1.. of lane_entry_t)
//
// The lane FIFOs are OUT_DEPTH deep (sienna_top's OUT_MAX at most) and their slots go back as credits one per cycle, as tb_l9_sink does.
// A beat waits for all of its lanes, so lanes may run apart by up to OUT_DEPTH words before the furthest one waits.
module sienna_axi_core #(
    parameter int N          = 8,
    parameter int TILE_SIZE  = 4,
    parameter int NUM_LANES  = 8,
    parameter int WC_TILES   = 128,
    parameter int AXIS_W     = N * sienna_fmt_pkg::DATA_WIDTH,
    parameter int OUT_DEPTH  = 64,
    parameter int AXIL_AW    = 12
) (
    input  logic                aclk,
    input  logic                aresetn,
    // AXI4-Lite slave
    input  logic [AXIL_AW-1:0]  s_axi_ctrl_awaddr,
    input  logic                s_axi_ctrl_awvalid,
    output logic                s_axi_ctrl_awready,
    input  logic [31:0]         s_axi_ctrl_wdata,
    input  logic [3:0]          s_axi_ctrl_wstrb,
    input  logic                s_axi_ctrl_wvalid,
    output logic                s_axi_ctrl_wready,
    output logic [1:0]          s_axi_ctrl_bresp,
    output logic                s_axi_ctrl_bvalid,
    input  logic                s_axi_ctrl_bready,
    input  logic [AXIL_AW-1:0]  s_axi_ctrl_araddr,
    input  logic                s_axi_ctrl_arvalid,
    output logic                s_axi_ctrl_arready,
    output logic [31:0]         s_axi_ctrl_rdata,
    output logic [1:0]          s_axi_ctrl_rresp,
    output logic                s_axi_ctrl_rvalid,
    input  logic                s_axi_ctrl_rready,
    // activation rows
    input  logic [AXIS_W-1:0]   s_axis_a_tdata,
    input  logic                s_axis_a_tvalid,
    output logic                s_axis_a_tready,
    input  logic                s_axis_a_tlast,
    // weight stream (commands and rows)
    input  logic [AXIS_W-1:0]   s_axis_w_tdata,
    input  logic                s_axis_w_tvalid,
    output logic                s_axis_w_tready,
    input  logic                s_axis_w_tlast,
    // results
    output logic [AXIS_W-1:0]   m_axis_out_tdata,
    output logic                m_axis_out_tvalid,
    input  logic                m_axis_out_tready,
    output logic                m_axis_out_tlast,
    output logic [AXIS_W/8-1:0] m_axis_out_tkeep,
    output logic                irq
);
  import sienna_fmt_pkg::*;
  localparam int DW            = DATA_WIDTH;
  localparam int CONTROL_WIDTH = 3;
  localparam int LFSR_WIDTH    = 32;
  localparam int PACK_ENTRIES  = 8;
  localparam int DIM_W         = 16;
  localparam int OUT_MAX       = 64;
  `include "sienna_set_side.svh"
  localparam int SIDE_W     = $bits(set_side_t);
  localparam int ENTRY_BITS = $bits(lane_entry_t);
  localparam int ADD_BITS   = $bits(add_params_t);
  localparam int SCALE_W    = $bits(requant_scale_t);
  localparam int PMW        = $clog2(PACK_ENTRIES);
  localparam int CFG_BITS   = 3 * DIM_W + 1 + 1 + CONTROL_WIDTH + 2 + 1 + LFSR_WIDTH + ENTRY_BITS + ADD_BITS + 3 + (N / 2) * PMW
                              + (PACK_ENTRIES - 1) * CONTROL_WIDTH + (PACK_ENTRIES - 1) * ENTRY_BITS;
  localparam int CFG_WORDS  = (CFG_BITS + 31) / 32;
  localparam int BIAS_BITS  = N * ACC_DATA_WIDTH + N * SCALE_W;
  localparam int BIAS_BEATS = (BIAS_BITS + AXIS_W - 1) / AXIS_W;
  localparam int RCW        = $clog2(N + 1);  // row credits: a set's N in one cycle
  localparam int WPB        = AXIS_W / DW;    // result words per beat
  localparam int LPB        = (NUM_LANES < WPB) ? NUM_LANES : WPB;  // lanes in a beat
  localparam int RPB        = WPB / LPB;      // words per lane in a beat: R consecutive words of every lane when there are fewer lanes than words
  localparam int GROUPS     = NUM_LANES / LPB;
  localparam int OAW        = $clog2(OUT_DEPTH);
`ifdef FMT_INT8
  localparam logic [7:0] FMT_CODE = 8'd2;
`elsif FMT_BF16
  localparam logic [7:0] FMT_CODE = 8'd1;
`else
  localparam logic [7:0] FMT_CODE = 8'd0;
`endif

  if (AXIS_W != N * DW) begin : G_BAD_AXIS_W
    $fatal(1, "sienna_axi_core: AXIS_W %0d must be one row, N * DATA_WIDTH = %0d", AXIS_W, N * DW);
  end else if (NUM_LANES % WPB != 0 && WPB % NUM_LANES != 0) begin : G_BAD_LANES
    $fatal(1, "sienna_axi_core: NUM_LANES %0d must be a multiple or a divisor of the %0d words in a result beat", NUM_LANES, WPB);
  end else if (OUT_DEPTH > OUT_MAX || (1 << OAW) != OUT_DEPTH) begin : G_BAD_DEPTH
    $fatal(1, "sienna_axi_core: OUT_DEPTH %0d must be a power of two, at most OUT_MAX %0d", OUT_DEPTH, OUT_MAX);
  end else if (CFG_WORDS > 64) begin : G_BAD_CFG
    $fatal(1, "sienna_axi_core: %0d configuration words do not fit 0x100..0x1FC", CFG_WORDS);
  end

  wire rstn = aresetn;

  // ---------------------------------------------------------------------------------------------------------------------------------
  // SIENNA
  logic                cfg_load, busy, done, set_done, coef_wr, coef_ready;
  logic [8:0]          coef_addr;
  logic [31:0]         coef_data;
  logic [CFG_WORDS*32-1:0] cfg_vec;
  logic [DIM_W-1:0]    cfg_m, cfg_kb, cfg_n;
  logic                cfg_residual, cfg_bias, cfg_train;
  logic [CONTROL_WIDTH-1:0] cfg_act;
  logic [1:0]          cfg_tier;
  logic [LFSR_WIDTH-1:0] cfg_seed;
  lane_entry_t         cfg_lane;
  add_params_t         cfg_add;
  logic [2:0]          cfg_pack_shift;
  logic [N/2-1:0][PMW-1:0] cfg_pack_map;
  logic [PACK_ENTRIES-1:1][CONTROL_WIDTH-1:0] cfg_pack_act;
  lane_entry_t [PACK_ENTRIES-1:1] cfg_pack_lane;
  assign {cfg_pack_lane, cfg_pack_act, cfg_pack_map, cfg_pack_shift, cfg_add, cfg_lane, cfg_seed, cfg_train, cfg_tier, cfg_act, cfg_bias,
          cfg_residual, cfg_n, cfg_kb, cfg_m} = cfg_vec[CFG_BITS-1:0];

  logic [N-1:0][ACC_DATA_WIDTH-1:0] w_bias;
  requant_scale_t [N-1:0] w_req_scale;

  credit_link_if #(.DATA_W(N * DW), .CRW(RCW)) a_lnk ();
  credit_link_if #(.DATA_W(N * DW), .CRW(RCW)) w_lnk ();
  credit_link_if #(.DATA_W(SIDE_W), .CRW(1)) idle_host[1] ();
  credit_link_if #(.DATA_W(1), .CRW(1)) idle_wc[2] ();
  credit_link_if #(.DATA_W(DW), .CRW(1)) out_lnk[NUM_LANES] ();
  assign idle_host[0].put  = 1'b0;
  assign idle_host[0].data = '0;
  for (genvar r = 0; r < 2; r++) begin : G_IDLE_WC
    assign idle_wc[r].put  = 1'b0;
    assign idle_wc[r].data = 1'b0;
  end

  sienna_top #(
      .SET_PORT     (0),
      .NUM_LANES    (NUM_LANES),
      .N            (N),
      .TILE_SIZE    (TILE_SIZE),
      .WC_TILES     (WC_TILES),
      .CONTROL_WIDTH(CONTROL_WIDTH),
      .LFSR_WIDTH   (LFSR_WIDTH),
      .PACK_ENTRIES (PACK_ENTRIES),
      .DIM_W        (DIM_W),
      .OUT_MAX      (OUT_MAX),
      .OUT_CRW      (1)
  ) dut (
      .clk_i               (aclk),
      .rstn_i              (rstn),
      .cfg_load_i          (cfg_load),
      .cfg_m_i             (cfg_m),
      .cfg_kb_i            (cfg_kb),
      .cfg_n_i             (cfg_n),
      .cfg_residual_i      (cfg_residual),
      .cfg_bias_i          (cfg_bias),
      .cfg_act_i           (cfg_act),
      .cfg_tier_i          (cfg_tier),
      .cfg_train_i         (cfg_train),
      .cfg_seed_i          (cfg_seed),
      .cfg_lane_i          (cfg_lane),
      .cfg_add_i           (cfg_add),
      .cfg_pack_shift_i    (cfg_pack_shift),
      .cfg_pack_map_i      (cfg_pack_map),
      .cfg_pack_act_i      (cfg_pack_act),
      .cfg_pack_lane_i     (cfg_pack_lane),
      .busy_o              (busy),
      .done_o              (done),
      .a_rows              (a_lnk),
      .w_rows              (w_lnk),
      .w_bias_i            (w_bias),
      .w_req_scale_i       (w_req_scale),
      .set_done_o          (set_done),
      .host                (idle_host),
      .bias_i              ('0),
      .wc_region           (idle_wc),
      .wc_write_enable_i   (1'b0),
      .wc_write_addr_i     ('0),
      .north_write_enable_i(1'b0),
      .north_write_data_i  ('0),
      .north_write_reset_i (1'b0),
      .west_write_enable_i (1'b0),
      .west_write_data_i   ('0),
      .west_write_reset_i  (1'b0),
      .drained_i           (1'b0),
      .copy_sel_o          (),
      .pipeline_complete_o (),
      .done_set_id_o       (),
      .systolic_busy_o     (),
      .gpnae_busy_o        (),
      .maxpool_busy_o      (),
      .dropout_busy_o      (),
      .coef_wr_i           (coef_wr),
      .coef_addr_i         (coef_addr),
      .coef_data_i         (coef_data),
      .coef_ready_o        (coef_ready),
      .out                 (out_lnk)
  );

  // ---------------------------------------------------------------------------------------------------------------------------------
  // Activation rows: a beat is taken only against a credit, and put on a_rows the next cycle (registered put and data).
  logic a_has, a_take;
  credit_counter #(.MAX(2 * N), .CRW(RCW)) a_cc (.clk_i(aclk), .rstn_i(rstn), .put_i(a_take), .credit_i(a_lnk.credit),
                                                .has_credit_o(a_has), .count_o());
  assign s_axis_a_tready = a_has;
  assign a_take = s_axis_a_tvalid && a_has;
  always_ff @(posedge aclk or negedge rstn)
    if (!rstn) a_lnk.put <= 1'b0;
    else a_lnk.put <= a_take;
  always_ff @(posedge aclk)
    if (a_take) a_lnk.data <= s_axis_a_tdata[N*DW-1:0];

  // ---------------------------------------------------------------------------------------------------------------------------------
  // Weight stream: commands, rows, bias records.
  typedef enum logic [1:0] {W_CMD, W_ROWS, W_GATHER, W_BIAS} w_state_t;
  w_state_t w_st;
  logic [29:0] w_rem;
  logic [$clog2(BIAS_BEATS + 1)-1:0] w_bi;
  logic [BIAS_BEATS*AXIS_W-1:0] bias_buf;  // the record's last beat may have unused high bits
  logic w_has, w_take, w_bad;
  credit_counter #(.MAX(2 * N), .CRW(RCW)) w_cc (.clk_i(aclk), .rstn_i(rstn), .put_i(w_take), .credit_i(w_lnk.credit),
                                                .has_credit_o(w_has), .count_o());
  assign s_axis_w_tready = (w_st == W_CMD) || (w_st == W_GATHER) || (w_st == W_ROWS && w_has);
  assign w_take = (w_st == W_ROWS && s_axis_w_tvalid && w_has) || (w_st == W_BIAS && w_has);
  assign w_bias = bias_buf[N*ACC_DATA_WIDTH-1:0];
  assign w_req_scale = bias_buf[N*ACC_DATA_WIDTH +: N*SCALE_W];
  always_ff @(posedge aclk or negedge rstn)
    if (!rstn) begin
      w_st      <= W_CMD;
      w_rem     <= '0;
      w_bi      <= '0;
      w_bad     <= 1'b0;
      w_lnk.put <= 1'b0;
    end else begin
      w_bad     <= 1'b0;
      w_lnk.put <= w_take;
      unique case (w_st)
        W_CMD:
          if (s_axis_w_tvalid)
            case (s_axis_w_tdata[31:30])
              2'd0: if (s_axis_w_tdata[29:0] != 0) begin
                w_rem <= s_axis_w_tdata[29:0];
                w_st  <= W_ROWS;
              end
              2'd1: begin
                w_bi <= '0;
                w_st <= W_GATHER;
              end
              default: w_bad <= 1'b1;
            endcase
        W_ROWS:
          if (w_take) begin
            w_rem <= w_rem - 1'b1;
            if (w_rem == 1) w_st <= W_CMD;
          end
        W_GATHER:
          if (s_axis_w_tvalid) begin
            w_bi <= w_bi + 1'b1;
            if (int'(w_bi) == BIAS_BEATS - 1) w_st <= W_BIAS;
          end
        W_BIAS:
          if (w_take) w_st <= W_CMD;
      endcase
    end
  always_ff @(posedge aclk) begin
    if (w_take) w_lnk.data <= (w_st == W_ROWS) ? s_axis_w_tdata[N*DW-1:0] : '0;  // a bias row's data is ignored
    if (w_st == W_GATHER && s_axis_w_tvalid) bias_buf[w_bi*AXIS_W +: AXIS_W] <= s_axis_w_tdata;
  end

  // ---------------------------------------------------------------------------------------------------------------------------------
  // Results: a FIFO per lane, its slots credited back one per cycle; a beat when all of its group's lanes hold RPB words. The stream
  // order is the same for every RPB: beat word i is lane (group * LPB + i % LPB)'s word i / LPB from its head.
  logic [NUM_LANES-1:0] lane_ne;  // the lane holds RPB words
  logic [NUM_LANES-1:0][RPB-1:0][DW-1:0] lane_head;
  logic [NUM_LANES-1:0] lane_pop;
  logic [$clog2(GROUPS + 1)-1:0] grp;
  logic beat_go;
  logic [31:0] out_beats, out_sent;
  for (genvar l = 0; l < NUM_LANES; l++) begin : G_LANE
    logic [DW-1:0] mem[OUT_DEPTH];
    logic [OAW:0] wp, rp;
    logic [OAW:0] owed;  // slots freed or never advertised, not yet credited
    logic cr;
    logic [OAW:0] cnt;
    assign cnt        = wp - rp;
    assign lane_ne[l] = cnt >= (OAW + 1)'(RPB);
    for (genvar r = 0; r < RPB; r++) begin : G_HEAD
      logic [OAW-1:0] ra;  // wraps with the FIFO
      assign ra              = rp[OAW-1:0] + OAW'(r);
      assign lane_head[l][r] = mem[ra];
    end
    assign out_lnk[l].credit = cr;
    always_ff @(posedge aclk)
      if (out_lnk[l].put) mem[wp[OAW-1:0]] <= out_lnk[l].data;
    always_ff @(posedge aclk or negedge rstn)
      if (!rstn) begin
        wp   <= '0;
        rp   <= '0;
        owed <= (OAW + 1)'(OUT_DEPTH);
        cr   <= 1'b0;
      end else begin
        wp   <= wp + (OAW + 1)'(out_lnk[l].put);
        rp   <= rp + (lane_pop[l] ? (OAW + 1)'(RPB) : '0);
        cr   <= owed != 0;
        owed <= owed - (OAW + 1)'(owed != 0) + (lane_pop[l] ? (OAW + 1)'(RPB) : '0);
      end
  end

  // Every lane index here is a constant: Vivado 2025.2 elaborated the variable index lane_head[int'(grp) * WPB + i] wrongly (bytes 5, 6
  // and 7 of an 8-lane beat from lanes 1, 2 and 1, and those lanes' FIFOs removed), where simulators took lanes 5, 6 and 7.
  logic [WPB-1:0][DW-1:0] beat_words;
  logic [WPB-1:0] beat_ne;
  logic grp_full;
  for (genvar i = 0; i < WPB; i++) begin : G_BEAT
    logic [GROUPS-1:0][DW-1:0] w_g;  // word i of each group's beat
    logic [GROUPS-1:0] ne_g;
    for (genvar q = 0; q < GROUPS; q++) begin : G_GRP
      assign w_g[q]  = lane_head[q * LPB + i % LPB][i / LPB];
      assign ne_g[q] = lane_ne[q * LPB + i % LPB];
    end
    if (GROUPS == 1) begin : G_ONE
      assign beat_words[i] = w_g[0];
      assign beat_ne[i]    = ne_g[0];
    end else begin : G_SEL
      assign beat_words[i] = w_g[grp];
      assign beat_ne[i]    = ne_g[grp];
    end
  end
  assign grp_full = &beat_ne;
  assign beat_go = grp_full && (!m_axis_out_tvalid || m_axis_out_tready);
  for (genvar l = 0; l < NUM_LANES; l++) begin : G_POP
    assign lane_pop[l] = beat_go && (GROUPS == 1 || int'(grp) == l / LPB);
  end
  assign m_axis_out_tkeep = '1;
  always_ff @(posedge aclk or negedge rstn)
    if (!rstn) begin
      grp               <= '0;
      m_axis_out_tvalid <= 1'b0;
      m_axis_out_tlast  <= 1'b0;
    end else begin
      if (m_axis_out_tvalid && m_axis_out_tready) m_axis_out_tvalid <= 1'b0;
      if (beat_go) begin
        m_axis_out_tvalid <= 1'b1;
        m_axis_out_tlast  <= (out_beats != 0) && (out_sent + 1 == out_beats);
        grp               <= (int'(grp) == GROUPS - 1) ? '0 : grp + 1'b1;
      end
    end
  always_ff @(posedge aclk)
    if (beat_go) m_axis_out_tdata <= beat_words;

  // ---------------------------------------------------------------------------------------------------------------------------------
  // AXI-Lite: one write and one read at a time.
  logic [AXIL_AW-1:0] awaddr_q;
  logic aw_got, w_got;
  logic [31:0] wdata_q;
  logic wr_go;
  logic [31:0] cycles, sets;
  logic st_done, st_coef_refused, st_start_refused, st_w_cmd_bad, irq_en;
  logic start_req, clear_req;

  assign s_axi_ctrl_awready = !aw_got && !s_axi_ctrl_bvalid;
  assign s_axi_ctrl_wready  = !w_got && !s_axi_ctrl_bvalid;
  assign s_axi_ctrl_bresp   = 2'b00;
  assign s_axi_ctrl_rresp   = 2'b00;
  assign wr_go = aw_got && w_got;
  always_ff @(posedge aclk or negedge rstn)
    if (!rstn) begin
      aw_got            <= 1'b0;
      w_got             <= 1'b0;
      s_axi_ctrl_bvalid <= 1'b0;
    end else begin
      if (s_axi_ctrl_awvalid && s_axi_ctrl_awready) aw_got <= 1'b1;
      if (s_axi_ctrl_wvalid && s_axi_ctrl_wready) w_got <= 1'b1;
      if (wr_go) begin
        aw_got            <= 1'b0;
        w_got             <= 1'b0;
        s_axi_ctrl_bvalid <= 1'b1;
      end
      if (s_axi_ctrl_bvalid && s_axi_ctrl_bready) s_axi_ctrl_bvalid <= 1'b0;
    end
  always_ff @(posedge aclk) begin
    if (s_axi_ctrl_awvalid && s_axi_ctrl_awready) awaddr_q <= s_axi_ctrl_awaddr;
    if (s_axi_ctrl_wvalid && s_axi_ctrl_wready) wdata_q <= s_axi_ctrl_wdata;  // full-word registers: wstrb is not used
  end

  wire [AXIL_AW-1:0] wa = awaddr_q & ~AXIL_AW'(3);
  wire cfg_wr = wr_go && wa >= AXIL_AW'('h100) && wa < AXIL_AW'('h100 + 4 * CFG_WORDS);
  assign start_req = wr_go && wa == AXIL_AW'('h00) && wdata_q[0];
  assign clear_req = wr_go && wa == AXIL_AW'('h00) && wdata_q[1];
  always_ff @(posedge aclk or negedge rstn)
    if (!rstn) begin
      cfg_vec          <= '0;
      cfg_load         <= 1'b0;
      irq_en           <= 1'b0;
      out_beats        <= '0;
      out_sent         <= '0;
      coef_addr        <= '0;
      coef_data        <= '0;
      coef_wr          <= 1'b0;
      cycles           <= '0;
      sets             <= '0;
      st_done          <= 1'b0;
      st_coef_refused  <= 1'b0;
      st_start_refused <= 1'b0;
      st_w_cmd_bad     <= 1'b0;
    end else begin
      cfg_load <= start_req && !busy;
      coef_wr  <= 1'b0;
      if (cfg_wr) cfg_vec[(wa - AXIL_AW'('h100)) / 4 * 32 +: 32] <= wdata_q;
      if (wr_go && wa == AXIL_AW'('h00)) irq_en <= wdata_q[2];
      if (wr_go && wa == AXIL_AW'('h0C)) out_beats <= wdata_q;
      if (wr_go && wa == AXIL_AW'('h14)) coef_addr <= wdata_q[8:0];
      if (wr_go && wa == AXIL_AW'('h18)) begin
        coef_wr   <= 1'b1;
        coef_data <= wdata_q;
      end
      if (coef_wr && !coef_ready) st_coef_refused <= 1'b1;  // sienna_top refuses it in this cycle
      if (coef_wr) coef_addr <= coef_addr + 1'b1;
      if (clear_req) begin
        st_done          <= 1'b0;
        st_coef_refused  <= 1'b0;
        st_start_refused <= 1'b0;
        st_w_cmd_bad     <= 1'b0;
      end
      if (start_req && busy) st_start_refused <= 1'b1;
      if (start_req && !busy) begin
        cycles   <= '0;
        sets     <= '0;
        out_sent <= '0;
        st_done  <= 1'b0;
      end else begin
        if (busy) cycles <= cycles + 1'b1;
        if (set_done) sets <= sets + 1'b1;
        if (beat_go) out_sent <= out_sent + 1'b1;
      end
      if (done) st_done <= 1'b1;
      if (w_bad) st_w_cmd_bad <= 1'b1;
    end
  assign irq = irq_en && st_done;

  logic [31:0] rd;
  always_comb begin
    rd = '0;
    unique case (s_axi_ctrl_araddr & ~AXIL_AW'(3))
      AXIL_AW'('h00): rd = {29'd0, irq_en, 2'd0};
      AXIL_AW'('h04): rd = {23'd0, m_axis_out_tvalid && !m_axis_out_tready, w_has, a_has, st_w_cmd_bad, st_start_refused,
                            st_coef_refused, coef_ready, st_done, busy};
      AXIL_AW'('h08): rd = cycles;
      AXIL_AW'('h0C): rd = out_beats;
      AXIL_AW'('h10): rd = out_sent;
      AXIL_AW'('h14): rd = {23'd0, coef_addr};
      AXIL_AW'('h1C): rd = sets;
      AXIL_AW'('h20): rd = {FMT_CODE, 8'(N), 8'(NUM_LANES), 8'(TILE_SIZE)};
      AXIL_AW'('h24): rd = {16'(AXIS_W), 16'(CFG_WORDS)};
      AXIL_AW'('h28): rd = {16'(BIAS_BEATS), 16'(WC_TILES)};
`ifdef SIENNA_LANE_BLOCKS
      AXIL_AW'('h2C): rd = 32'h5349_0002;
`else
      AXIL_AW'('h2C): rd = 32'h5349_0001;
`endif
      default:
        if ((s_axi_ctrl_araddr & ~AXIL_AW'(3)) >= AXIL_AW'('h100) && (s_axi_ctrl_araddr & ~AXIL_AW'(3)) < AXIL_AW'('h100 + 4 * CFG_WORDS))
          rd = cfg_vec[((s_axi_ctrl_araddr & ~AXIL_AW'(3)) - AXIL_AW'('h100)) / 4 * 32 +: 32];
    endcase
  end
  assign s_axi_ctrl_arready = !s_axi_ctrl_rvalid;
  always_ff @(posedge aclk or negedge rstn)
    if (!rstn) s_axi_ctrl_rvalid <= 1'b0;
    else if (s_axi_ctrl_arvalid && s_axi_ctrl_arready) s_axi_ctrl_rvalid <= 1'b1;
    else if (s_axi_ctrl_rvalid && s_axi_ctrl_rready) s_axi_ctrl_rvalid <= 1'b0;
  always_ff @(posedge aclk)
    if (s_axi_ctrl_arvalid && s_axi_ctrl_arready) s_axi_ctrl_rdata <= rd;

  // tlast and tkeep are unused on the inputs: the commands and the configured sizes delimit the streams.
  wire unused_ok = &{1'b0, s_axis_a_tlast, s_axis_w_tlast, s_axi_ctrl_wstrb};
endmodule
