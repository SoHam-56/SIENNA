`timescale 1ns / 100ps

// sienna_top's layer contract (SET_PORT = 0): one network layer as C = A x B (+ bias, + residual), scheduled entirely in hardware into sienna_pipe's set contract.
// The host writes a configuration, then streams data in a fixed order on two row links (L10); every per-set decision is made here.
//
// Weight stream (w_rows), per column block c of N output columns: the bias row (if cfg_bias_i), then the block's
// ceil(cfg_kb_i/N) weight tiles of N rows each, once if the block is cached, else once per row tile.
// A block is cached when it has more than one row tile and at most WC_TILES/2 weight tiles.
// Activation stream (a_rows), per column block, per row tile: the depth tiles of A (N rows each), then the residual tile if cfg_residual_i.
// Row credits, in stream order: a set's N A rows (and N B rows if uncached) while an L0 credit is held, a bias row's one, a cache tile's N.
// Requantizing builds (int8): every block has a bias beat, its int32 bias and requantize scales on w_bias_i and w_req_scale_i with its put (its row ignored).
// int8 residual: the depth passes' last is a hold set and the residual pass an add set (sienna-int8-residual).
// Results leave per output tile on the output links (L9), column blocks outer and row tiles inner; lane L's j-th word of a set is element j of lane L's
// block (the identity pool's per-lane activation banks; any other pool: word j*NUM_LANES + L).
module sienna_sched #(
    parameter int N                 = 16,
    parameter int WC_TILES          = 128,
    parameter int CONTROL_WIDTH     = 3,
    parameter int LFSR_WIDTH        = 32,
    parameter int DIM_W             = 16,  // width of the configured sizes
    parameter int PACK_ENTRIES      = 8
) (
    input logic clk_i,
    input logic rstn_i,

    // Configuration, taken while idle; the layer starts at once.
    input logic                     cfg_load_i,
    input logic [DIM_W-1:0]         cfg_m_i,         // rows of A and C
    input logic [DIM_W-1:0]         cfg_kb_i,        // depth of the product for each column block
    input logic [DIM_W-1:0]         cfg_n_i,         // columns of C
    input logic                     cfg_residual_i,  // add an M x N residual input, streamed with A
    input logic                     cfg_bias_i,      // add a bias row, streamed with the weights
    input logic [CONTROL_WIDTH-1:0] cfg_act_i,
    input logic [1:0]               cfg_tier_i,  // the lanes' accuracy tier for the layer: 0 within 1%, 1 within 5%, 2 within 10%
    input logic                     cfg_train_i,
    input logic [LFSR_WIDTH-1:0]    cfg_seed_i,
    // Taken with cfg_load_i where the build has them (int8; 1-bit dummies in floats): the layer's requantize and lane words (D-2), and
    // the residual ADD's words, whose in1_zero_point is ignored for cfg_lane_i's zero_point, the conv output's
    input fmt_pkg::lane_entry_t cfg_lane_i,
    input fmt_pkg::add_params_t cfg_add_i,
    // Packing, taken with cfg_load_i: every set of the layer is packed this way (sienna-packing)
    input logic [2:0]                          cfg_pack_shift_i,
    input logic [N/2-1:0][$clog2(PACK_ENTRIES)-1:0] cfg_pack_map_i,
    input logic [PACK_ENTRIES-1:1][CONTROL_WIDTH-1:0] cfg_pack_act_i,
    input fmt_pkg::lane_entry_t [PACK_ENTRIES-1:1] cfg_pack_lane_i,  // entries 1..: requantize and lane words, as cfg_lane_i
    output logic                    busy_o,
    output logic                    done_o,  // one cycle: the layer's last result has left

    // The rows are registered as they come in (their puts into the grants and counters were an input path of 0.94 ns); the credits leave in the cycle of
    // their grant, so a set's last row brings the next set's credits a cycle later, as a register on the credits did.
    credit_link_if.consumer          a_rows,  // L10: one row of N words per put; a set's N credits may come with the last row's put (count 1 + N - 1 = N after it), so the producer counter needs MAX >= N
    credit_link_if.consumer          w_rows,  // L10: one row of N words per put, in the weight stream's order; two cache tiles may be granted, so the producer counter needs MAX 2N
    // int8 only: with each block's bias row on the weight stream
    input  logic [N-1:0][fmt_pkg::ACC_DATA_WIDTH-1:0] w_bias_i,
    input  fmt_pkg::requant_scale_t [N-1:0] w_req_scale_i,  // per channel: the requantize scale

    output logic                     set_done_o,  // a set left the pipeline with its last word (partial sums leave with no results)

    // Into sienna_pipe's set contract: L0, L2, the bias and the write buses; set_done_i is its pipeline_complete_o
    credit_link_if.producer          host,  // L0: a set's put with its last row, its sideband the data
    credit_link_if.producer          wc_region[2],  // L2: a cached block's fill of its region
    output logic [N-1:0][fmt_pkg::ACC_DATA_WIDTH-1:0] bias_o,  // with the put: the block's bias, widened
    output logic                     wc_write_enable_o,  // a cache tile row at wc_write_addr_o, on the north bus
    output logic [$clog2(WC_TILES*N*N)-1:0] wc_write_addr_o,
    output logic                     north_write_enable_o,  // B rows, identity rows or cache fills
    output logic [N-1:0][fmt_pkg::DATA_WIDTH-1:0] north_write_data_o,
    output logic                     west_write_enable_o,  // A rows
    output logic [N-1:0][fmt_pkg::DATA_WIDTH-1:0] west_write_data_o,
    input  logic                     set_done_i
);
  localparam int DATA_WIDTH     = fmt_pkg::DATA_WIDTH;  // every word: operands, bias rows, results
  localparam int ACC_DATA_WIDTH = fmt_pkg::ACC_DATA_WIDTH;  // bias and sums: int32 in int8, fp32 in every float format
  localparam int HALF = WC_TILES / 2;  // cache tiles per column block; the other half fills with the next block
  localparam int WCTW = $clog2(WC_TILES);
  localparam int WCAW = $clog2(WC_TILES * N * N);
  localparam int RW = (N > 1) ? $clog2(N) : 1;  // row within a tile
  localparam logic [DATA_WIDTH-1:0] ONE = fmt_pkg::ONE_VALUE;  // the identity pass's 1: 1.0 in floats, 1 in int8 (the residual's codes exactly in int32)
  // The bias rides the weight row when it is as wide as a word, else w_bias_i carries it; either way it widens exactly to the accumulator.
  localparam bit BIAS_ROW = (fmt_pkg::BIAS_DATA_WIDTH == DATA_WIDTH);
  localparam int BIAS_SHIFT = ACC_DATA_WIDTH - fmt_pkg::BIAS_DATA_WIDTH;  // the widening: low bits zero, 0 where BIAS_DATA_WIDTH == ACC_DATA_WIDTH
  localparam int RCW = $clog2(N + 1);  // row credits: a set's or a tile's N in one cycle
  localparam int TOW = $clog2(2 * N + 1);  // cache tile rows outstanding: at most two tiles
  localparam int NOW = 8;  // sets started and not yet complete, bounded by the pipeline's SETS_IN_FLIGHT

  `include "sienna_set_side.svh"

  function automatic logic [DIM_W-1:0] tiles(input logic [DIM_W-1:0] x);
    return (x + DIM_W'(N - 1)) / DIM_W'(N);
  endfunction

  // The rows, a cycle after their put, and the first cycle out of reset.
  logic a_put_q, w_put_q;
  logic [N-1:0][DATA_WIDTH-1:0] a_data_q, w_data_q;
  logic [N-1:0][fmt_pkg::ACC_DATA_WIDTH-1:0] w_bias_q;
  fmt_pkg::requant_scale_t [N-1:0] w_scale_q;
  logic live;  // out of reset for a cycle: no row credit before it
  // Configuration and what follows from it.
  logic [DIM_W-1:0] rt, ct, dt, np;  // row tiles, column blocks, weight tiles per block, passes per output tile
  logic [DIM_W-1:0] rt_m1, dt_m1, np_m1;  // rt - 1, dt - 1, np - 1, registered at the load: no decrementer in the issuer's cone
  logic [DIM_W-1:0] is_blk1, is_p1, wt_tg1;  // is_blk + 1, is_p + 1, wt_tg + 1, kept with them (the increments ahead of the issue compares were 1.16 ns at 45 nm)
  // The configuration a cycle on: the load acts on these (the host's dimensions into the tile counts and the counters was an input path).
  logic                     c_load, c_load2, c_load3;  // the configuration registered, its tile counts, then what follows from them: the load follows c_load3
  // From the tile counts, a stage ahead of the load (c_d -> d + residual - 1 -> np_m1 in the load's own cycle was 1.02-1.07 ns at 0.8).
  logic [DIM_W-1:0]         c_np, c_rt_m1, c_dt_m1, c_np_m1;
  logic                     c_p_last, c_r_last, c_p_dlast, c_p_dt, c_cached;
  logic [DIM_W-1:0]         c_r, c_c, c_d;  // tiles(c_m), tiles(c_n), tiles(c_kb), off the load's own cycle (c_kb into np_m1 was 1.07 ns)
  logic [DIM_W-1:0]         c_m, c_kb, c_n;
  logic                     c_residual, c_bias, c_train;
  logic [CONTROL_WIDTH-1:0] c_act;
  logic [1:0]               c_tier;
  logic [LFSR_WIDTH-1:0]    c_seed;
  fmt_pkg::lane_entry_t c_lane;
  fmt_pkg::add_params_t c_add;
  logic [2:0]                                  c_pack_shift;
  logic [N/2-1:0][$clog2(PACK_ENTRIES)-1:0]    c_pack_map;
  logic [PACK_ENTRIES-1:1][CONTROL_WIDTH-1:0]  c_pack_act;
  fmt_pkg::lane_entry_t [PACK_ENTRIES-1:1] c_pack_lane;
  logic p_last, r_last, p_dlast, p_dt;  // is_p == np - 1, is_r == rt - 1, is_p == dt - 1, is_p == dt, kept with is_p and is_r
  logic res_q, bias_q, cached, train_q;
  logic [CONTROL_WIDTH-1:0] act_q;
  logic [1:0] tier_q;
  logic [LFSR_WIDTH-1:0] seed_q;
  fmt_pkg::lane_entry_t lane_q;  // the layer's requantize and lane words
  logic [2:0] pk_shift_q;  // packing configuration, as the cfg_pack_* ports
  logic [N/2-1:0][$clog2(PACK_ENTRIES)-1:0] pk_map_q;
  logic [PACK_ENTRIES-1:1][CONTROL_WIDTH-1:0] pk_act_q;
  fmt_pkg::lane_entry_t [PACK_ENTRIES-1:1] pk_lane_q;
  logic active;
  logic int_res;  // an int8 residual layer: pass dt-1 holds, pass dt adds
  // The pipeline this layer runs on (sienna_pipe, beside this in sienna_top): a set's start and its sideband, the buses.
  logic                          p_start, p_acc, p_bias_v, p_cached, p_complete, p_complete_q, p_wc_we;  // p_complete_q: set_done_i registered, so the pipe's completion cone stays out of n_out
  logic [N-1:0][ACC_DATA_WIDTH-1:0]       p_bias;
  fmt_pkg::requant_scale_t [N-1:0] p_scale;  // the requantize scales of the set being started
  logic [N-1:0][DATA_WIDTH-1:0]        p_west, p_north;
  logic [WCTW-1:0]               p_tile;
  logic [WCAW-1:0]               p_wc_addr;
  logic                          p_wc_last;  // the set is its block's last cached pass: the region's fill closes with it
  logic                          p_west_we, p_north_we;
  logic [LFSR_WIDTH-1:0]         p_seed;
  set_side_t p_side, p_side_base;  // the sideband; the base before a residual's add set takes its identity requantize
  logic [1:0] l0_cnt;  // the staging credits held (L0)
  // The cache regions (L2).
  logic wc_has[2];  // per region: its credit is held
  logic wl_put;  // the loader opens its block's fill this cycle
  // The weight loader: bias rows and, for cached layers, each block's tiles into half c%2 of the cache.
  logic [N-1:0][ACC_DATA_WIDTH-1:0] bias_buf[2];
  fmt_pkg::requant_scale_t [N-1:0] scale_buf[2];  // the requantize scales of the block each half holds
  logic [DIM_W-1:0] wl_blk;  // block the loader works on
  logic wl_bias_done;  // its bias row is in
  logic [DIM_W-1:0] wl_tile;  // tiles of it complete
  logic [RW-1:0] wl_row;
  logic [DIM_W-1:0] tiles_in[2];  // complete tiles in each half, for the block that half holds
  logic [1:0] bias_in;  // the bias row for the block each half holds is in
  logic wl_pre, wl_may, wl_take_bias, wl_take_tile, wl_bias_due;
  logic wl_opened;  // the loader's block has its region's fill open
  logic wb_gr;  // the loader's bias row is granted, not yet in
  logic [DIM_W-1:0] wt_tg;  // the loader's tiles granted so far (N rows each)
  logic [TOW-1:0] wt_out;  // tile rows granted, not yet in
  logic wb_grant, wt_grant;
  // The set issuer: for each block, row tile and pass, N rows of A (and B if not cached) on the credits it grants, then the start.
  logic [DIM_W-1:0] is_blk;  // block the issuer works on
  logic [DIM_W-1:0] is_p;  // the issuer's next pass to grant
  logic [DIM_W-1:0] is_r;  // the set being received
  logic is_res_pass;  // that pass is the residual's
  logic is_cached_pass;
  logic [NOW-1:0] n_out;  // sets started and not yet complete
  logic [LFSR_WIDTH-1:0] seed_mul;  // 0x85EBCA6B times the sets started so far, kept by adding the constant per start (no multiplier)
  logic pend;  // a set is granted and not yet started
  logic [RCW-1:0] a_need, w_need;  // its rows still to come
  logic a_n0, a_n1, w_n0, w_n1;  // a_need, w_need are 0, 1: registers beside them
  logic [3:0] gt_q;  // per candidate: its cache tile is in
  logic wt_ok_q;  // the loader's block has a tile to grant and room for its rows
  logic [DIM_W-1:0] wl_tile1;  // wl_tile + 1
  logic [RW-1:0] a_row;  // its A rows in, for the residual pass's identity row
  logic a_take, w_set_row;  // an A row; a weight row that is the set's B row
  logic w_is_b;  // a weight row is the pending set's B row
  logic s_grant;  // a set's row credits go out this cycle
  logic [DIM_W-1:0] g_blk, g_p;  // the set the next grant is for
  logic g_res, g_need_w, g_l0_ok, g_bias_ok, g_tile_ok, g_ok;
  logic [DIM_W-1:0] gc_blk[4], gc_p[4];  // its candidates: the next block's first set, this block's pass 0, pass is_p1, pass is_p
  // The block compares as counters, each moved by one with the counters it compares (is_blk1 < ct, the magnitude compare at the head
  // of the issue and loader grants, was the scheduler's limit at 0.8 ns: is_blk1 -> gc_blk_ok -> g_ok -> wt_tg1, 1.03-1.08 ns).
  logic [DIM_W-1:0]        blk_rem, wl_rem;  // ct - is_blk, ct - wl_blk
  logic signed [DIM_W:0]   wl_ahead;  // wl_blk - is_blk
  logic signed [DIM_W:0]   wl_ahead_up, wl_ahead_dn;  // it plus 1, less 1
  // Their compares, each a register that moves with its counters: no compare stands ahead of a grant or a counter's enable (0.89-0.97 ns at 0.8).
  logic blk_lt_ct, blk1_lt_ct, wl_lt_ct, wl_le_blk, wl_le_blk1, wl_eq_blk, wl_eq_blk1;
  logic wl_full, wl_full1;  // wl_tile == dt, wl_tile1 == dt
  logic d_is0, d_is1;  // dt == 0, dt == 1
  logic p1_dt;  // is_p1 == dt
  logic wl_due_c, wl_may_c, wl_row_last;  // wl_bias_due and wl_may as a cached layer has them; wl_row == N - 1, a register
  logic wl_step;  // wl_next, a cycle later: the loader's counters move on it, and the loader decides nothing in that cycle
  logic start_q;  // p_start, a cycle later: the seed product and the count of sets out move on it
  logic res_wait;  // a residual set may be granted next: no new tile grant
  logic wl_next, is_next;  // the loader's, the issuer's block is done: its counters step
  logic [3:0] gc_res, gc_bias, gc_tile, gc_blk_ok, gc_wl_le;  // g_res, g_bias_ok, g_tile_ok, g_blk < ct and wl_blk <= g_blk for each
  logic [1:0] gc_sel;  // which one it is, from registers only

`ifndef SYNTHESIS  // interface widths are not elaboration constants in Verilator, so the row links are checked at time 0
  initial
    if ($bits(a_rows.data) != N * DATA_WIDTH || $bits(a_rows.credit) != RCW || $bits(w_rows.data) != N * DATA_WIDTH ||
        $bits(w_rows.credit) != RCW)
      $fatal(1, "sienna_top: the row links need data %0d bits and credit %0d, found A %0d and %0d, W %0d and %0d", N * DATA_WIDTH, RCW,
             $bits(a_rows.data), $bits(a_rows.credit), $bits(w_rows.data), $bits(w_rows.credit));
`endif
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) {a_put_q, w_put_q} <= '0;
    else {a_put_q, w_put_q} <= {a_rows.put, w_rows.put};
  always_ff @(posedge clk_i) begin
    if (a_rows.put) a_data_q <= a_rows.data;
    if (w_rows.put) begin
      w_data_q  <= w_rows.data;
      w_bias_q  <= w_bias_i;
      w_scale_q <= w_req_scale_i;
    end
  end
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) live <= 1'b0;
    else live <= 1'b1;

  assign int_res = fmt_pkg::HAS_RESIDUAL_ADD && res_q;

  credit_counter #(.MAX(2), .CRW(1)) l0_cc (.clk_i(clk_i), .rstn_i(rstn_i), .put_i(host.put), .credit_i(host.credit),
                                            .has_credit_o(), .count_o(l0_cnt));
  assign host.put = p_start;
  assign host.data = p_side;
  always_comb begin
    p_side_base          = '0;
    p_side_base.wc_last       = p_wc_last;
    p_side_base.weight_tile   = p_tile;
    p_side_base.weight_cached = p_cached;
    p_side_base.accumulate    = p_acc;
    p_side_base.bias_valid    = p_bias_v;
    p_side_base.train         = train_q;
    p_side_base.seed          = p_seed;
    p_side_base.pack_shift    = pk_shift_q;
    p_side_base.pack_map      = pk_map_q;
    p_side_base.act           = {pk_act_q, act_q};
    p_side_base.tier          = tier_q;
    p_side_base.entry         = {pk_lane_q, lane_q};
    p_side_base.scale         = p_scale;
    p_side_base.res_hold      = int_res && p_dlast;  // the conv's words and clamp, linear: its beats wait in hold_mem
    p_side_base.res_add       = int_res && is_res_pass;  // identity requantize, the ADD's words, the layer's activation
    if (p_side_base.res_hold) p_side_base.act[0] = CONTROL_WIDTH'(3'b101);
  end
  if (fmt_pkg::HAS_RESIDUAL_ADD) begin : G_ADD_SIDE
    fmt_pkg::add_params_t add_q;  // residual: the ADD's words, in1_zero_point the requantize zero point
    always_comb begin
      p_side = p_side_base;
      if (p_side.res_add) begin
        for (int c = 0; c < N; c++) p_side.scale[c] = fmt_pkg::rs_unity();  // scale 2^23 2^-23 = 1: the residual's codes unchanged
        p_side.entry[0] = fmt_pkg::le_add_out(p_side.entry[0]);  // zero point 0, clamp -128..127
        p_side.add                 = add_q;
      end
    end
    always_ff @(posedge clk_i or negedge rstn_i)  // the ADD's words with the configuration; in1_zero_point is the conv output's
      if (!rstn_i) add_q <= '0;
      else if (cfg_load_i && !active) begin
        add_q <= fmt_pkg::ap_with_in1_zp(cfg_add_i, fmt_pkg::le_zero_point(cfg_lane_i));
      end
  end else begin : G_NO_ADD_SIDE
    logic unused_add_words;  // only a build with the residual ADD reads them
    assign p_side = p_side_base;  // no residual: no add set is ever put
    assign unused_add_words = ^cfg_add_i;
  end

  // The cache regions (L2): the loader puts once per cached block's fill, on the region of its half, when it holds that region's credit.
  for (genvar r = 0; r < 2; r++) begin : G_WC
    credit_counter #(.MAX(1), .CRW(1)) cc (.clk_i(clk_i), .rstn_i(rstn_i), .put_i(wc_region[r].put), .credit_i(wc_region[r].credit),
                                           .has_credit_o(), .count_o(wc_has[r]));
    assign wc_region[r].put = wl_put && (wl_blk[0] == 1'(r));
    assign wc_region[r].data = 1'b0;
  end

  assign bias_o               = p_bias;
  assign wc_write_enable_o    = p_wc_we;
  assign wc_write_addr_o      = p_wc_addr;
  assign north_write_enable_o = p_north_we;
  assign north_write_data_o   = p_north;
  assign west_write_enable_o  = p_west_we;
  assign west_write_data_o    = p_west;
  assign p_complete           = set_done_i;
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) p_complete_q <= 1'b0;
    else p_complete_q <= p_complete;
  assign set_done_o = p_complete;

  // ── Weight loader: bias rows and, for cached layers, each block's tiles into half c%2 of the cache ──
  if ($bits(bias_buf[0][0]) != fmt_pkg::ACC_DATA_WIDTH) begin : G_BAD_BIAS_W  // the widened bias would truncate or pad silently
    $fatal(1, "sienna_top: bias words are %0d bits, the mesh's bias input %0d", $bits(bias_buf[0][0]), fmt_pkg::ACC_DATA_WIDTH);
  end
  // The loader may start block b once the issuer has finished block b-2, whose half it overwrites, and (cached) has opened the half's fill on its region's credit.
  // Uncached, block b's bias row follows block b-1's last B row in the stream, so its credit waits until that set's are granted.
  //   blk_lt_ct: is_blk < ct (blk_rem > 0); blk1_lt_ct: is_blk1 < ct (blk_rem > 1); wl_lt_ct: wl_blk < ct (wl_rem > 0)
  //   wl_le_blk, wl_le_blk1: wl_blk <= is_blk, is_blk1 (wl_ahead <= 0, 1); wl_eq_blk, wl_eq_blk1: equal to them (wl_ahead == 0, 1)
  // The block step is decided in one cycle and moves the counters in the next: the decision waits on a row's arrival, the bias and, uncached, the
  // issuer's candidate, and drove every loader counter through their adders (0.877 ns at N8, longer with DIM_W). One cycle per block.
  assign wl_next = active && wl_may && (!bias_q || wl_bias_done || wl_take_bias) && (!cached || ((wl_take_tile && wl_row_last) ? wl_full1 : wl_full));
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) {wl_step, start_q} <= '0;
    else {wl_step, start_q} <= {wl_next, p_start};
  assign wl_due_c = active && !wl_step && wl_lt_ct && wl_le_blk1 && bias_q && !wl_bias_done;
  assign wl_may_c = active && !wl_step && wl_lt_ct && wl_le_blk1 && wl_opened;
  assign is_next = active && p_start && p_last && r_last;
  assign wl_ahead_up = wl_ahead + (DIM_W+1)'(1);
  assign wl_ahead_dn = wl_ahead - (DIM_W+1)'(1);
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) begin
      {blk_lt_ct, blk1_lt_ct, wl_lt_ct, wl_eq_blk1} <= '0;
      {wl_le_blk, wl_le_blk1, wl_eq_blk} <= '1;
      {wl_full, d_is0} <= '1;
      {wl_full1, d_is1, p1_dt} <= '0;
    end else if (c_load3) begin
      {blk_lt_ct, wl_lt_ct} <= {2{c_c != '0}};
      blk1_lt_ct <= |c_c[DIM_W-1:1];
      {wl_le_blk, wl_le_blk1, wl_eq_blk, wl_eq_blk1} <= 4'b1110;
      {wl_full, d_is0} <= {2{c_p_dt}};
      {wl_full1, d_is1, p1_dt} <= {3{c_p_dlast}};
    end else if (active) begin
      if (is_next) {blk_lt_ct, blk1_lt_ct} <= {blk1_lt_ct, blk_rem > DIM_W'(2)};
      if (wl_step) wl_lt_ct <= |wl_rem[DIM_W-1:1];
      if (wl_step && !is_next) {wl_le_blk, wl_le_blk1, wl_eq_blk, wl_eq_blk1} <= {wl_ahead < 0, wl_le_blk, wl_ahead == -1, wl_eq_blk};
      if (is_next && !wl_step) {wl_le_blk, wl_le_blk1, wl_eq_blk, wl_eq_blk1} <= {wl_le_blk1, wl_ahead <= 2, wl_eq_blk1, wl_ahead == 2};
      if (wl_step) {wl_full, wl_full1} <= {d_is0, d_is1};
      else if (wl_take_tile && wl_row_last) {wl_full, wl_full1} <= {wl_full1, wl_tile1 == dt_m1};
      if (p_start) p1_dt <= p_last ? d_is1 : (is_p1 == dt_m1);
    end
  assign wl_pre = active && !wl_step && wl_lt_ct && wl_le_blk1 && (cached || gc_wl_le[gc_sel]);
  assign wl_put = wl_pre && cached && !wl_opened && wc_has[wl_blk[0]];
  assign wl_may = wl_pre && (!cached || wl_opened);
  assign wl_bias_due = wl_pre && bias_q && !wl_bias_done;  // the next weight row the loader expects is its block's bias

  // ── Set issuer: for each block, row tile and pass, N rows of A (and B if not cached) on the credits it grants, then the start ──
  assign is_res_pass    = res_q && p_dt;
  assign is_cached_pass = cached && !is_res_pass;
  assign a_take         = a_put_q;
  // A weight row is the pending set's B row while it needs any (they precede the next bias row in the stream), else the loader's.
  assign w_is_b         = !cached && pend && !w_n0;
  assign wl_take_bias   = w_put_q && !w_is_b && wl_bias_due;
  assign wl_take_tile   = w_put_q && cached && !wl_due_c;
  assign w_set_row      = w_put_q && w_is_b;
  assign p_start        = pend && (a_take ? a_n1 : a_n0) && (w_set_row ? w_n1 : w_n0);  // the last rows due arrive now, or are in

  // The set the next grant is for: the one after the pending set, else the issuer's.
  always_comb begin
    g_blk = is_blk;
    g_p   = is_p;
    if (pend) begin
      if (p_last) begin
        g_p = '0;
        if (r_last) g_blk = is_blk1;
      end else g_p = is_p1;
    end
  end
  // Its checks are made for each candidate and chosen late (through the g_blk mux they were 1.12 ns into wt_tg1).
  assign gc_blk = '{is_blk1, is_blk, is_blk, is_blk};
  assign gc_p   = '{'0, '0, is_p1, is_p};
  assign gc_sel = !pend ? 2'd3 : !p_last ? 2'd2 : r_last ? 2'd0 : 2'd1;
  for (genvar k = 0; k < 4; k++) begin : G_GC
    assign gc_res[k]    = res_q && ((k == 3) ? p_dt : (k == 2) ? p1_dt : d_is0);  // gc_p[k] == dt
    assign gc_bias[k]   = !bias_q || bias_in[gc_blk[k][0]] || (wl_take_bias && ((k == 0) ? wl_eq_blk1 : wl_eq_blk));  // its bias row in, or arriving now
    assign gc_tile[k]   = !(cached && !gc_res[k]) || gt_q[k];
    assign gc_blk_ok[k] = (k == 0) ? blk1_lt_ct : blk_lt_ct;  // gc_blk[k] < ct (gc_blk[0] is is_blk1, the others is_blk)
    assign gc_wl_le[k]  = (k == 0) ? wl_le_blk1 : wl_le_blk;  // wl_blk <= gc_blk[k]
  end
  assign g_res     = gc_res[gc_sel];
  assign g_need_w  = !cached && !g_res;  // an uncached layer's B rows come with the set
  assign g_l0_ok   = int'(l0_cnt) > int'(pend);  // an L0 credit held beyond the pending set's
  assign g_bias_ok = gc_bias[gc_sel];
  assign g_tile_ok = gc_tile[gc_sel];
  assign g_ok      = live && active && gc_blk_ok[gc_sel] && (!pend || p_start) && g_l0_ok && g_bias_ok && g_tile_ok;
  // A residual pass writes identity rows on the north bus, so it waits for no cache tile row to be outstanding or being granted, and
  // holds back new tile grants (res_wait, a register). The tile grant looks at registers only: it used to wait on the whole set grant, whose
  // depth it then added to its own counters. A grant in res_wait's first cycle only makes the residual set wait for that tile's rows.
  assign s_grant   = g_ok && (!g_res || (wt_out == '0 && !wt_grant));
  assign wb_grant  = live && wl_may && bias_q && !wl_bias_done && !wb_gr;
  assign wt_grant  = live && wl_may_c && cached && (!bias_q || wl_bias_done) && wt_ok_q && !res_wait && !(pend && is_res_pass);
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) res_wait <= 1'b0;
    else res_wait <= g_res && active && gc_blk_ok[gc_sel] && (!pend || a_n0 || a_n1) && g_l0_ok && g_bias_ok;  // from the pending set's last row on
  // The tile checks as registers, a cycle behind the counts. Both counts only move the safe way (a tile more is in, a row fewer is out) but at
  // the events that clear the flag for a cycle: a start or a load changes the candidates and frees a half, a grant takes room.
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) {gt_q, wt_ok_q} <= '0;
    else begin
      for (int k = 0; k < 4; k++) gt_q[k] <= active && !p_start && (tiles_in[gc_blk[k][0]] > gc_p[k]);
      wt_ok_q <= active && !wt_grant && (wt_tg < dt) && (int'(wt_out) <= N);
    end
  // One grant per stream per cycle: a set's, a bias row's or a tile's are never due together, so the counts never add.
  assign a_rows.credit = s_grant ? RCW'(N) : '0;
  // g_need_w is never a residual set's, so its grant is g_ok: the residual's wait for the cache rows stays out of this output.
  assign w_rows.credit = ((g_ok && g_need_w) || wt_grant) ? RCW'(N) : RCW'(int'(wb_grant));

  // Drive the pipeline: A rows on west; B rows, identity rows or cache fills on north.
  always_comb begin
    p_west_we  = a_take;
    p_west     = a_data_q;
    p_north_we = (a_take && is_res_pass) || w_set_row;
    p_north    = w_data_q;
    if (a_take && is_res_pass)
      for (int c = 0; c < N; c++) p_north[c] = (c == int'(a_row)) ? ONE : '0;
    p_wc_we    = wl_take_tile;
    p_wc_addr  = WCAW'((int'(wl_blk[0]) * HALF + int'(wl_tile)) * N * N + int'(wl_row) * N);
    p_acc      = int_res ? (is_p < dt_m1) : !p_last;  // int8 residual: the hold set closes the conv's sum, the add set is its own
    p_bias_v   = bias_q && (is_p == 0);
    p_bias     = bias_buf[is_blk[0]];
    p_scale    = scale_buf[is_blk[0]];
    p_cached   = is_cached_pass;
    p_wc_last  = is_cached_pass && r_last && p_dlast;
    p_tile     = WCTW'(int'(is_blk[0]) * HALF + int'(is_p));
    p_seed     = seed_q ^ seed_mul;
  end

  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      active <= 1'b0;
      rt <= '0;
      ct <= '0;
      dt <= '0;
      np <= '0;
      rt_m1 <= '0;
      dt_m1 <= '0;
      np_m1 <= '0;
      p_last <= 1'b0;
      r_last <= 1'b0;
      p_dlast <= 1'b0;
      p_dt <= 1'b0;
      res_q <= 1'b0;
      bias_q <= 1'b0;
      cached <= 1'b0;
      train_q <= 1'b0;
      act_q <= '0;
      tier_q <= '0;
      seed_q <= '0;
      lane_q <= '0;
      pk_shift_q <= '0;
      pk_map_q <= '0;
      pk_act_q <= '0;
      pk_lane_q <= '0;
      wl_blk <= '0;
      {blk_rem, wl_rem} <= '0;
      wl_ahead <= '0;
      wl_bias_done <= 1'b0;
      wl_tile <= '0;
      wl_row <= '0;
      wl_row_last <= N == 1;
      wl_opened <= 1'b0;
      tiles_in[0] <= '0;
      tiles_in[1] <= '0;
      bias_in <= '0;
      is_blk <= '0;
      is_blk1 <= DIM_W'(1);
      is_r <= '0;
      is_p <= '0;
      is_p1 <= DIM_W'(1);
      wb_gr <= 1'b0;
      wt_tg <= '0;
      wt_tg1 <= DIM_W'(1);
      wt_out <= '0;
      pend <= 1'b0;
      a_need <= '0;
      {a_n0, a_n1, w_n0, w_n1} <= 4'b1010;
      wl_tile1 <= DIM_W'(1);
      w_need <= '0;
      a_row <= '0;
      n_out <= '0;
      seed_mul <= '0;
      done_o <= 1'b0;
    end else begin
      done_o <= 1'b0;
      if (c_load3) begin
        automatic logic [DIM_W-1:0] r, c, d;
        {r, c, d} = {c_r, c_c, c_d};
        active <= 1'b1;
        rt <= r;
        ct <= c;
        dt <= d;
        np <= c_np;
        rt_m1 <= c_rt_m1;
        dt_m1 <= c_dt_m1;
        np_m1 <= c_np_m1;
        p_last <= c_p_last;  // is_p and is_r start at 0
        r_last <= c_r_last;
        p_dlast <= c_p_dlast;
        p_dt <= c_p_dt;
        res_q <= c_residual;
        bias_q <= c_bias || fmt_pkg::HAS_REQUANT_EPILOGUE;  // a requantizing build: every block's bias beat carries its requantize words
        cached <= c_cached;
        train_q <= c_train;
        act_q <= c_act;
        tier_q <= c_tier;
        seed_q <= c_seed;
        lane_q <= c_lane;
        pk_shift_q <= c_pack_shift;
        pk_map_q <= c_pack_map;
        pk_act_q <= c_pack_act;
        pk_lane_q <= c_pack_lane;
        wl_blk <= '0;
        blk_rem <= c;  // is_blk and wl_blk start at 0
        wl_rem <= c;
        wl_ahead <= '0;
        wl_bias_done <= 1'b0;
        wl_tile <= '0;
        wl_row <= '0;
        wl_row_last <= N == 1;
        wl_opened <= 1'b0;
        tiles_in[0] <= '0;
        tiles_in[1] <= '0;
        bias_in <= '0;
        is_blk <= '0;
        is_blk1 <= DIM_W'(1);
        is_r <= '0;
        is_p <= '0;
        is_p1 <= DIM_W'(1);
        wb_gr <= 1'b0;
        wt_tg <= '0;
        wt_tg1 <= DIM_W'(1);
        wt_out <= '0;
        pend <= 1'b0;
        a_need <= '0;
        {a_n0, a_n1, w_n0, w_n1} <= 4'b1010;
        wl_tile1 <= DIM_W'(1);
        w_need <= '0;
        a_row <= '0;
        n_out <= '0;
        seed_mul <= '0;
      end else if (active) begin
        // Loader: a block is loaded once its bias (if any) and, for a cached layer, its tiles are in.
        begin
          automatic logic last_row = wl_take_tile && wl_row_last;
          automatic logic [DIM_W-1:0] tiles_now = last_row ? wl_tile1 : wl_tile;
          if (wl_take_bias) begin
            for (int c = 0; c < N; c++) bias_buf[wl_blk[0]][c] <= BIAS_ROW ? (ACC_DATA_WIDTH'(w_data_q[c]) << BIAS_SHIFT) : w_bias_q[c];
            bias_in[wl_blk[0]] <= 1'b1;
          end
          if (last_row) tiles_in[wl_blk[0]] <= tiles_now;
          if (wl_put) wl_opened <= 1'b1;
          wt_out <= wt_out + (wt_grant ? TOW'(N) : '0) - TOW'(wl_take_tile);
          if (wl_step) begin
            wl_blk <= wl_blk + 1'b1;
            wl_rem <= wl_rem - 1'b1;
            wl_bias_done <= 1'b0;
            wb_gr <= 1'b0;
          end else begin
            if (wl_take_bias) wl_bias_done <= 1'b1;
            if (wb_grant) wb_gr <= 1'b1;
            else if (wl_take_bias) wb_gr <= 1'b0;
          end
          if (wl_step) begin
            wl_tile <= '0;
            wl_tile1 <= DIM_W'(1);
            wl_row <= '0;
            wl_row_last <= N == 1;
            wl_opened <= 1'b0;
            wt_tg <= '0;
            wt_tg1 <= DIM_W'(1);
          end else begin
            if (wt_grant) begin
              wt_tg  <= wt_tg1;
              wt_tg1 <= wt_tg1 + 1'b1;
            end
            if (wl_take_tile) begin
              wl_row <= last_row ? '0 : wl_row + 1'b1;
              wl_row_last <= (N == 1) || (int'(wl_row) == N - 2);
              wl_tile <= tiles_now;
              if (last_row) wl_tile1 <= wl_tile1 + 1'b1;
            end
          end
        end
        // Issuer: a grant opens a set; its rows count down; it starts with the last of them.
        if (s_grant) begin
          pend <= 1'b1;
          a_need <= RCW'(N);
          {a_n0, a_n1} <= {1'b0, N == 1};
          {w_n0, w_n1} <= {!g_need_w, g_need_w && (N == 1)};
          w_need <= g_need_w ? RCW'(N) : '0;
          a_row <= '0;
        end else begin
          if (p_start) pend <= 1'b0;
          if (a_take) begin
            a_need <= a_need - 1'b1;
            {a_n0, a_n1} <= {a_n1, a_need == RCW'(2)};
            a_row <= a_row + 1'b1;
          end
          if (w_set_row) begin
            w_need <= w_need - 1'b1;
            {w_n0, w_n1} <= {w_n1, w_need == RCW'(2)};
          end
        end
        if (start_q) seed_mul <= seed_mul + LFSR_WIDTH'(32'h85EBCA6B);  // the next start is at least a set's N rows away
        if (p_start) begin
          if (p_last) begin
            is_p <= '0;
            is_p1 <= DIM_W'(1);
            p_last <= np_m1 == '0;
            p_dlast <= dt_m1 == '0;
            p_dt <= dt == '0;
            if (r_last) begin
              is_r <= '0;
              r_last <= rt_m1 == '0;
              is_blk  <= is_blk1;
              is_blk1 <= is_blk1 + 1'b1;
              blk_rem <= blk_rem - 1'b1;
              // This half is free for block is_blk + 2 once its sets are broadcast.
              tiles_in[is_blk[0]] <= '0;
              bias_in[is_blk[0]] <= 1'b0;
            end else begin
              is_r <= is_r + 1'b1;
              r_last <= DIM_W'(is_r + 1'b1) == rt_m1;
            end
          end else begin
            is_p  <= is_p1;
            is_p1 <= is_p1 + 1'b1;
            p_last <= is_p1 == np_m1;
            p_dlast <= is_p1 == dt_m1;
            p_dt <= is_p1 == dt;
          end
        end
        n_out <= n_out + NOW'(signed'({1'b0, start_q}) - signed'({1'b0, p_complete_q}));  // one adder
        // wl_blk - is_blk after this edge's steps: both sums stand ready, the late block flags only pick one.
        unique case ({wl_step, is_next})
          2'b10:   wl_ahead <= wl_ahead_up;
          2'b01:   wl_ahead <= wl_ahead_dn;
          default: ;
        endcase
        if (!blk_lt_ct && n_out == '0 && !start_q) begin  // is_blk == ct
          active <= 1'b0;
          done_o <= 1'b1;
        end
      end
    end
  end

  // D-8: the requantize words carry no reset, so rstn_i is no hold enable on them; readers wait for bias_in, set by the same beat.
  always_ff @(posedge clk_i)
    if (wl_take_bias) begin
      scale_buf[wl_blk[0]] <= w_scale_q;
    end

  assign busy_o = active || c_load || c_load2 || c_load3;  // busy from the cycle after the load, before active sets
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) {c_load, c_load2, c_load3} <= '0;
    else {c_load, c_load2, c_load3} <= {cfg_load_i && !active, c_load && !active, c_load2 && !active && !c_load3};  // c_load3: never while active
  always_ff @(posedge clk_i)  // no reset: read only with c_load2
    if (c_load) {c_r, c_c, c_d} <= {tiles(c_m), tiles(c_n), tiles(c_kb)};
  always_ff @(posedge clk_i)  // no reset: read only with c_load3
    if (c_load2) begin
      c_np      <= c_d + DIM_W'(c_residual);
      c_rt_m1   <= c_r - 1'b1;
      c_dt_m1   <= c_d - 1'b1;
      c_np_m1   <= c_d + DIM_W'(c_residual) - 1'b1;
      c_p_last  <= (c_d + DIM_W'(c_residual)) == DIM_W'(1);
      c_r_last  <= c_r == DIM_W'(1);
      c_p_dlast <= c_d == DIM_W'(1);
      c_p_dt    <= c_d == '0;
      c_cached  <= (c_r > 1) && (c_d <= DIM_W'(HALF));
    end
  always_ff @(posedge clk_i)  // no reset: read only with c_load
    if (cfg_load_i) begin
      c_m          <= cfg_m_i;
      c_kb         <= cfg_kb_i;
      c_n          <= cfg_n_i;
      c_residual   <= cfg_residual_i;
      c_bias       <= cfg_bias_i;
      c_act        <= cfg_act_i;
      c_tier       <= cfg_tier_i;
      c_train      <= cfg_train_i;
      c_seed       <= cfg_seed_i;
      c_lane       <= cfg_lane_i;
      c_add        <= cfg_add_i;
      c_pack_shift <= cfg_pack_shift_i;
      c_pack_map   <= cfg_pack_map_i;
      c_pack_act   <= cfg_pack_act_i;
      c_pack_lane  <= cfg_pack_lane_i;
    end

`ifndef SYNTHESIS
  logic ap_q, ap_ok_q, wp_q, wp_ok_q;  // a row's put and whether its stream held a credit for it, registered: a host may drive its puts at the edge
  logic wgb_q, wgn_q;  // a bias row's weight credit and a set's or tile's, registered
  logic chk_bias_v;  // registered copy of the loader's bias write (active && wl_take_bias) where the bias rides the row
  logic chk_bias_h;
  logic [N-1:0][DATA_WIDTH-1:0] chk_bias_row;
  a_pack_shape: assert property (@(posedge clk_i) disable iff (!rstn_i)
                                 (cfg_load_i && !active && cfg_pack_shift_i != '0) |-> (cfg_n_i == DIM_W'(N) && cfg_kb_i == DIM_W'(N) && !cfg_residual_i))
    else $error("sienna_top: a packed layer is N columns and N deep, without a residual");
  a_sets_out_fit: assert property (@(posedge clk_i) disable iff (!rstn_i) n_out != '1)
    else $error("sienna_top: %0d sets in flight, the count's limit", n_out);
  a_one_north: assert property (@(posedge clk_i) disable iff (!rstn_i) !(p_wc_we && p_north_we))
    else $error("sienna_top: a cache fill and a set's B row on the north bus in one cycle");
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) {ap_q, ap_ok_q, wp_q, wp_ok_q} <= '0;
    else {ap_q, ap_ok_q, wp_q, wp_ok_q} <= {a_take, pend && a_need != '0, w_put_q,
                                            w_is_b || (cached ? (wl_bias_due ? wb_gr : wt_out != '0) : (wl_bias_due && wb_gr))};
  a_a_granted: assert property (@(posedge clk_i) disable iff (!rstn_i) ap_q |-> ap_ok_q)
    else $error("sienna_top: an A row arrived with no A row credit granted (no set granted, or its N rows already in)");
  a_w_granted: assert property (@(posedge clk_i) disable iff (!rstn_i) wp_q |-> wp_ok_q)
    else $error("sienna_top: a weight row arrived with no credit granted for the row the stream is at (bias, cache tile or a set's B row)");
  // The weight credit mux sends one grant: a bias row's must never come with a set's B rows or a tile's.
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) {wgb_q, wgn_q} <= '0;
    else {wgb_q, wgn_q} <= {wb_grant, (s_grant && g_need_w) || wt_grant};
  a_w_one_grant: assert property (@(posedge clk_i) disable iff (!rstn_i) !(wgb_q && wgn_q))
    else $error("sienna_top: a bias row's weight credit and a set's or tile's N in one cycle: the credit mux sent only N");
  // A float bias row word must land in bias_buf as the word followed by zeros, -0 and subnormals included.
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) chk_bias_v <= 1'b0;
    else chk_bias_v <= active && wl_take_bias && BIAS_ROW;
  always_ff @(posedge clk_i) begin  // no reset: read only with chk_bias_v
    chk_bias_h <= wl_blk[0];
    chk_bias_row <= w_data_q;
  end
  for (genvar c = 0; c < N; c++) begin : G_A_BIAS
    a_bias_widened: assert property (@(posedge clk_i) disable iff (!rstn_i)
                                     chk_bias_v |-> bias_buf[chk_bias_h][c] == (ACC_DATA_WIDTH'(chk_bias_row[c]) << (ACC_DATA_WIDTH - DATA_WIDTH)))
      else $error("sienna_top: bias column %0d holds %h, the row word %h widened is %h", c, bias_buf[chk_bias_h][c], chk_bias_row[c],
                  ACC_DATA_WIDTH'(chk_bias_row[c]) << (ACC_DATA_WIDTH - DATA_WIDTH));
  end
`endif

`ifndef SYNTHESIS
  // The counters stand for the compares they replaced: each flag equals its compare on every active cycle.
  a_blk_flags: assert property (@(posedge clk_i) disable iff (!rstn_i) active |->
      (blk_lt_ct == (is_blk < ct)) && (blk1_lt_ct == (is_blk1 < ct)) && (wl_lt_ct == (wl_blk < ct)) && (wl_le_blk == (wl_blk <= is_blk))
      && (wl_le_blk1 == (wl_blk <= is_blk1)) && (wl_eq_blk == (wl_blk == is_blk)) && (wl_eq_blk1 == (wl_blk == is_blk1))
      && ((blk_rem == '0) == (is_blk == ct)) && (wl_full == (wl_tile == dt)) && (wl_full1 == (wl_tile1 == dt)) && (p1_dt == (is_p1 == dt)) && (p_dt == (is_p == dt))
      && (d_is0 == (dt == '0)) && (d_is1 == (dt == DIM_W'(1))))
    else $error("sienna_sched: a_blk_flags: is_blk %0d wl_blk %0d ct %0d, but blk_rem %0d wl_rem %0d wl_ahead %0d", is_blk, wl_blk, ct, blk_rem,
                wl_rem, wl_ahead);
  a_need_flags: assert property (@(posedge clk_i) disable iff (!rstn_i) {a_n0, a_n1, w_n0, w_n1} == {a_need == 0, a_need == 1, w_need == 0, w_need == 1})
    else $error("sienna_sched: a_need_flags: %b for a_need %0d, w_need %0d", {a_n0, a_n1, w_n0, w_n1}, a_need, w_need);
  for (genvar k = 0; k < 4; k++) begin : G_GT_CHK  // a registered tile flag never says more than the counts do
    a_gt_q: assert property (@(posedge clk_i) disable iff (!rstn_i) active && gt_q[k] |-> tiles_in[gc_blk[k][0]] > gc_p[k])
      else $error("sienna_sched: a_gt_q: candidate %0d's tile %0d is not in", k, gc_p[k]);
  end
  a_wt_ok: assert property (@(posedge clk_i) disable iff (!rstn_i) active && wt_ok_q |-> (wt_tg < dt) && (int'(wt_out) <= N))
    else $error("sienna_sched: a_wt_ok: tile %0d of %0d, %0d rows out", wt_tg, dt, wt_out);
  a_wl_cached: assert property (@(posedge clk_i) disable iff (!rstn_i) (!cached || (wl_due_c == wl_bias_due && wl_may_c == wl_may)) &&
                                (!active || wl_row_last == (int'(wl_row) == N - 1)))
    else $error("sienna_sched: a_wl_cached: a cached layer's bias due %b, may %b or last row %b against %b, %b, row %0d", wl_due_c, wl_may_c,
                wl_row_last, wl_bias_due, wl_may, wl_row);
  a_step_idle: assert property (@(posedge clk_i) disable iff (!rstn_i) wl_step |-> !(w_put_q && !w_is_b))
    else $error("sienna_sched: a_step_idle: a bias or tile row arrived in the loader's step cycle");
  a_start_apart: assert property (@(posedge clk_i) disable iff (!rstn_i) start_q |-> !p_start)
    else $error("sienna_sched: a_start_apart: starts on consecutive cycles, the seed product is one behind");
  a_load_idle: assert property (@(posedge clk_i) disable iff (!rstn_i) c_load3 |-> !active)
    else $error("sienna_sched: a_load_idle: a configuration loaded while active");
  a_res_bus: assert property (@(posedge clk_i) disable iff (!rstn_i) (pend && is_res_pass) |-> wt_out == '0)
    else $error("sienna_sched: a_res_bus: %0d cache rows outstanding under a residual set", wt_out);
  a_tile1: assert property (@(posedge clk_i) disable iff (!rstn_i) wl_tile1 == DIM_W'(wl_tile + 1'b1))
    else $error("sienna_sched: a_tile1: %0d after wl_tile %0d", wl_tile1, wl_tile);
`endif
endmodule
