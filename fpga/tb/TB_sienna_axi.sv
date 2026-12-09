`timescale 1ns / 100ps
// TB_sienna's layer mode (MODE 1) through the AXI wrapper (sienna_axi_core): a drop-in for testbenches/top/TB_sienna.sv in the layer flows
// (make gemm, tflite, residual without --mid-reset), so the same Python checks judge sienna_top behind AXI as they judge it bare.
// Same module name, parameters, plusargs and log lines; the build swaps it in for TB_sienna.sv (fpga/tb/run_layer.sh).
//
// What changes is only the side of the wire: the layer file's configuration goes into the CFG registers over AXI-Lite, its rows go out as
// AXI4-Stream beats (A raw; W as the wrapper's ROWS / BIAS commands, an int8 block's bias row becoming a BIAS record of its epilogue words),
// the coefficient image is written through COEF_ADDR / COEF_DATA, and the results come back as one stream: in window order, or with
// SIENNA_LANE_BLOCKS (RTL with per-lane activation banks) each lane's block in turn, put back in window order as each set is written out.
//
// -DTB_AXI_INSTANCES=K (default 1): K wrapper instances share the layer, as the software will split it on the FPGA: instance i takes the
// column blocks b with b % K == i (its A and W segments, epilogues, and cfg_n), all run at once, and the results are merged back in
// the layer's order (column blocks outer, row tiles inner). The cycle count reported is the slowest instance's.
//
// Plusargs: +layer, +out, +tier, +coef, +between / +out_first, +coef_busy (through COEF_DATA), +axi_stim (the driver's packing, checked),
// +dump (int8; set numbers mapped back to the
// whole layer's), +out_stall_pct, +in_stall_pct as
// TB_sienna (layer). Refused: +mid_reset, +hold_wait, +hold_check (they reset sienna_top mid-stream, behind the wrapper), FAULT and
// LINK_STAGES other than 0, and packed layers with K > 1. +out_slots is ignored: the wrapper advertises its OUT_DEPTH (64) slots.
// Checks beyond TB_sienna's: no sticky STATUS error, OUT_SENT equals the beats taken, tlast on exactly the last beat (unpacked layers),
// row credits home, every lane slot credited back, and the wrapper's lane FIFOs empty.

import test_config_pkg::*;

`ifndef TB_AXI_INSTANCES
`define TB_AXI_INSTANCES 1
`endif

module TB_sienna #(
    parameter int MODE        = 1,
    parameter int LINK_STAGES = 0,
    parameter int FAULT       = 0,
    parameter int COPIES      = 2,
    parameter int COLLAPSE_K  = test_config_pkg::COLLAPSE_K
);
  localparam int K = `TB_AXI_INSTANCES;
  localparam int DATA_WIDTH = sienna_fmt_pkg::DATA_WIDTH, ACC_DATA_WIDTH = sienna_fmt_pkg::ACC_DATA_WIDTH;
  localparam int PACK_ENTRIES = 8, WC_TILES = 128;
  localparam int AXIS_W = N * DATA_WIDTH;
  localparam int WPB = AXIS_W / DATA_WIDTH;  // result words per beat
  localparam int STALL_CYCLES = 50_000;
  localparam int POLL = 64;  // cycles between STATUS reads while a layer runs
  `include "sienna_set_side.svh"
  `include "tb_side_pack.svh"
  localparam int SCALE_W = $bits(sienna_fmt_pkg::requant_scale_t);
  localparam int BIAS_BEATS = (N * ACC_DATA_WIDTH + N * SCALE_W + AXIS_W - 1) / AXIS_W;
  localparam int PMW = $clog2(PACK_ENTRIES);
  localparam int CFG_BITS = 3 * 16 + 1 + 1 + CONTROL_WIDTH + 2 + 1 + LFSR_WIDTH + ENTRY_BITS + ADD_BITS + 3 + (N / 2) * PMW
                            + (PACK_ENTRIES - 1) * CONTROL_WIDTH + (PACK_ENTRIES - 1) * ENTRY_BITS;
  localparam int CFG_WORDS = (CFG_BITS + 31) / 32;

  if (MODE != 1 || FAULT != 0 || LINK_STAGES != 0 || COLLAPSE_K != 1) begin : G_UNSUPPORTED
    $fatal(1, "TB_sienna (AXI): only the layer mode (MODE 1) with FAULT 0, LINK_STAGES 0 and COLLAPSE_K 1, not %0d, %0d, %0d, %0d", MODE, FAULT,
           LINK_STAGES, COLLAPSE_K);
  end

  logic clk_i = 0, rstn_i = 0;
  always #5 clk_i = ~clk_i;
  longint cycle = 0;
  always_ff @(posedge clk_i) cycle <= cycle + 1;

  // ── K wrapper instances and their bus signals ──
  logic [11:0] awaddr[K], araddr[K];
  logic awvalid[K], wvalid[K], bready[K], arvalid[K], rready[K];
  logic awready[K], wready[K], bvalid[K], arready[K], rvalid[K];
  logic [31:0] wdata[K], rdata[K];
  logic [AXIS_W-1:0] a_tdata[K], w_tdata[K], o_tdata[K];
  logic a_tvalid[K], a_tready[K], w_tvalid[K], w_tready[K], o_tvalid[K], o_tready[K], o_tlast[K];
  logic irq[K];
  int in_stall_pct = 0, out_stall_pct = 0;
  bit streaming[K];

  event cc_go;  // the coefficient-image check, run on every instance's lanes against cc_file
  string cc_file, cc_where;
  integer dump_fd = 0;
  bit sd_restart = 0;  // +between: a cycle's pulse before the second run, whose sets the dump numbers from 0 again (TB_sienna's restream)
  int dump_rt = 0, dump_np = 0;
  int coef_wr_n[K], coef_ref_n[K];  // coefficient writes reaching each instance's sienna_top, and those it refused
  longint t_first_wr = 0;  // the cycle of a load's first COEF_DATA write  // the stage dump's set mapping: row tiles and passes per output tile
  logic [AXIS_W-1:0] a_q[K][$], w_q[K][$];  // each instance's beats still to send
  logic [DATA_WIDTH-1:0] res_w[K][$];  // its result words, in the core's stream order
  int a_taken[K], w_taken[K], o_beats[K], o_lasts[K], o_last_at[K], bias_puts[K], w_rows_put[K];

  for (genvar g = 0; g < K; g++) begin : G_I
    sienna_axi_core #(.N(N), .TILE_SIZE(TILE_SIZE), .NUM_LANES(NUM_LANES), .WC_TILES(WC_TILES), .AXIS_W(AXIS_W)) ax (
        .aclk(clk_i), .aresetn(rstn_i),
        .s_axi_ctrl_awaddr(awaddr[g]), .s_axi_ctrl_awvalid(awvalid[g]), .s_axi_ctrl_awready(awready[g]),
        .s_axi_ctrl_wdata(wdata[g]), .s_axi_ctrl_wstrb(4'hF), .s_axi_ctrl_wvalid(wvalid[g]), .s_axi_ctrl_wready(wready[g]),
        .s_axi_ctrl_bresp(), .s_axi_ctrl_bvalid(bvalid[g]), .s_axi_ctrl_bready(bready[g]),
        .s_axi_ctrl_araddr(araddr[g]), .s_axi_ctrl_arvalid(arvalid[g]), .s_axi_ctrl_arready(arready[g]),
        .s_axi_ctrl_rdata(rdata[g]), .s_axi_ctrl_rresp(), .s_axi_ctrl_rvalid(rvalid[g]), .s_axi_ctrl_rready(rready[g]),
        .s_axis_a_tdata(a_tdata[g]), .s_axis_a_tvalid(a_tvalid[g]), .s_axis_a_tready(a_tready[g]), .s_axis_a_tlast(1'b0),
        .s_axis_w_tdata(w_tdata[g]), .s_axis_w_tvalid(w_tvalid[g]), .s_axis_w_tready(w_tready[g]), .s_axis_w_tlast(1'b0),
        .m_axis_out_tdata(o_tdata[g]), .m_axis_out_tvalid(o_tvalid[g]), .m_axis_out_tready(o_tready[g]), .m_axis_out_tlast(o_tlast[g]),
        .m_axis_out_tkeep(), .irq(irq[g])
    );

    // Streams: a handshake is sampled at the edge (the values before it), the next beat driven at the falling edge; tvalid holds until taken.
    bit a_hs, w_hs, o_hs;
    always @(posedge clk_i) begin
      a_hs = a_tvalid[g] && a_tready[g];
      w_hs = w_tvalid[g] && w_tready[g];
      o_hs = o_tvalid[g] && o_tready[g];
      if (o_hs) begin
        for (int i = 0; i < WPB; i++) res_w[g].push_back(o_tdata[g][i*DATA_WIDTH +: DATA_WIDTH]);
        if (o_tlast[g]) begin
          o_lasts[g]++;
          o_last_at[g] = o_beats[g];
        end
        o_beats[g]++;
      end
      if (rstn_i && ax.coef_wr) begin
        coef_wr_n[g]++;
        if (!ax.coef_ready) coef_ref_n[g]++;
      end
      if (rstn_i && ax.w_take) begin
        if (ax.w_st == 2'd3) bias_puts[g]++;  // W_BIAS
        w_rows_put[g]++;
      end
    end
    always @(negedge clk_i) begin
      if (!rstn_i) begin
        a_tvalid[g] = 0;
        w_tvalid[g] = 0;
        o_tready[g] = 0;
      end else begin
        if (a_hs) begin
          void'(a_q[g].pop_front());
          a_taken[g]++;
          a_tvalid[g] = 0;
          a_hs = 0;
        end
        if (w_hs) begin
          void'(w_q[g].pop_front());
          w_taken[g]++;
          w_tvalid[g] = 0;
          w_hs = 0;
        end
        if (streaming[g] && !a_tvalid[g] && a_q[g].size() != 0 && !(in_stall_pct > 0 && $urandom_range(99) < in_stall_pct)) begin
          a_tvalid[g] = 1;
          a_tdata[g] = a_q[g][0];
        end
        if (streaming[g] && !w_tvalid[g] && w_q[g].size() != 0 && !(in_stall_pct > 0 && $urandom_range(99) < in_stall_pct)) begin
          w_tvalid[g] = 1;
          w_tdata[g] = w_q[g][0];
        end
        o_tready[g] = !(out_stall_pct > 0 && $urandom_range(99) < out_stall_pct);
      end
    end

    // The coefficient-image check on this instance's lanes, run when the bench raises cc_go.
`define TB_CC_LANES NUM_LANES
`define TB_CC_MEM(i) ax.dut.G_LAYER.pipe.backend_lanes[i].gpnae.COEF
    `include "tb_coef_check.svh"
`undef TB_CC_LANES
`undef TB_CC_MEM
    always @(cc_go) begin
      cc_image(cc_file);
      cc_check(cc_where);
    end

    // Home after a layer: no row credit held, every lane slot credited back, the lane FIFOs and the output register empty.
    logic [NUM_LANES-1:0] lane_home;
    for (genvar l = 0; l < NUM_LANES; l++) begin : G_HOME
      assign lane_home[l] = ax.G_LANE[l].owed == 0 && !ax.G_LANE[l].cr && !ax.lane_ne[l];
    end
    wire home = ax.a_cc.cnt == 0 && ax.w_cc.cnt == 0 && lane_home == '1 && !o_tvalid[g];
    wire drained = ax.dut.G_LAYER.pipe.drained;
    wire hm_any = sienna_fmt_pkg::HAS_RESIDUAL_ADD ? ax.dut.G_LAYER.pipe.hm_any : 1'b0;

    // int8 per-stage dump, TB_sienna's, with each set's number mapped back to the whole layer's (instance g ran blocks g, g+K, ...).
    localparam int PER_LANE = N * N / NUM_LANES;
    // sienna_top's set ids are ID_W = clog2(its SETS_IN_FLIGHT + 1) bits, from its own derived default here (the wrapper does not pass the
    // package's SETS_IN_FLIGHT, which TB_sienna does): the dump's fields are wide enough for any of them and take each id zero-extended.
    localparam int TR_IDS = 256;
    localparam int SDW = $clog2(TR_IDS);
    function automatic int tr_elem(input int k, input int i, input bit pk);
      return pk ? ((k / N) * PER_LANE + i) * N + (k % N) : k * PER_LANE + i;
    endfunction
    function automatic int k_global(input int k);  // a set's number in this instance's issue order -> the layer's
      automatic int per_blk = dump_rt * dump_np;
      return (per_blk == 0) ? k : (g + K * (k / per_blk)) * per_blk + k % per_blk;
    endfunction
    logic sd_rst = 1'b1, sd_hacc = 1'b0, sd_gacc = 1'b0, sd_rd = 1'b0, sd_ghold = 1'b0, sd_gpack = 1'b0, sd_hwr = 1'b0, sd_fv = 1'b0;
    logic sd_fadd = 1'b0, sd_ain = 1'b0;
    logic [SDW-1:0] sd_hid = '0, sd_gnid = '0, sd_gsid = '0;
    logic [NUM_LANES-1:0][7:0] sd_hd = '0, sd_fd = '0, sd_q1 = '0, sd_q2 = '0;
    if (sienna_fmt_pkg::HAS_REQUANT_EPILOGUE) begin : G_DUMP
      always_ff @(posedge clk_i) begin
        sd_rst <= !rstn_i || sd_restart;
        {sd_hacc, sd_gacc, sd_rd, sd_ghold, sd_gpack, sd_hwr, sd_fv, sd_fadd, sd_ain} <=
            {ax.dut.G_LAYER.pipe.host_accept, ax.dut.G_LAYER.pipe.g_accept, ax.dut.G_LAYER.pipe.wide_rd_valid, ax.dut.G_LAYER.pipe.g_hold,
             ax.dut.G_LAYER.pipe.g_pack, ax.dut.G_LAYER.pipe.hold_wr_s, ax.dut.G_LAYER.pipe.fill_v, ax.dut.G_LAYER.pipe.fill_add,
             ax.dut.G_LAYER.pipe.add_in_s};
        sd_hid <= SDW'(ax.dut.G_LAYER.pipe.host_next_id);  // one at a time: a concatenation of ids narrower than SDW slid them into each other
        sd_gnid <= SDW'(ax.dut.G_LAYER.pipe.g_next_id);
        sd_gsid <= SDW'(ax.dut.G_LAYER.pipe.g_set_id);
        for (int k = 0; k < NUM_LANES; k++) sd_fd[k] <= ax.dut.G_LAYER.pipe.fill_d[k][7:0];
        {sd_hd, sd_q1, sd_q2} <= {ax.dut.G_LAYER.pipe.hold_d_s, ax.dut.G_LAYER.pipe.add_q1_s, ax.dut.G_LAYER.pipe.add_q2_s};
      end
      initial if ($bits(ax.dut.G_LAYER.pipe.host_next_id) > SDW)
        $fatal(1, "TB_sienna (AXI): sienna_top's set id is %0d bits, wider than the stage dump's %0d", $bits(ax.dut.G_LAYER.pipe.host_next_id), SDW);
      initial begin : stage_dump
        int tr_k[TR_IDS];
        int beat[TR_IDS];
        int put_seq;
        logic [SDW-1:0] q_id[$], h_id[$];
        int q_i[$], h_i[$];
        bit q_pk[$];
        logic [NUM_LANES-1:0][7:0] a_q1[$], a_q2[$];
        put_seq = 0;
        forever begin
          @(negedge clk_i);
          if (sd_rst) begin
            put_seq = 0;
            q_id.delete();
            q_i.delete();
            q_pk.delete();
            h_id.delete();
            h_i.delete();
            a_q1.delete();
            a_q2.delete();
          end else if (dump_fd != 0) begin
            if (sd_hacc) tr_k[int'(sd_hid)] = k_global(put_seq++);
            if (sd_gacc) beat[int'(sd_gnid)] = 0;
            if (sd_rd) begin
              if (!sd_ghold) begin
                q_id.push_back(sd_gsid);
                q_i.push_back(beat[int'(sd_gsid)]);
                q_pk.push_back(sd_gpack);
              end else begin
                h_id.push_back(sd_gsid);
                h_i.push_back(beat[int'(sd_gsid)]);
              end
              beat[int'(sd_gsid)]++;
            end
            if (sd_hwr) begin
              if (h_id.size() == 0) $display("[FAIL] stage dump: a hold_mem write with no hold beat in the requantize pipeline");
              else begin
                automatic logic [SDW-1:0] id = h_id.pop_front();
                automatic int i = h_i.pop_front();
                for (int k = 0; k < NUM_LANES; k++) $fdisplay(dump_fd, "R %0d %0d %0d", tr_k[id], tr_elem(k, i, 1'b0), $signed(sd_hd[k]));
              end
            end
            if (sd_fv) begin
              if (q_id.size() == 0) $display("[FAIL] stage dump: a fill beat no requantize or add_lanes beat accounts for");
              else begin
                automatic logic [SDW-1:0] id = q_id.pop_front();
                automatic int i = q_i.pop_front();
                automatic bit pk = q_pk.pop_front();
                if (sd_fadd && a_q1.size() == 0) $display("[FAIL] stage dump: an add_lanes fill with no add beat before it");
                else if (sd_fadd) begin
                  automatic logic [NUM_LANES-1:0][7:0] q1 = a_q1.pop_front(), q2 = a_q2.pop_front();
                  for (int k = 0; k < NUM_LANES; k++)
                    $fdisplay(dump_fd, "Q %0d %0d %0d %0d %0d", tr_k[id], tr_elem(k, i, pk), $signed(q1[k]), $signed(q2[k]), $signed(sd_fd[k]));
                end
                for (int k = 0; k < NUM_LANES; k++) $fdisplay(dump_fd, "X %0d %0d %0d", tr_k[id], tr_elem(k, i, pk), $signed(sd_fd[k]));
              end
            end
            if (sd_ain) begin
              a_q1.push_back(sd_q1);
              a_q2.push_back(sd_q2);
            end
          end
        end
      end
    end
  end

  task automatic coef_check_all(input string f, input string where);
    cc_file = f;
    cc_where = where;
    ->cc_go;
    #1;
  endtask

  // Per-instance status, indexed at run time.
  logic [K-1:0] home_v, drained_v, hm_v;
  int cc_checks_v[K], cc_bad_v[K];
  for (genvar g = 0; g < K; g++) begin : G_STAT
    assign home_v[g] = G_I[g].home;
    assign drained_v[g] = G_I[g].drained;
    assign hm_v[g] = G_I[g].hm_any;
    assign cc_checks_v[g] = G_I[g].cc_checks;
    assign cc_bad_v[g] = G_I[g].cc_bad;
  end
  function automatic bit G_I_home(input int i);    return home_v[i];    endfunction
  function automatic bit G_I_drained(input int i); return drained_v[i]; endfunction
  function automatic bit G_I_hm(input int i);      return hm_v[i];      endfunction
  function automatic int G_I_cc_checks(input int i); return cc_checks_v[i]; endfunction
  function automatic int G_I_cc_bad(input int i);    return cc_bad_v[i];    endfunction

  // ── AXI-Lite master, one transaction at a time per instance ──
  task automatic axil_write(input int i, input int a, input logic [31:0] d);
    bit aw, wd;
    aw = 0;
    wd = 0;
    @(negedge clk_i);
    awaddr[i] = 12'(a);
    awvalid[i] = 1;
    wdata[i] = d;
    wvalid[i] = 1;
    bready[i] = 1;
    while (!(aw && wd)) begin
      @(posedge clk_i);
      if (awvalid[i] && awready[i]) aw = 1;
      if (wvalid[i] && wready[i]) wd = 1;
      @(negedge clk_i);
      if (aw) awvalid[i] = 0;
      if (wd) wvalid[i] = 0;
    end
    do @(posedge clk_i); while (!bvalid[i]);
    @(negedge clk_i) bready[i] = 0;
  endtask
  task automatic axil_read(input int i, input int a, output logic [31:0] d);
    @(negedge clk_i);
    araddr[i] = 12'(a);
    arvalid[i] = 1;
    rready[i] = 1;
    do @(posedge clk_i); while (!arready[i]);
    @(negedge clk_i) arvalid[i] = 0;
    do @(posedge clk_i); while (!rvalid[i]);
    d = rdata[i];
    @(negedge clk_i) rready[i] = 0;
  endtask

  localparam int R_CTRL = 'h00, R_STATUS = 'h04, R_CYCLES = 'h08, R_OUT_BEATS = 'h0C, R_OUT_SENT = 'h10, R_COEF_ADDR = 'h14, R_COEF_DATA = 'h18;
  localparam int R_SETS = 'h1C, R_INFO0 = 'h20, R_INFO1 = 'h24, R_INFO2 = 'h28, R_VERSION = 'h2C, R_CFG = 'h100;

  // +coef: every write once COEF_READY, through COEF_ADDR (only when the address does not follow on) and COEF_DATA, on every instance.
  task automatic coef_load_file(input string cf);
    integer fc;
    int nw;
    logic [11:0] a;
    logic [31:0] d, st;
    for (int i = 0; i < K; i++) begin
      int next;
      next = -1;
      nw = 0;
      fc = $fopen(cf, "r");
      if (fc == 0) $fatal(1, "TB_sienna (AXI): cannot open %s", cf);
      while ($fscanf(fc, "%h %h", a, d) == 2) begin
        do axil_read(i, R_STATUS, st); while (!st[2]);
        if (int'(a[8:0]) != next) axil_write(i, R_COEF_ADDR, 32'(a[8:0]));
        if (i == 0 && nw == 0) t_first_wr = cycle;
        axil_write(i, R_COEF_DATA, d);
        next = int'(a[8:0]) + 1;
        nw++;
      end
      $fclose(fc);
      axil_read(i, R_STATUS, st);
      if (st[3]) $display("[FAIL] instance %0d refused a coefficient write of %s (STATUS %h)", i, cf, st);
    end
    $display("[LAYER] coef: %0d load-path writes from %s, to %0d instance(s)", nw, cf, K);
    repeat (4) @(posedge clk_i);
    coef_check_all({cf, ".img"}, {"load ", cf});
  endtask


  // ── The layer file, read once ──
  string layer_f, out_f, coef_f, dump_f, between_f, first_f, busy_f, img_now;
  int m, kb, n, res, bias, act, train, seed, pk, na, nw, tier, ne, rt, ct, np_, failed;
  int qzp, qmin, qmax, qmx, qshx, qmout, qshout, qzout, azp2, ash, azpo, aamin, aamax;
  longint am1, am2;
  logic [DATA_WIDTH-1:0] a_rows[$], w_rows[$];
  logic [31:0] ep[$];
  logic [2:0] pk_shift;
  logic [N/2-1:0][PMW-1:0] pk_map;
  logic [PACK_ENTRIES-1:1][CONTROL_WIDTH-1:0] pk_act;
  logic [PACK_ENTRIES-1:1][TB_ENTRY_W-1:0] pk_raw;
  int blocks[K][$];  // each instance's column blocks
  int between, busy_load, busy_n, busy_tries, busy_refused;
  logic [8:0] busy_a[8];
  logic [31:0] busy_d[8];

  task automatic read_layer();
    string kind;
    integer fin, rc;
    logic [DATA_WIDTH-1:0] v;
    logic [31:0] w32;
    fin = $fopen(layer_f, "r");
    if (fin == 0) $fatal(1, "TB_sienna (AXI): cannot open %s", layer_f);
    rc = $fscanf(fin, "%s %d %d %d %d %d %d %d %d %d %d %d", kind, m, kb, n, res, bias, act, train, seed, na, nw, pk);
    if (rc != 12 || kind != "L") $fatal(1, "TB_sienna (AXI): %s is not a layer file", layer_f);
    {qzp, qmin, qmax, qmx, qshx, qmout, qshout, qzout} = '0;
    if (sienna_fmt_pkg::HAS_REQUANT_EPILOGUE) begin
      rc = $fscanf(fin, "%s %d %d %d %d %d %d %d %d", kind, qzp, qmin, qmax, qmx, qshx, qmout, qshout, qzout);
      if (rc != 9 || kind != "Q") $fatal(1, "TB_sienna (AXI): %s: an int8 layer file needs its Q line", layer_f);
    end
    {azp2, am1, am2, ash, azpo, aamin, aamax} = '0;
    if (sienna_fmt_pkg::HAS_RESIDUAL_ADD && res != 0) begin
      rc = $fscanf(fin, "%s %d %d %d %d %d %d %d", kind, azp2, am1, am2, ash, azpo, aamin, aamax);
      if (rc != 8 || kind != "A") $fatal(1, "TB_sienna (AXI): %s: an int8 residual layer file needs its A line", layer_f);
    end
    pk_shift = '0;
    pk_map = '0;
    pk_act = '0;
    pk_raw = '0;
    if (pk) begin
      int sh, mv, ev[9];
      if (K > 1) $fatal(1, "TB_sienna (AXI): a packed layer is not split over %0d instances", K);
      rc = $fscanf(fin, "%s %d", kind, sh);
      if (rc != 2 || kind != "P") $fatal(1, "TB_sienna (AXI): %s: a packed layer needs its P line", layer_f);
      pk_shift = 3'(sh);
      for (int c = 0; c < N / 2; c++) begin
        rc = $fscanf(fin, "%d", mv);
        pk_map[c] = PMW'(mv);
      end
      for (int e = 1; e < PACK_ENTRIES; e++) begin
        rc = $fscanf(fin, "%s %d %d %d %d %d %d %d %d %d", kind, ev[0], ev[1], ev[2], ev[3], ev[4], ev[5], ev[6], ev[7], ev[8]);
        if (rc != 10 || kind != "E") $fatal(1, "TB_sienna (AXI): %s: entry %0d needs its E line", layer_f, e);
        pk_act[e] = CONTROL_WIDTH'(ev[0]);
        pk_raw[e] = tb_entry(8'(ev[1]), 8'(ev[2]), 8'(ev[3]), 16'(ev[4]), 5'(ev[5]), 24'(ev[6]), 6'(ev[7]), 8'(ev[8]));
      end
    end
    for (int i = 0; i < (na + nw) * N; i++) begin
      rc = $fscanf(fin, "%h", v);
      if (i < na * N) a_rows.push_back(v);
      else w_rows.push_back(v);
    end
    rt = (m + N - 1) / N;
    ct = (n + N - 1) / N;
    ne = sienna_fmt_pkg::HAS_REQUANT_EPILOGUE ? ct : 0;
    for (int i = 0; i < ne * 3 * N; i++) begin
      rc = $fscanf(fin, "%h", w32);
      ep.push_back(w32);
    end
    $fclose(fin);
    if (na % ct != 0 || nw % ct != 0) $fatal(1, "TB_sienna (AXI): %0d A and %0d W rows do not split evenly over %0d column blocks", na, nw, ct);
    np_ = (kb + N - 1) / N + res;
    for (int b = 0; b < ct; b++) blocks[b % K].push_back(b);
  endtask

  // Instance i's streams for one pass: its blocks' A segments, and its W segments as the wrapper's commands (int8: each block's first W row
  // is its bias row, sent as a BIAS record of the block's epilogue words).
  task automatic fill_streams(input int i);
    automatic int ar = na / ct, wr = nw / ct;
    a_q[i].delete();
    w_q[i].delete();
    for (int j = 0; j < blocks[i].size(); j++) begin
      automatic int b = blocks[i][j];
      logic [AXIS_W-1:0] beat;
      logic [BIAS_BEATS*AXIS_W-1:0] rec;
      for (int r = 0; r < ar; r++) begin
        for (int c = 0; c < N; c++) beat[c*DATA_WIDTH +: DATA_WIDTH] = a_rows[((b * ar) + r) * N + c];
        a_q[i].push_back(beat);
      end
      if (sienna_fmt_pkg::HAS_REQUANT_EPILOGUE) begin
        rec = '0;
        for (int c = 0; c < N; c++) begin
          rec[c*ACC_DATA_WIDTH +: ACC_DATA_WIDTH] = ACC_DATA_WIDTH'(ep[(3*b)*N+c]);
          if (ep[(3*b+1)*N+c][31:24] != 0 || ep[(3*b+2)*N+c][31:6] != 0)
            $fatal(1, "TB_sienna (AXI): channel %0d's requantize words %h %h are too wide", c, ep[(3*b+1)*N+c], ep[(3*b+2)*N+c]);
          rec[N*ACC_DATA_WIDTH + c*SCALE_W +: SCALE_W] = SCALE_W'({ep[(3*b+1)*N+c][23:0], ep[(3*b+2)*N+c][5:0]});
        end
        w_q[i].push_back(AXIS_W'({2'd1, 30'd0}));
        for (int k = 0; k < BIAS_BEATS; k++) w_q[i].push_back(rec[k*AXIS_W +: AXIS_W]);
        if (wr > 1) w_q[i].push_back(AXIS_W'({2'd0, 30'(wr - 1)}));
        for (int r = 1; r < wr; r++) begin
          for (int c = 0; c < N; c++) beat[c*DATA_WIDTH +: DATA_WIDTH] = w_rows[((b * wr) + r) * N + c];
          w_q[i].push_back(beat);
        end
      end else begin
        w_q[i].push_back(AXIS_W'({2'd0, 30'(wr)}));
        for (int r = 0; r < wr; r++) begin
          for (int c = 0; c < N; c++) beat[c*DATA_WIDTH +: DATA_WIDTH] = w_rows[((b * wr) + r) * N + c];
          w_q[i].push_back(beat);
        end
      end
    end
  endtask

  // +axi_stim=<base>: the PYNQ driver's packing of the same layer (sw/sienna_pynq.py StimLayer, <base>.<i>: a C line of CFG words, an O
  // line of result beats, then A and W lines of beats, hex, most significant digit first) must equal this bench's, word for word.
  string stim_base = "";
  int stim_checked = 0;
  task automatic stim_check(input int i, input logic [CFG_WORDS*32-1:0] cv, input int out_beats);
    integer fh;
    string f, kind;
    int bad, na_, nw_, ob, rc;
    logic [31:0] w32;
    logic [AXIS_W-1:0] beat;
    if (stim_base == "") return;
    f = $sformatf("%s.%0d", stim_base, i);
    fh = $fopen(f, "r");
    if (fh == 0) $fatal(1, "TB_sienna (AXI): cannot open %s", f);
    bad = 0;
    na_ = 0;
    nw_ = 0;
    rc = $fscanf(fh, "%s", kind);
    if (kind != "C") $fatal(1, "TB_sienna (AXI): %s does not start with its C line", f);
    for (int w = 0; w < CFG_WORDS; w++) begin
      rc = $fscanf(fh, "%h", w32);
      if (w32 !== cv[w*32 +: 32]) begin
        if (bad < 10) $display("[FAIL] stim %s: CFG word %0d is %h, the bench packs %h", f, w, w32, cv[w*32 +: 32]);
        bad++;
      end
    end
    rc = $fscanf(fh, "%s %d", kind, ob);
    if (kind != "O" || ob != out_beats) begin
      $display("[FAIL] stim %s: %0d result beats, the bench expects %0d", f, ob, out_beats);
      bad++;
    end
    while ($fscanf(fh, "%s %h", kind, beat) == 2) begin
      if (kind == "A") begin
        if (na_ >= a_q[i].size() || beat !== a_q[i][na_]) begin
          if (bad < 10) $display("[FAIL] stim %s: A beat %0d is %h, the bench sends %h", f, na_, beat, na_ < a_q[i].size() ? a_q[i][na_] : 'x);
          bad++;
        end
        na_++;
      end else if (kind == "W") begin
        if (nw_ >= w_q[i].size() || beat !== w_q[i][nw_]) begin
          if (bad < 10) $display("[FAIL] stim %s: W beat %0d is %h, the bench sends %h", f, nw_, beat, nw_ < w_q[i].size() ? w_q[i][nw_] : 'x);
          bad++;
        end
        nw_++;
      end
    end
    $fclose(fh);
    if (na_ != a_q[i].size() || nw_ != w_q[i].size()) begin
      $display("[FAIL] stim %s: %0d A and %0d W beats, the bench sends %0d and %0d", f, na_, nw_, a_q[i].size(), w_q[i].size());
      bad++;
    end
    if (bad != 0) failed++;
    else $display("[AXI] stim %s: %0d CFG words, %0d result beats, %0d A and %0d W beats: the driver's packing is the bench's", f, CFG_WORDS,
                  out_beats, na_, nw_);
    stim_checked++;
  endtask

  // Instance i's configuration: the layer's, with cfg_n its blocks' columns.
  task automatic configure(input int i);
    logic [CFG_WORDS*32-1:0] cv;
    logic [31:0] rv;
    int nb, cn;
    tb_add_words_t addw;
    nb = blocks[i].size();
    cn = (blocks[i][nb-1] == ct - 1) ? (nb - 1) * N + (n - (ct - 1) * N) : nb * N;
    addw = '{zp1: 8'(qzp), zp2: 8'(azp2), m1: 32'(am1), m2: 32'(am2), shift: 6'(ash), zpo: 8'(azpo), amin: 8'(aamin), amax: 8'(aamax)};
    cv = '0;
    cv[CFG_BITS-1:0] = {sienna_fmt_pkg::HAS_REQUANT_EPILOGUE ? ((PACK_ENTRIES - 1) * ENTRY_BITS)'(pk_raw) : ((PACK_ENTRIES - 1) * ENTRY_BITS)'(0),
                        pk_act, pk_map, pk_shift, tb_side_add(addw),
                        tb_lane_entry(tb_entry(8'(qzp), 8'(qmin), 8'(qmax), 16'(qmx), 5'(qshx), 24'(qmout), 6'(qshout), 8'(qzout))),
                        LFSR_WIDTH'(seed), train[0], 2'(tier), CONTROL_WIDTH'(act), bias[0], res[0], 16'(cn), 16'(kb), 16'(m)};
    stim_check(i, cv, pk ? 0 : nb * rt * N * N / WPB);
    for (int w = 0; w < CFG_WORDS; w++) axil_write(i, R_CFG + 4 * w, cv[w*32 +: 32]);
    for (int w = 0; w < CFG_WORDS; w++) begin
      axil_read(i, R_CFG + 4 * w, rv);
      if (rv !== cv[w*32 +: 32]) $fatal(1, "TB_sienna (AXI): instance %0d CFG word %0d reads %h, wrote %h", i, w, rv, cv[w*32 +: 32]);
    end
    axil_write(i, R_OUT_BEATS, pk ? 0 : nb * rt * N * N / WPB);
  endtask

  // One pass of the layer on every instance at once; its results to path. busy: +coef_busy's writes from 40 cycles in, which must be refused.
  task automatic run_pass(input string path, input bit busy, output int sets_all, output int outs_all, output int cyc_max, output int ap,
                          output int wp, output int bp, output longint t_done);
    int cyc[K], sets[K], osp, wr0[K], ref0[K];
    logic [31:0] st, rv;
    integer fout;
    for (int i = 0; i < K; i++) begin
      {a_taken[i], w_taken[i], o_beats[i], o_lasts[i], bias_puts[i], w_rows_put[i], cyc[i], sets[i]} = '0;
      o_last_at[i] = -1;
      res_w[i].delete();
      if (blocks[i].size() == 0) continue;
      fill_streams(i);
      configure(i);
    end
    for (int i = 0; i < K; i++)
      if (blocks[i].size() != 0) begin
        axil_write(i, R_CTRL, 32'h3);  // clear the sticky bits and start
        streaming[i] = 1;
      end
    for (int i = 0; i < K; i++) begin
      fork
        automatic int ii = i;
        begin
          int idle, last;
          logic [31:0] sti;
          longint t0;
          idle = 0;
          last = -1;
          t0 = cycle;
          if (blocks[ii].size() != 0) begin
            if (busy) begin  // the interlock must refuse every write while the layer runs
              wr0[ii] = coef_wr_n[ii];
              ref0[ii] = coef_ref_n[ii];
              while (cycle - t0 < 40) @(posedge clk_i);
              for (int k = 0; k < busy_n; k++) begin
                axil_write(ii, R_COEF_ADDR, 32'(busy_a[k]));
                axil_write(ii, R_COEF_DATA, busy_d[k]);
              end
              repeat (2) @(posedge clk_i);
            end
            do begin
              repeat (POLL) @(posedge clk_i);
              axil_read(ii, R_STATUS, sti);
              idle = (a_taken[ii] + w_taken[ii] + o_beats[ii] == last) ? idle + POLL : 0;
              last = a_taken[ii] + w_taken[ii] + o_beats[ii];
              if (idle > STALL_CYCLES)
                $fatal(1, "TB_sienna (AXI): instance %0d: nothing moved for %0d cycles: %0d A beats, %0d W beats, %0d result beats, STATUS %h", ii,
                       idle, a_taken[ii], w_taken[ii], o_beats[ii], sti);
            end while (!sti[1]);
          end
        end
      join_none
    end
    wait fork;
    t_done = cycle;

    // The streams' tails, then the checks of each instance.
    osp = out_stall_pct;
    out_stall_pct = 0;
    for (int i = 0; i < K; i++) begin
      for (int w = 0; w < 400 && !(G_I_home(i) && G_I_drained(i)); w++) @(posedge clk_i);
      streaming[i] = 0;
      if (blocks[i].size() == 0) continue;
      axil_read(i, R_STATUS, st);
      axil_read(i, R_CYCLES, rv);
      cyc[i] = int'(rv);
      axil_read(i, R_SETS, rv);
      sets[i] = int'(rv);
      axil_read(i, R_OUT_SENT, rv);
      if (st[5:4] != 0 || (st[3] && !busy)) begin
        failed++;
        $display("[FAIL] instance %0d: sticky STATUS errors %b (coef refused, start refused, bad W command)", i, st[5:3]);
      end
      if (busy) begin
        busy_tries += coef_wr_n[i] - wr0[i];
        busy_refused += coef_ref_n[i] - ref0[i];
      end
      if (int'(rv) != o_beats[i]) begin
        failed++;
        $display("[FAIL] instance %0d: OUT_SENT %0d, %0d beats taken", i, rv, o_beats[i]);
      end
      if (!G_I_home(i)) begin
        failed++;
        $display("[FAIL] instance %0d not home after the layer: row credits or lane slots outstanding, or results left in the wrapper", i);
      end
      if (!G_I_drained(i)) begin
        failed++;
        $display("[FAIL] instance %0d: sienna_top never drained after the layer's last set", i);
      end
      if (G_I_hm(i)) begin
        failed++;
        $display("[FAIL] instance %0d: hold_mem still holds unread hold beats after the layer's last set", i);
      end
      if (a_q[i].size() != 0 || w_q[i].size() != 0) begin
        failed++;
        $display("[FAIL] instance %0d: the layer is done with %0d A and %0d W beats not taken", i, a_q[i].size(), w_q[i].size());
      end
      if (!pk) begin
        automatic int want = blocks[i].size() * rt * N * N;
        if (res_w[i].size() != want) begin
          failed++;
          $display("[FAIL] instance %0d: %0d result words, %0d expected", i, res_w[i].size(), want);
        end
        if (o_lasts[i] != 1 || o_last_at[i] != want / WPB - 1) begin
          failed++;
          $display("[FAIL] instance %0d: tlast %0d times, last at beat %0d of %0d", i, o_lasts[i], o_last_at[i], want / WPB);
        end
      end
      if (res_w[i].size() % (N * N) != 0) begin
        failed++;
        $display("[FAIL] instance %0d: %0d result words, not whole sets of %0d", i, res_w[i].size(), N * N);
      end
    end
    out_stall_pct = osp;

    // Results back in the layer's order: column blocks outer (each from its instance), row tiles inner; an S line per output set.
    fout = $fopen(path, "w");
    if (fout == 0) $fatal(1, "TB_sienna (AXI): cannot write %s", path);
    outs_all = 0;
    begin
      int ks;
      ks = 0;
      for (int b = 0; b < ct; b++) begin
        automatic int i = b % K;
        automatic int nsets = pk ? res_w[i].size() / (N * N) : rt;
        for (int r = 0; r < nsets; r++) begin
          automatic logic [DATA_WIDTH-1:0] st[N*N];  // the set's words in the core's stream order
          automatic int per = N * N / NUM_LANES;
          $fwrite(fout, "S %0d %0d\n", ks++, N * N);
          for (int e = 0; e < N * N; e++) st[e] = res_w[i].pop_front();
          for (int e = 0; e < N * N; e++) begin
`ifdef SIENNA_LANE_BLOCKS  // stream position j*NUM_LANES + l is lane l's word j: element j of lane l's block (sienna_pipe's am_entry)
            automatic int r_ = e / N, c_ = e % N;
            automatic int l_ = pk ? (r_ / per) * N + c_ : e / per, j_ = pk ? r_ % per : e % per;
            $fwrite(fout, "%h\n", st[j_ * NUM_LANES + l_]);
`else
            $fwrite(fout, "%h\n", st[e]);
`endif
            outs_all++;
          end
        end
        if (pk) break;
      end
    end
    $fclose(fout);

    cyc_max = 0;
    sets_all = 0;
    ap = 0;
    wp = 0;
    bp = 0;
    for (int i = 0; i < K; i++) begin
      cyc_max = (cyc[i] > cyc_max) ? cyc[i] : cyc_max;
      sets_all += sets[i];
      ap += a_taken[i];
      wp += w_rows_put[i];
      bp += bias_puts[i];
      if (K > 1 && blocks[i].size() != 0)
        $display("[AXI] instance %0d: blocks %0d, sets %0d, cycles %0d, A beats %0d, W beats %0d, result beats %0d", i, blocks[i].size(), sets[i],
                 cyc[i], a_taken[i], w_taken[i], o_beats[i]);
    end
  endtask

  initial begin
    int sets_all, outs_all, cyc_max, ap, wp, bp, cc, cb;
    longint t_done;
    failed = 0;
    tier = 0;
    between = 0;
    busy_load = 0;
    busy_n = 0;
    busy_tries = 0;
    busy_refused = 0;
    void'($value$plusargs("tier=%d", tier));
    void'($value$plusargs("axi_stim=%s", stim_base));
    void'($value$plusargs("in_stall_pct=%d", in_stall_pct));
    void'($value$plusargs("out_stall_pct=%d", out_stall_pct));
    if ($test$plusargs("mid_reset") || $test$plusargs("hold_wait") || $test$plusargs("hold_check"))
      $fatal(1, "TB_sienna (AXI): +mid_reset, +hold_wait and +hold_check reach into sienna_top's reset: run them on TB_sienna.sv");
    if (tier < 0 || tier > 2) $fatal(1, "TB_sienna (AXI): +tier=%0d: 0, 1 or 2", tier);
    if (!$value$plusargs("layer=%s", layer_f) || !$value$plusargs("out=%s", out_f)) begin
      $display("[LAYER] no +layer= and +out= given, nothing to run");
      $finish;
    end
    between = $value$plusargs("between=%s", between_f);
    if (between && !$value$plusargs("out_first=%s", first_f)) $fatal(1, "TB_sienna (AXI): +between needs +out_first");
    busy_load = $value$plusargs("coef_busy=%s", busy_f);
    if (busy_load) begin
      integer fb;
      logic [11:0] a;
      logic [31:0] d;
      fb = $fopen(busy_f, "r");
      if (fb == 0) $fatal(1, "TB_sienna (AXI): cannot open +coef_busy=%s", busy_f);
      while (busy_n < 8 && $fscanf(fb, "%h %h", a, d) == 2) begin
        busy_a[busy_n] = a[8:0];
        busy_d[busy_n] = d;
        busy_n++;
      end
      $fclose(fb);
      if (busy_n == 0) $fatal(1, "TB_sienna (AXI): +coef_busy=%s holds no write", busy_f);
    end
    for (int i = 0; i < K; i++) begin
      {awvalid[i], wvalid[i], bready[i], arvalid[i], rready[i]} = '0;
      {coef_wr_n[i], coef_ref_n[i]} = '0;
      streaming[i] = 0;
    end
    read_layer();
    dump_rt = rt;
    dump_np = np_;
    if (sienna_fmt_pkg::HAS_REQUANT_EPILOGUE && $value$plusargs("dump=%s", dump_f)) begin
      dump_fd = $fopen(dump_f, "w");
      if (dump_fd == 0) $fatal(1, "TB_sienna (AXI): cannot open %s", dump_f);
    end

    // Reset, the wrapper's identity, the default image, the +coef image.
    repeat (5) @(posedge clk_i);
    #1 rstn_i = 1;
    repeat (3) @(posedge clk_i);
    for (int i = 0; i < K; i++) begin
      logic [31:0] i0, i1, i2, ver;
      axil_read(i, R_INFO0, i0);
      axil_read(i, R_INFO1, i1);
      axil_read(i, R_INFO2, i2);
      axil_read(i, R_VERSION, ver);
`ifdef SIENNA_LANE_BLOCKS
      if (ver != 32'h5349_0002 || i0[23:16]
`else
      if (ver != 32'h5349_0001 || i0[23:16]
`endif != 8'(N) || i0[15:8] != 8'(NUM_LANES) || i0[7:0] != 8'(TILE_SIZE) || i1[31:16] != 16'(AXIS_W) ||
          i1[15:0] != 16'(CFG_WORDS) || i2[31:16] != 16'(BIAS_BEATS))
        $fatal(1, "TB_sienna (AXI): instance %0d's INFO %h %h %h VERSION %h do not match the build (N %0d lanes %0d T %0d, %0d cfg words, %0d bias beats)",
               i, i0, i1, i2, ver, N, NUM_LANES, TILE_SIZE, CFG_WORDS, BIAS_BEATS);
    end
    img_now = "coef_default.mem";
    coef_check_all(img_now, "reset");
    if ($value$plusargs("coef=%s", coef_f)) begin
      coef_load_file(coef_f);
      img_now = {coef_f, ".img"};
    end

    if (between) begin  // the first run, then the next image loaded with no reset from the first ready cycle, then the run again
      if (dump_fd != 0) $fdisplay(dump_fd, "H pass 0");
      run_pass(first_f, 1'b0, sets_all, outs_all, cyc_max, ap, wp, bp, t_done);
      coef_load_file(between_f);
      img_now = {between_f, ".img"};
      $display("  [Between] loaded %s with no reset, its first write %0d cycles after done_o", between_f, t_first_wr - t_done);
      $display("  [Between] first run: %0d sets, %0d outputs", sets_all, outs_all);
    end
    if (between) begin
      sd_restart = 1;
      @(posedge clk_i);
      #1 sd_restart = 0;
      @(negedge clk_i);  // the dump has seen sd_rst and dropped the first run's beats
    end
    if (dump_fd != 0) $fdisplay(dump_fd, "H pass 1");
    run_pass(out_f, busy_load != 0, sets_all, outs_all, cyc_max, ap, wp, bp, t_done);
    if (busy_load) begin
      $display("[LAYER] coef busy: %0d writes while the layer streamed, %0d refused", busy_tries, busy_refused);
      if (busy_tries != busy_n * K || busy_refused != busy_tries) begin
        failed++;
        $display("[FAIL] +coef_busy: %0d of %0d writes taken while the layer streamed", busy_tries - busy_refused, busy_tries);
      end
    end

    // The lanes still hold the last image loaded: nothing but the load path writes them, and the busy writes were refused.
    repeat (2) @(posedge clk_i);
    coef_check_all(img_now, "after the layer");
    cc = 0;
    cb = 0;
    for (int i = 0; i < K; i++) begin
      cc += G_I_cc_checks(i);
      cb += G_I_cc_bad(i);
    end
    failed += cb;
    if (stim_base != "" && stim_checked == 0) begin
      failed++;
      $display("[FAIL] +axi_stim=%s given but no instance's packing was checked", stim_base);
    end
    $display("[LAYER] COEF IMAGE : checks %0d  differ %0d", cc / K, cb);
    if (dump_fd != 0) $fclose(dump_fd);
    if (failed == 0)
      $display("[LAYER] sets=%0d outputs=%0d cycles=%0d a_rows=%0d/%0d w_rows=%0d/%0d epilogues=%0d/%0d out_stall=%0d in_stall=%0d collapse_k=%0d",
               sets_all, outs_all, cyc_max, ap, na, wp, nw, bp, ne, out_stall_pct, in_stall_pct, G_I[0].ax.dut.G_LAYER.pipe.systolic_array_inst.COLLAPSE_K);
    else $display("[FAIL] TB_sienna (AXI): %0d checks failed", failed);
    $finish;
  end
endmodule
