`timescale 1ns / 100ps

// pool_stream's unit bench (C14b): each lane's bank holds its block of VEC_DIR/img.mem (synchronous read, as the act banks), the outputs
// see random back-pressure (READY_PCT), and every lane's windows must equal VEC_DIR/exp.mem in order (pool_stream_vectors.py). SETS sets
// run back to back on the same image. Prints PASS or FAIL and the cycles per set.
module TB_pool_stream #(
    parameter int N           = 8,
    parameter int NUM_LANES   = 8,
    parameter int IN_COLS     = 8,
    parameter int POOL_H      = 2,
    parameter int POOL_W      = 2,
    parameter int STRIDE_ROWS = 2,
    parameter int STRIDE_COLS = 2,
    parameter int PADDING     = 0,
    parameter int READY_PCT   = 70,
    parameter int SETS        = 2,
    parameter int SEED        = 1,
    parameter int MAXCYC      = 20000
);
  localparam int DW  = sienna_fmt_pkg::DATA_WIDTH;
  localparam int PER = N * N / NUM_LANES;
  localparam int LAW = (PER > 1) ? $clog2(PER) : 1;
  localparam int IN_ROWS = N * N / IN_COLS;
  localparam int W = ((IN_ROWS + 2 * PADDING - POOL_H) / STRIDE_ROWS + 1) * ((IN_COLS + 2 * PADDING - POOL_W) / STRIDE_COLS + 1);

  logic clk = 1'b0, rstn = 1'b0;
  always #5 clk = ~clk;

  logic start, idle, done;
  logic [NUM_LANES-1:0]          rd_en, out_v, out_rdy;
  logic [NUM_LANES-1:0][LAW-1:0] rd_idx;
  logic [NUM_LANES-1:0][DW-1:0]  rd_data, out_d;
  logic [NUM_LANES-1:0][31:0]    win_cnt;

  pool_stream #(.N(N), .NUM_LANES(NUM_LANES), .IN_ROWS(IN_ROWS), .IN_COLS(IN_COLS), .POOL_H(POOL_H), .POOL_W(POOL_W),
                .STRIDE_ROWS(STRIDE_ROWS), .STRIDE_COLS(STRIDE_COLS), .PADDING(PADDING)) dut (
      .clk_i(clk), .rstn_i(rstn), .start_i(start), .idle_o(idle), .done_o(done), .rd_en_o(rd_en), .rd_idx_o(rd_idx), .rd_data_i(rd_data),
      .out_valid_o(out_v), .out_data_o(out_d), .out_ready_i(out_rdy), .win_cnt_o(win_cnt));

  logic [DW-1:0] img[N*N];
  logic [DW-1:0] exp_w[W];
  logic [31:0]   cnt[NUM_LANES];
  int            base[NUM_LANES];
  initial begin
    string d;
    if (!$value$plusargs("VEC_DIR=%s", d)) d = ".";
    $readmemh({d, "/img.mem"}, img);
    $readmemh({d, "/exp.mem"}, exp_w);
    $readmemh({d, "/cnt.mem"}, cnt);
    base[0] = 0;
    for (int k = 1; k < NUM_LANES; k++) base[k] = base[k-1] + int'(cnt[k-1]);
  end

  // The banks: lane k's word rd_idx a cycle after rd_en, held otherwise.
  always_ff @(posedge clk)
    for (int k = 0; k < NUM_LANES; k++) if (rd_en[k]) rd_data[k] <= img[k * PER + int'(rd_idx[k])];

  // Random back-pressure.
  int unsigned rs = SEED;
  always_ff @(posedge clk) begin
    for (int k = 0; k < NUM_LANES; k++) begin
      rs = rs * 1103515245 + 12345;
      out_rdy[k] <= ((rs >> 16) % 100) < READY_PCT;
    end
  end

  int got[NUM_LANES];
  int bad = 0;
  always_ff @(posedge clk)
    if (rstn)
      for (int k = 0; k < NUM_LANES; k++)
        if (out_v[k] && out_rdy[k]) begin
          if (got[k] >= int'(cnt[k])) begin
            if (bad < 20) $display("[FAIL] lane %0d emitted more than its %0d windows", k, cnt[k]);
            bad++;
          end else if (out_d[k] !== exp_w[base[k] + got[k]]) begin
            if (bad < 20) $display("[FAIL] lane %0d window %0d: %h, expected %h", k, got[k], out_d[k], exp_w[base[k] + got[k]]);
            bad++;
          end
          got[k]++;
        end

`ifdef PS_TRACE
  always @(negedge clk)
    if (rstn && dut.busy && $time < 3000)
      $display("%0t L0 ev%b c%0d x%h | hfv%b oc%0d head%b tail%b val%h | sact%b tag%0d val%h | pqv%b room%0d", $time,
               dut.LANE[0].e_v, dut.LANE[0].e_c, dut.LANE[0].x, dut.LANE[0].hf_v, dut.LANE[0].hf_oc[0], dut.LANE[0].hf_head,
               dut.LANE[0].hf_tail, dut.LANE[0].hf_val[0], dut.LANE[0].s_act[0], dut.LANE[0].s_tag[0], dut.LANE[0].s_val[0],
               dut.LANE[0].G_ROW.pq_v, dut.LANE[0].G_ROW.pq_room);
`endif

  initial begin
    time t0;
    int cyc;
    start = 1'b0;
    for (int k = 0; k < NUM_LANES; k++) got[k] = 0;
    repeat (3) @(posedge clk);
    rstn = 1'b1;
    for (int s = 0; s < SETS; s++) begin
      @(negedge clk);
      for (int k = 0; k < NUM_LANES; k++) got[k] = 0;
      while (!idle) @(negedge clk);
      start = 1'b1;
      t0 = $time;
      @(negedge clk);
      start = 1'b0;
      cyc = 0;
      while (!done && cyc < MAXCYC) begin
        @(negedge clk);
        cyc++;
      end
      @(negedge clk);
      if (!done && cyc >= MAXCYC) begin
        $display("[FAIL] set %0d: no done after %0d cycles", s, cyc);
        bad++;
      end
      for (int k = 0; k < NUM_LANES; k++)
        if (win_cnt[k] != cnt[k]) begin
          if (bad < 20) $display("[FAIL] lane %0d: win_cnt_o %0d, expected %0d", k, win_cnt[k], cnt[k]);
          bad++;
        end
      for (int k = 0; k < NUM_LANES; k++)
        if (got[k] != int'(cnt[k])) begin
          if (bad < 20) $display("[FAIL] set %0d lane %0d: %0d windows out of %0d", s, k, got[k], cnt[k]);
          bad++;
        end
      $display("set %0d: %0d cycles (start to done)", s, cyc + 1);
    end
    if (bad == 0) $display("POOL_STREAM PASS: %0d windows x %0d sets", W, SETS);
    else $display("POOL_STREAM FAIL: %0d errors", bad);
    $finish;
  end
endmodule
