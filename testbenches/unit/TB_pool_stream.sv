`timescale 1ns / 100ps

// pool_stream's unit bench (C14b; two sets overlapped since 2026-12-27). SETS sets, each with its own image, go through as sienna_pipe drives
// them: a set starts once the last one's bank is read (rd_busy_o low), its bank is taken away then (reads after that give X), and it is
// emitted once the set before is out. START_PCT and EMIT_PCT hold a start or an emission back at random and READY_PCT each lane's output.
// Every lane's windows must equal VEC_DIR/exp.mem in order (pool_stream_vectors.py). Prints PASS or FAIL and the cycles between the sets.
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
    parameter int START_PCT   = 100,
    parameter int EMIT_PCT    = 100,
    parameter int SETS        = 6,
    parameter int SEED        = 1,
    parameter int MAXCYC      = 4000  // the most cycles between two sets' ends
);
  localparam int DW  = fmt_pkg::DATA_WIDTH;
  localparam int PER = N * N / NUM_LANES;
  localparam int LAW = (PER > 1) ? $clog2(PER) : 1;
  localparam int IN_ROWS = N * N / IN_COLS;
  localparam int W = ((IN_ROWS + 2 * PADDING - POOL_H) / STRIDE_ROWS + 1) * ((IN_COLS + 2 * PADDING - POOL_W) / STRIDE_COLS + 1);

  logic clk = 1'b0, rstn = 1'b0;
  always #5 clk = ~clk;

  logic start, ready, rd_busy, emit, avail, done;
  logic [NUM_LANES-1:0]          rd_en, rd_on, out_v, out_rdy;
  logic [NUM_LANES-1:0][LAW-1:0] rd_idx;
  logic [NUM_LANES-1:0][DW-1:0]  rd_data, out_d;
  logic [NUM_LANES-1:0][31:0]    win_cnt;

  pool_stream #(.N(N), .NUM_LANES(NUM_LANES), .IN_ROWS(IN_ROWS), .IN_COLS(IN_COLS), .POOL_H(POOL_H), .POOL_W(POOL_W),
                .STRIDE_ROWS(STRIDE_ROWS), .STRIDE_COLS(STRIDE_COLS), .PADDING(PADDING)) dut (
      .clk_i(clk), .rstn_i(rstn), .start_i(start), .ready_o(ready), .rd_busy_o(rd_busy), .emit_i(emit), .avail_o(avail), .done_o(done),
      .rd_en_o(rd_en), .rd_on_o(rd_on), .rd_idx_o(rd_idx), .rd_data_i(rd_data), .out_valid_o(out_v), .out_data_o(out_d), .out_ready_i(out_rdy),
      .win_cnt_o(win_cnt));

  logic [DW-1:0] img[SETS*N*N];
  logic [DW-1:0] exp_w[SETS*W];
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

  // The stage's reading half: a bank held (rd_hold) from its start until every lane has read it, the next set's from the cycle after.
  int unsigned rs = SEED;
  function automatic bit chance(input int pct);
    rs = rs * 1103515245 + 12345;
    return int'((rs >> 16) % 100) < pct;
  endfunction
  int rd_set, em_set, bad, cyc, last_done;
  int got[NUM_LANES];
  bit rd_hold;
  always @(posedge clk)
    if (!rstn) begin
      rd_set    <= 0;
      rd_hold   <= 1'b0;
      em_set    <= 0;
      cyc       <= 0;
      last_done <= 0;
      bad       <= 0;
      for (int k = 0; k < NUM_LANES; k++) got[k] <= 0;
    end else begin
      automatic int b = bad;
      cyc <= cyc + 1;
      for (int k = 0; k < NUM_LANES; k++) if (rd_on[k]) rd_data[k] <= rd_hold ? img[rd_set*N*N+k*PER+int'(rd_idx[k])] : 'x;
      if (start) rd_hold <= 1'b1;
      else if (rd_hold && !rd_busy) begin
        rd_hold <= 1'b0;
        rd_set  <= rd_set + 1;
      end
      for (int k = 0; k < NUM_LANES; k++)
        if (out_v[k] && out_rdy[k]) begin
          if (got[k] >= int'(cnt[k]) || em_set >= SETS) begin
            if (b < 20) $display("[FAIL] set %0d lane %0d emitted more than its %0d windows", em_set, k, cnt[k]);
            b++;
          end else if (out_d[k] !== exp_w[em_set*W+base[k]+got[k]]) begin
            if (b < 20) $display("[FAIL] set %0d lane %0d window %0d: %h, expected %h", em_set, k, got[k], out_d[k], exp_w[em_set*W+base[k]+got[k]]);
            b++;
          end
          got[k] <= got[k] + 1;
        end
      if (done) begin
        for (int k = 0; k < NUM_LANES; k++) begin
          if (got[k] + int'(out_v[k] && out_rdy[k]) != int'(cnt[k])) begin
            if (b < 20) $display("[FAIL] set %0d lane %0d: %0d windows out of %0d", em_set, k, got[k] + int'(out_v[k] && out_rdy[k]), cnt[k]);
            b++;
          end
          got[k] <= 0;
        end
        $display("set %0d: done at cycle %0d, %0d after the last", em_set, cyc, cyc - last_done);
        last_done <= cyc;
        em_set    <= em_set + 1;
      end
      bad <= b;
    end
  always @(negedge clk) begin
    start   <= rstn && ready && !rd_hold && rd_set < SETS && chance(START_PCT);
    emit    <= rstn && avail && chance(EMIT_PCT);
    for (int k = 0; k < NUM_LANES; k++) out_rdy[k] <= chance(READY_PCT);
  end

  initial begin
    repeat (3) @(posedge clk);
    #1 rstn = 1'b1;
    while (em_set < SETS && cyc - last_done < MAXCYC) @(posedge clk);
    if (em_set < SETS) $display("[FAIL] set %0d: no done in %0d cycles", em_set, MAXCYC);
    repeat (20) @(posedge clk);
    for (int k = 0; k < NUM_LANES; k++) if (win_cnt[k] != cnt[k]) $display("[FAIL] lane %0d: win_cnt_o %0d, expected %0d", k, win_cnt[k], cnt[k]);
    if (bad == 0 && em_set == SETS && win_cnt === win_exp()) $display("POOL_STREAM PASS: %0d windows x %0d sets", W, SETS);
    else $display("POOL_STREAM FAIL: %0d errors, %0d of %0d sets out", bad, em_set, SETS);
    $finish;
  end
  function automatic logic [NUM_LANES-1:0][31:0] win_exp();
    for (int k = 0; k < NUM_LANES; k++) win_exp[k] = cnt[k];
  endfunction
endmodule
