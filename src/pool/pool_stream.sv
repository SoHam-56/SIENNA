`timescale 1ns / 100ps

// Option S (C14b): streaming separable max pooling. Each pooling lane k reads only its own activation bank (elements k*PER .. k*PER+PER-1
// of the row-major IN_ROWS x IN_COLS image, PER = N^2 / NUM_LANES), the words some window uses, in order, one a cycle. A window's max is
// separable: H[r][oc] = max over the window column's in-image columns of row r, then the max of H over the window's in-image rows.
//   H: a lane folds its elements into one accumulator per open window column (at most NA = ceil(POOL_W / STRIDE_COLS)). A column span
//      that crosses lanes (a row spans V = IN_COLS / PER lanes when PER <= IN_COLS) is finished by the lane holding its last element: the
//      lanes before it pass their partials forward on the +1 link, in column order.
//   V: rows in different lanes (PER <= IN_COLS, "row lanes"): for each H value the lane takes the partials of the windows that started
//      above from the +V link (a vector, one word per window), folds its H in, and passes on those that go on below; rows in one lane
//      (PER > IN_COLS, "block lanes"): an accumulator per open window and column, and the windows that cross into the next lane pass on the
//      +1 link as a vector per column, tagged by the column's order.
// Links pair by order (each side walks the same columns in the same canonical order), never by timing, so stalls cannot reorder them.
// Folds keep the earlier element on ties (the reference's strict greater, raster order inside the window): the upstream partial is the
// earlier operand. A lane emits the windows it owns (the lane holding the window's last element) in the order they complete, which the
// geometry fixes (no data or stall changes it): a result buffer by rank and an emitter that waits for the next rank. Block lanes: raster
// order. Row lanes: V's order, the windows whose column span lies in the lane (column order), then those whose span began in an earlier
// lane (their partial comes over the +1 link last, column order), each column's window rows in order; in raster order a lane held its
// finished windows until the first, a head, was in. That order is the lane's output order; the consumers reorder by it.
// One set at a time: start_i while idle_o reads a full set; done_o pulses when every window is out.
module pool_stream #(
    parameter int N           = 8,
    parameter int NUM_LANES   = 8,
    parameter int IN_ROWS     = 8,
    parameter int IN_COLS     = 8,
    parameter int POOL_H      = 2,
    parameter int POOL_W      = 2,
    parameter int STRIDE_ROWS = 2,
    parameter int STRIDE_COLS = 2,
    parameter int PADDING     = 0,
    parameter int DATA_WIDTH  = fmt_pkg::DATA_WIDTH,
    parameter int PER         = N * N / NUM_LANES,
    parameter int LAW         = (PER > 1) ? $clog2(PER) : 1
) (
    input  logic                                 clk_i,
    input  logic                                 rstn_i,
    input  logic                                 start_i,   // the next set's banks are full: every lane starts reading (while ready_o)
    output logic                                 ready_o,   // no lane reads and a set may enter: two are in here at most
    output logic                                 rd_busy_o, // a lane still reads the last started set's bank; low, the bank is free
    input  logic                                 emit_i,    // the oldest set not emitted yet may leave, from the second cycle on (while avail_o)
    output logic                                 avail_o,   // a started set waits for its emit_i, and none is being emitted
    output logic                                 done_o,    // a cycle: the emitted set's every window is out
    output logic [NUM_LANES-1:0]                 rd_en_o,   // lane k reads its bank at rd_idx_o[k]; the word is on rd_data_i a cycle on
    output logic [NUM_LANES-1:0]                 rd_on_o,   // rd_en_o without the stall, a register: a memory may read on it (a stalled lane's word is read again)
    output logic [NUM_LANES-1:0][LAW-1:0]        rd_idx_o,
    input  logic [NUM_LANES-1:0][DATA_WIDTH-1:0] rd_data_i,
    output logic [NUM_LANES-1:0]                 out_valid_o,
    output logic [NUM_LANES-1:0][DATA_WIDTH-1:0] out_data_o,
    input  logic [NUM_LANES-1:0]                 out_ready_i,
    output logic [NUM_LANES-1:0][31:0]           win_cnt_o    // a constant: the windows lane k emits per set (it owns)
);
  // ── geometry ──
  localparam int PAD = PADDING, PH = POOL_H, PW = POOL_W, SR = STRIDE_ROWS, SC = STRIDE_COLS;
  localparam int OR = (IN_ROWS + 2 * PAD - PH) / SR + 1;
  localparam int OC = (IN_COLS + 2 * PAD - PW) / SC + 1;
  localparam int NA = (PW + SC - 1) / SC;  // window columns one element is in, at most
  localparam int NV = (PH + SR - 1) / SR;  // window rows one row is in, at most
  localparam bit ROWL = PER <= IN_COLS;    // row lanes: a row spans V lanes; else block lanes of RL rows
  localparam int V  = ROWL ? IN_COLS / PER : 1;
  localparam int RL = ROWL ? 1 : PER / IN_COLS;
  localparam int RW = (IN_ROWS > 1) ? $clog2(IN_ROWS) : 1;
  localparam int CW = (IN_COLS > 1) ? $clog2(IN_COLS) : 1;
  localparam int OCW = (OC > 1) ? $clog2(OC) : 1;
  localparam int MAXM = (OR * OC < 4 * PER * NV * NA) ? OR * OC : 4 * PER * NV * NA;  // windows a lane can own, at most (bounded below)
  localparam int MW = (MAXM > 1) ? $clog2(MAXM) : 1;
  localparam int QMIN = (NA > NV) ? 4 * NA : 4 * NV;  // each queue's entries: the reader and the completions wait for room for two elements'
  localparam int QD = (QMIN > 8) ? QMIN : 8;          // spans (2 NA, 2 NV), so half of it holds entries without a stall; 8 hung at NA = 5

  if (IN_ROWS * IN_COLS != N * N || (N * N) % NUM_LANES != 0 || (ROWL ? IN_COLS % PER : PER % IN_COLS) != 0) begin : G_BAD_SHAPE
    $fatal(1, "pool_stream: the image %0d x %0d must be N^2 = %0d words in whole lanes of %0d, and a lane a part of a row or whole rows",
           IN_ROWS, IN_COLS, N * N, PER);
  end
  if (PAD >= PH || PAD >= PW || OR < 1 || OC < 1) begin : G_BAD_POOL
    $fatal(1, "pool_stream: padding %0d must be below the pool %0d x %0d, and the output not empty", PAD, PH, PW);
  end

  // ── the geometry as functions (arguments are rows / columns / window indices) ──
  function automatic int f_startr(input int o);  // a window row's first in-image row
    return (o * SR - PAD < 0) ? 0 : o * SR - PAD;
  endfunction
  function automatic int f_endr(input int o);
    return (o * SR - PAD + PH - 1 > IN_ROWS - 1) ? IN_ROWS - 1 : o * SR - PAD + PH - 1;
  endfunction
  function automatic int f_startc(input int o);
    return (o * SC - PAD < 0) ? 0 : o * SC - PAD;
  endfunction
  function automatic int f_endc(input int o);
    return (o * SC - PAD + PW - 1 > IN_COLS - 1) ? IN_COLS - 1 : o * SC - PAD + PW - 1;
  endfunction
  function automatic int f_rlo(input int r);  // the first window row holding row r
    automatic int t;
    t = r + PAD - PH + 1;
    return (t <= 0) ? 0 : (t + SR - 1) / SR;
  endfunction
  function automatic int f_rhi(input int r);
    return ((r + PAD) / SR > OR - 1) ? OR - 1 : (r + PAD) / SR;
  endfunction
  function automatic int f_clo(input int c);
    automatic int t;
    t = c + PAD - PW + 1;
    return (t <= 0) ? 0 : (t + SC - 1) / SC;
  endfunction
  function automatic int f_chi(input int c);
    return ((c + PAD) / SC > OC - 1) ? OC - 1 : (c + PAD) / SC;
  endfunction
  // The next used column after c (columns no window uses are skipped), and the same for rows.
  function automatic int f_ncol(input int c);
    automatic int n;
    automatic int ph;
    n = c + 1;
    ph = (n + PAD) % SC;
    return (ph < PW) ? n : n + SC - ph;
  endfunction
  function automatic int f_nrow(input int r);
    automatic int n;
    automatic int ph;
    n = r + 1;
    ph = (n + PAD) % SR;
    return (ph < PH) ? n : n + SR - ph;
  endfunction
  // The earlier operand wins a tie (the reference's strict greater, in raster order).
  function automatic logic [DATA_WIDTH-1:0] fold(input logic [DATA_WIDTH-1:0] early, input logic [DATA_WIDTH-1:0] late);
    return fmt_pkg::fmt_greater_than(late, early) ? late : early;
  endfunction

  // ── per-lane constants, as constant functions with no calls inside (DC ELAB-425) ──
  localparam int LAST_UC = ((OC - 1) * SC - PAD + PW - 1 > IN_COLS - 1) ? IN_COLS - 1 : (OC - 1) * SC - PAD + PW - 1;  // last used col
  localparam int LAST_UR = ((OR - 1) * SR - PAD + PH - 1 > IN_ROWS - 1) ? IN_ROWS - 1 : (OR - 1) * SR - PAD + PH - 1;
  // used(c): (c + PAD) % SC < PW and c <= LAST_UC (every column from 0 is in some window when the phase fits)
  function automatic int c_first_used(input int lo, input int hi);  // the first used column in [lo, hi], or -1
    for (int c = lo; c <= hi; c++) if (((c + PAD) % SC) < PW && c <= LAST_UC) return c;
    return -1;
  endfunction
  function automatic int c_last_used(input int lo, input int hi);
    for (int c = hi; c >= lo; c--) if (((c + PAD) % SC) < PW && c <= LAST_UC) return c;
    return -1;
  endfunction
  function automatic int r_first_used(input int lo, input int hi);
    for (int r = lo; r <= hi; r++) if (((r + PAD) % SR) < PH && r <= LAST_UR) return r;
    return -1;
  endfunction
  function automatic int r_last_used(input int lo, input int hi);
    for (int r = hi; r >= lo; r--) if (((r + PAD) % SR) < PH && r <= LAST_UR) return r;
    return -1;
  endfunction
  // Column spans of a lane's columns [fc, lc] (row lanes): kind 0 plain, 1 head only, 2 head and tail, 3 tail only; their counts.
  function automatic int c_count(input int fc, input int lc, input int kind);
    automatic int n;
    n = 0;
    if (fc < 0) return 0;
    for (int o = 0; o < OC; o++) begin
      automatic int sc;
      automatic int ec;
      sc = (o * SC - PAD < 0) ? 0 : o * SC - PAD;
      ec = (o * SC - PAD + PW - 1 > IN_COLS - 1) ? IN_COLS - 1 : o * SC - PAD + PW - 1;
      if (ec >= fc && sc <= lc) begin
        automatic int kd;
        kd = (sc < fc) ? ((ec > lc) ? 2 : 1) : ((ec > lc) ? 3 : 0);
        if (kd == kind) n++;
      end
    end
    return n;
  endfunction
  // Window rows holding row r with startr < r (they need the partial from above) / with endr > r (they go on below).
  function automatic int w_above(input int r);
    automatic int n;
    n = 0;
    if (r < 0) return 0;
    for (int o = 0; o < OR; o++) begin
      automatic int s;
      automatic int e;
      s = (o * SR - PAD < 0) ? 0 : o * SR - PAD;
      e = (o * SR - PAD + PH - 1 > IN_ROWS - 1) ? IN_ROWS - 1 : o * SR - PAD + PH - 1;
      if (s <= r && r <= e && s < r) n++;
    end
    return n;
  endfunction
  function automatic int w_below(input int r);
    automatic int n;
    n = 0;
    if (r < 0) return 0;
    for (int o = 0; o < OR; o++) begin
      automatic int s;
      automatic int e;
      s = (o * SR - PAD < 0) ? 0 : o * SR - PAD;
      e = (o * SR - PAD + PH - 1 > IN_ROWS - 1) ? IN_ROWS - 1 : o * SR - PAD + PH - 1;
      if (s <= r && r <= e && e > r) n++;
    end
    return n;
  endfunction
  // Window rows whose last row is in [lo, hi]: the first (which = 0) or the last (which = 1), or -1.
  function automatic int w_end_in(input int lo, input int hi, input int which);
    automatic int f, l;
    f = -1;
    l = -1;
    for (int o = 0; o < OR; o++) begin
      automatic int e;
      e = (o * SR - PAD + PH - 1 > IN_ROWS - 1) ? IN_ROWS - 1 : o * SR - PAD + PH - 1;
      if (e >= lo && e <= hi) begin
        if (f < 0) f = o;
        l = o;
      end
    end
    return (which != 0) ? l : f;
  endfunction
  function automatic int oc_end_in(input int lo, input int hi, input int which);
    automatic int f, l;
    f = -1;
    l = -1;
    for (int o = 0; o < OC; o++) begin
      automatic int e;
      e = (o * SC - PAD + PW - 1 > IN_COLS - 1) ? IN_COLS - 1 : o * SC - PAD + PW - 1;
      if (e >= lo && e <= hi) begin
        if (f < 0) f = o;
        l = o;
      end
    end
    return (which != 0) ? l : f;
  endfunction
  function automatic int w_first_holding(input int r);  // the first window row holding row r (rlo, as a constant)
    for (int o = 0; o < OR; o++) begin
      automatic int s;
      automatic int e;
      s = (o * SR - PAD < 0) ? 0 : o * SR - PAD;
      e = (o * SR - PAD + PH - 1 > IN_ROWS - 1) ? IN_ROWS - 1 : o * SR - PAD + PH - 1;
      if (s <= r && r <= e) return o;
    end
    return 0;
  endfunction
  // Block lanes: the last row a head window (started above the lane's first used row fr) reaches inside the lane [fr, lr].
  function automatic int head_end(input int fr, input int lr);
    automatic int m;
    m = -1;
    if (fr < 0) return -1;
    for (int o = 0; o < OR; o++) begin
      automatic int s;
      automatic int e;
      s = (o * SR - PAD < 0) ? 0 : o * SR - PAD;
      e = (o * SR - PAD + PH - 1 > IN_ROWS - 1) ? IN_ROWS - 1 : o * SR - PAD + PH - 1;
      if (s < fr && e >= fr) m = (e > lr ? lr : e) > m ? (e > lr ? lr : e) : m;
    end
    return m;
  endfunction
  function automatic int head_through(input int fr, input int lr);  // head windows that also go on below the lane
    automatic int n;
    n = 0;
    if (fr < 0) return 0;
    for (int o = 0; o < OR; o++) begin
      automatic int s;
      automatic int e;
      s = (o * SR - PAD < 0) ? 0 : o * SR - PAD;
      e = (o * SR - PAD + PH - 1 > IN_ROWS - 1) ? IN_ROWS - 1 : o * SR - PAD + PH - 1;
      if (s < fr && e > lr) n++;
    end
    return n;
  endfunction

  // ── the sets' control ──
  // Two sets overlap: the reader takes the next set's bank as soon as every lane has read the last one's, and the folds, queues and links
  // carry both in order (their per-set counters wrap at a set's end). The result buffer has a half per set, and one set at a time is emitted.
  logic [NUM_LANES-1:0] lane_rd, lane_done;  // the lane still reads; the lane has emitted every window it owns
  logic [1:0]           nset;    // sets in here
  logic                 go;      // a set starts this cycle
  logic                 em_on;   // a set is being emitted
  logic                 em_half; // the emitted set's half of the result buffer
  assign rd_busy_o = |lane_rd;
  assign ready_o   = !rd_busy_o && !nset[1];
  assign go        = start_i && ready_o;
  assign avail_o   = !em_on && nset != 2'd0;
  assign done_o    = em_on && &lane_done;
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) begin
      nset    <= '0;
      em_on   <= 1'b0;
      em_half <= 1'b0;
    end else begin
      nset <= nset + 2'(go) - 2'(done_o);
      if (done_o) begin
        em_on   <= 1'b0;
        em_half <= !em_half;
      end else if (emit_i && avail_o) em_on <= 1'b1;
    end

  // ── the links between lanes ──
  // H (+1, row lanes): a column span's partial, in column order.
  /* verilator lint_off UNUSEDSIGNAL */  // the last lanes' links have no receiver; block lanes use no H link
  logic [NUM_LANES-1:0]                 hl_v, hl_pop;
  logic [NUM_LANES-1:0][DATA_WIDTH-1:0] hl_d;
  // V: row lanes +V, block lanes +1: a vector of partials (index: window row minus the receiver's base), one per column, in order.
  logic [NUM_LANES-1:0]                         vl_v, vl_pop;
  logic [NUM_LANES-1:0][NV-1:0][DATA_WIDTH-1:0] vl_d;
  /* verilator lint_on UNUSEDSIGNAL */

  for (genvar k = 0; k < NUM_LANES; k++) begin : LANE
    // ── the lane's rows and columns ──
    localparam int LROW = ROWL ? (k * PER) / IN_COLS : 0;  // row lanes: the lane's row
    localparam int CLO  = ROWL ? (k * PER) % IN_COLS : 0;  // its columns [CLO, CHI]
    localparam int CHI  = ROWL ? CLO + PER - 1 : IN_COLS - 1;
    localparam int R0   = ROWL ? LROW : k * RL;            // its rows [R0, R1]
    localparam int R1   = ROWL ? LROW : k * RL + RL - 1;
    localparam int FR   = r_first_used(R0, R1);             // first / last used row (-1: none)
    localparam int LR   = r_last_used(R0, R1);
    localparam int FC   = c_first_used(CLO, CHI);
    localparam int LC   = c_last_used(CLO, CHI);
    localparam bit ACT  = (FR >= 0) && (FC >= 0);           // the lane reads anything
    // Windows the lane owns (its last element is here): rows [OA, OB] by their last row, columns [CA, CB] by their last column.
    localparam int OA   = w_end_in(R0, R1, 0);
    localparam int OB   = w_end_in(R0, R1, 1);
    localparam int CA   = oc_end_in(CLO, CHI, 0);
    localparam int CB   = oc_end_in(CLO, CHI, 1);
    localparam int MO   = (OA < 0 || CA < 0 || !ACT) ? 0 : (OB - OA + 1) * (CB - CA + 1);  // windows owned
    localparam int NCOL = CB - CA + 1;
    localparam int NROW = OB - OA + 1;
    localparam int NHO  = ROWL ? c_count(FC, LC, 1) : 0;  // row lanes: the owned columns whose span began in an earlier lane (the first NHO)

    // ── the reader: the used words in order ──
    logic          rd_on, stall;
    logic [RW-1:0] rr;
    logic [CW-1:0] rc;
    logic          e_v;  // the word read last cycle is on rd_data_i
    /* verilator lint_off UNUSEDSIGNAL */  // row lanes use no e_r and no hf_tail outside the queues; o % NA's high bits
    logic [RW-1:0] e_r;
    /* verilator lint_on UNUSEDSIGNAL */
    logic [CW-1:0] e_c;
    logic [DATA_WIDTH-1:0] x;
    assign x = rd_data_i[k];
    always_ff @(posedge clk_i or negedge rstn_i)
      if (!rstn_i) begin
        rd_on <= 1'b0;
        e_v   <= 1'b0;
      end else begin
        e_v <= rd_on && !stall;
        if (go) begin
          rd_on <= ACT;
          rr    <= RW'(ACT ? FR : 0);
          rc    <= CW'(ACT ? FC : 0);
        end else if (rd_on && !stall) begin
          if (int'(rc) == LC) begin
            if (int'(rr) == LR) rd_on <= 1'b0;
            else begin
              rr <= RW'(f_nrow(int'(rr)));
              rc <= CW'(FC);
            end
          end else rc <= CW'(f_ncol(int'(rc)));
        end
      end
    always_ff @(posedge clk_i) if (rd_on && !stall) {e_r, e_c} <= {rr, rc};
    assign lane_rd[k]  = rd_on;
    assign rd_en_o[k]  = rd_on && !stall;
    assign rd_on_o[k]  = rd_on;
    assign rd_idx_o[k] = LAW'((int'(rr) - R0) * IN_COLS + int'(rc) - CLO);

    // ── H: the open window columns' accumulators (none is open past a row's last used column, so none past a set) ──
    logic                  s_act [NA];
    logic [OCW-1:0]        s_tag [NA];
    logic [DATA_WIDTH-1:0] s_val [NA];
    logic                  s_head[NA];
    // This element's finished column spans: valid, column, value, head (began in an earlier lane), tail (goes on in the next).
    /* verilator lint_off UNUSEDSIGNAL */
    logic [NA-1:0]                 hf_v, hf_head, hf_tail;
    /* verilator lint_on UNUSEDSIGNAL */
    logic [NA-1:0][OCW-1:0]        hf_oc;
    logic [NA-1:0][DATA_WIDTH-1:0] hf_val;
    always_comb begin
      automatic int lo;
      automatic int hi;
      lo = f_clo(int'(e_c));
      hi = f_chi(int'(e_c));
      for (int j = 0; j < NA; j++) begin
        automatic int o;
        /* verilator lint_off UNUSEDSIGNAL */
        automatic int sl;
        /* verilator lint_on UNUSEDSIGNAL */
        automatic logic hit;
        o = lo + j;
        sl = o % NA;
        hit = s_act[sl] && int'(s_tag[sl]) == o;
        hf_v[j]    = e_v && o <= hi && (int'(e_c) == f_endc(o) || int'(e_c) == LC);
        hf_oc[j]   = OCW'(o);
        hf_val[j]  = hit ? fold(s_val[sl], x) : x;
        hf_head[j] = hit ? s_head[sl] : (f_startc(o) < int'(e_c));
        hf_tail[j] = f_endc(o) > int'(e_c);
      end
    end
    always_ff @(posedge clk_i or negedge rstn_i)
      if (!rstn_i) for (int s = 0; s < NA; s++) s_act[s] <= 1'b0;
      else if (e_v) begin
        automatic int lo;
        automatic int hi;
        lo = f_clo(int'(e_c));
        hi = f_chi(int'(e_c));
        for (int j = 0; j < NA; j++) begin
          automatic int o;
          o = lo + j;
          if (o <= hi) s_act[o % NA] <= !(int'(e_c) == f_endc(o) || int'(e_c) == LC);
        end
      end
    always_ff @(posedge clk_i)  // no reset: read only with s_act
      if (e_v) begin
        automatic int lo;
        automatic int hi;
        lo = f_clo(int'(e_c));
        hi = f_chi(int'(e_c));
        for (int j = 0; j < NA; j++) begin
          automatic int o;
          o = lo + j;
          if (o <= hi) begin
            s_tag[o % NA]  <= OCW'(o);
            s_val[o % NA]  <= hf_val[j];
            s_head[o % NA] <= hf_head[j];
          end
        end
      end

    // ── completions: (rank, value) into the result buffer, then the emitter in rank order ──
    localparam int NCP = ROWL ? NV : 2 * NV;
    logic [NCP-1:0]                        cp_v;
    logic [NCP-1:0][MW+DATA_WIDTH:0]       cp_d;  // {half, rank, value}
    logic                                  cq_v, cq_pop;
    logic [MW+DATA_WIDTH:0]                cq_h;
    logic [$clog2(QD+1)-1:0]               cq_room;
    ps_mq #(.W(MW + DATA_WIDTH + 1), .NP(NCP), .D(QD)) CQ (.clk_i(clk_i), .rstn_i(rstn_i), .push_i(cp_v), .data_i(cp_d),
                                                      .pop_i(cq_pop), .valid_o(cq_v), .head_o(cq_h), .room_o(cq_room));
    function automatic logic [MW-1:0] rank_of(input int o, input int c);  // the completion order (see the header)
      if (!ROWL) return MW'((o - OA) * NCOL + (c - CA));
      return MW'(((c - CA >= NHO) ? c - CA - NHO : NCOL - NHO + c - CA) * NROW + (o - OA));
    endfunction

    localparam int RBD = (1 << MW) + MAXM;  // the result buffer: a half per set
    logic [RBD-1:0]        rv;     // the word is written and not yet read
    logic [MW:0]           eptr;   // the next rank to emit
    logic [MW:0]           ra;     // its word
    logic                  ord_v;  // a read of rank eptr is in flight / its word in the output register
    logic [DATA_WIDTH-1:0] rb_q;
    logic                  rb_re;
    assign cq_pop = cq_v;  // one write a cycle
    assign ra     = {em_half, eptr[MW-1:0]};
    ram_mwnr #(.DEPTH(RBD), .WIDTH(DATA_WIDTH), .NW(1), .NR(1), .SYNC_READ(1'b1)) RB (
        .clk_i(clk_i), .we_i(cq_v), .waddr_i(cq_h[MW+DATA_WIDTH:DATA_WIDTH]), .wmask_i(1'b1), .wdata_i(cq_h[DATA_WIDTH-1:0]),
        .re_i(rb_re), .raddr_i(ra), .rdata_o(rb_q));
    // The emitter: read rank eptr once it is written (and not being written now), present it, step on when taken.
    assign rb_re = em_on && int'(eptr) < MO && rv[ra] && (!ord_v || out_ready_i[k]);
    always_ff @(posedge clk_i or negedge rstn_i)
      if (!rstn_i) begin
        rv    <= '0;
        eptr  <= '0;
        ord_v <= 1'b0;
      end else begin
        if (cq_v) rv[cq_h[MW+DATA_WIDTH:DATA_WIDTH]] <= 1'b1;
        if (rb_re) rv[ra] <= 1'b0;  // never the word written this cycle: that one's bit is still low
        if (done_o) eptr <= '0;
        else if (rb_re) eptr <= eptr + 1'b1;
        if (rb_re) ord_v <= 1'b1;
        else if (ord_v && out_ready_i[k]) ord_v <= 1'b0;
      end
`ifndef SYNTHESIS
    a_ps_half: assert property (@(posedge clk_i) disable iff (!rstn_i) cq_v |-> !rv[cq_h[MW+DATA_WIDTH:DATA_WIDTH]])
      else $error("pool_stream: a_ps_half: lane %0d wrote a result over one not emitted", k);
`endif
    assign out_valid_o[k] = ord_v;
    assign out_data_o[k]  = rb_q;
    assign lane_done[k]   = int'(eptr) == MO && (!ord_v || out_ready_i[k]);
    assign win_cnt_o[k]   = 32'(MO);

    if (ROWL) begin : G_ROW
      // ── row lanes: H spans cross lanes; V partials come down the +V link ──
      localparam int NPL = c_count(FC, LC, 0);  // plain columns (span inside the lane)
      localparam int NHT = c_count(FC, LC, 2);  // head and tail
      localparam int NTO = c_count(FC, LC, 3);  // tail only
      localparam int NVI = NPL + c_count(FC, LC, 1);  // H values the lane's V takes a set
      localparam int NUP = ACT ? w_above(LROW) : 0;  // windows taking the partial from above
      localparam int NDN = ACT ? w_below(LROW) : 0;  // windows going on below
      localparam int RLO = w_first_holding(LROW);
      localparam int RLO_DN = w_first_holding(LROW + 1);  // the receiver's base below
      // Plain and head-only spans become H values; head spans wait for the partial from the lane before.
      /* verilator lint_off UNUSEDSIGNAL */  // lane 0 merges no heads
      logic                         pq_v, pq_pop, hq_v, hq_pop, tq_v, tq_pop, mq_v, mq_pop, xq_v, xq_pop;
      logic [OCW+DATA_WIDTH-1:0]    pq_h, mq_h;
      logic [OCW+DATA_WIDTH:0]      hq_h;  // {tail, oc, value}
      logic [DATA_WIDTH-1:0]        tq_h, xq_h;
      logic [$clog2(QD+1)-1:0]      pq_room, hq_room, tq_room, mq_room, xq_room;
      /* verilator lint_on UNUSEDSIGNAL */
      logic [NA-1:0]                pp, hp, tp;
      logic [NA-1:0][OCW+DATA_WIDTH-1:0] pd;
      logic [NA-1:0][OCW+DATA_WIDTH:0]   hd;
      logic [NA-1:0][DATA_WIDTH-1:0]     td;
      always_comb
        for (int j = 0; j < NA; j++) begin
          pp[j] = hf_v[j] && !hf_head[j] && !hf_tail[j];
          hp[j] = hf_v[j] && hf_head[j];
          tp[j] = hf_v[j] && !hf_head[j] && hf_tail[j];
          pd[j] = {hf_oc[j], hf_val[j]};
          hd[j] = {hf_tail[j], hf_oc[j], hf_val[j]};
          td[j] = hf_val[j];
        end
      ps_mq #(.W(OCW + DATA_WIDTH), .NP(NA), .D(QD)) PQ (.clk_i(clk_i), .rstn_i(rstn_i), .push_i(pp), .data_i(pd),
                                                         .pop_i(pq_pop), .valid_o(pq_v), .head_o(pq_h), .room_o(pq_room));
      ps_mq #(.W(OCW + DATA_WIDTH + 1), .NP(NA), .D(QD)) HQ (.clk_i(clk_i), .rstn_i(rstn_i), .push_i(hp), .data_i(hd),
                                                             .pop_i(hq_pop), .valid_o(hq_v), .head_o(hq_h), .room_o(hq_room));
      ps_mq #(.W(DATA_WIDTH), .NP(NA), .D(QD)) TQ (.clk_i(clk_i), .rstn_i(rstn_i), .push_i(tp), .data_i(td),
                                                   .pop_i(tq_pop), .valid_o(tq_v), .head_o(tq_h), .room_o(tq_room));
      // The reader stalls while a queue lacks room for two elements' spans (the one in flight and the next).
      assign stall = int'(pq_room) < 2 * NA || int'(hq_room) < 2 * NA || int'(tq_room) < 2 * NA;

      // The head merge: the lane before's partial (earlier columns) first. Head-only spans become H values (MQ), head-and-tail ones go on
      // (XQ) ahead of the tail-only ones, in column order.
      logic                  hmerge;
      logic [DATA_WIDTH-1:0] hm_val;
      if (k > 0) begin : G_HUP
        assign hmerge = hq_v && hl_v[k-1] && (hq_h[OCW+DATA_WIDTH] ? int'(xq_room) > 0 : int'(mq_room) > 0);
        assign hm_val = fold(hl_d[k-1], hq_h[DATA_WIDTH-1:0]);
        assign hl_pop[k-1] = hmerge;
      end else begin : G_HUP0
        assign hmerge = 1'b0;
        assign hm_val = '0;
      end
      assign hq_pop = hmerge;
      ps_mq #(.W(OCW + DATA_WIDTH), .NP(1), .D(QD)) MQ (.clk_i(clk_i), .rstn_i(rstn_i), 
          .push_i(hmerge && !hq_h[OCW+DATA_WIDTH]), .data_i({hq_h[OCW+DATA_WIDTH-1:DATA_WIDTH], hm_val}), .pop_i(mq_pop), .valid_o(mq_v),
          .head_o(mq_h), .room_o(mq_room));
      ps_mq #(.W(DATA_WIDTH), .NP(1), .D(QD)) XQ (.clk_i(clk_i), .rstn_i(rstn_i), .push_i(hmerge && hq_h[OCW+DATA_WIDTH]),
                                                  .data_i(hm_val), .pop_i(xq_pop), .valid_o(xq_v), .head_o(xq_h), .room_o(xq_room));
      // The +1 link out: the NHT head-and-tail partials first, then the NTO tail-only ones.
      logic [$clog2(NA+2)-1:0] ht_sent;
      always_ff @(posedge clk_i or negedge rstn_i)
        if (!rstn_i) ht_sent <= '0;
        else if (xq_pop || tq_pop) ht_sent <= (int'(ht_sent) == NHT + NTO - 1) ? '0 : ht_sent + 1'b1;  // a set's partials, then the next set's
      assign hl_v[k] = (int'(ht_sent) < NHT) ? xq_v : tq_v;
      assign hl_d[k] = (int'(ht_sent) < NHT) ? xq_h : tq_h;
      assign xq_pop  = (int'(ht_sent) < NHT) && xq_v && hl_pop[k];
      assign tq_pop  = (int'(ht_sent) >= NHT) && tq_v && hl_pop[k];

      // ── V: H values in canonical order: the NPL plain ones (column order), then the NHO merged heads (column order) ──
      logic [$clog2(OC+1)-1:0] vcnt;  // the set's H values taken
      logic                    v_half;  // the set's half of the result buffer
      logic                    vin_v;
      logic [OCW-1:0]          vin_oc;
      logic [DATA_WIDTH-1:0]   vin_val;
      logic                    vtake;
      logic                    vo_room;
      logic [NV-1:0][DATA_WIDTH-1:0] up;
      assign vin_v   = (int'(vcnt) < NPL) ? pq_v : mq_v;
      assign vin_oc  = (int'(vcnt) < NPL) ? pq_h[OCW+DATA_WIDTH-1:DATA_WIDTH] : mq_h[OCW+DATA_WIDTH-1:DATA_WIDTH];
      assign vin_val = (int'(vcnt) < NPL) ? pq_h[DATA_WIDTH-1:0] : mq_h[DATA_WIDTH-1:0];
      if (k >= V) begin : G_VUP
        assign up = vl_d[k-V];
        assign vl_pop[k-V] = vtake && NUP > 0;
      end else begin : G_VUP0
        assign up = '0;
      end
      // The +V link out: a one-entry register (the receiver pops it).
      logic                          vo_v;
      logic [NV-1:0][DATA_WIDTH-1:0] vo_d;
      assign vo_room = !vo_v || (k + V < NUM_LANES && vl_pop[k]);
      assign vtake = vin_v && (NUP == 0 || (k >= V && vl_v[k-V])) && (NDN == 0 || vo_room) && int'(cq_room) >= NV;
      assign pq_pop = vtake && int'(vcnt) < NPL;
      assign mq_pop = vtake && int'(vcnt) >= NPL;
      always_comb begin
        automatic int rlo;
        automatic int rhi;
        rlo = f_rlo(LROW);
        rhi = f_rhi(LROW);
        cp_v = '0;
        cp_d = '0;
        for (int j = 0; j < NV; j++) begin
          automatic int o;
          o = rlo + j;
          if (vtake && o <= rhi && LROW == f_endr(o)) begin
            automatic logic [DATA_WIDTH-1:0] v;
            v = (LROW == f_startr(o)) ? vin_val : fold(up[o - RLO], vin_val);
            cp_v[j] = 1'b1;
            cp_d[j] = {v_half, rank_of(o, int'(vin_oc)), v};
          end
        end
      end
      always_ff @(posedge clk_i or negedge rstn_i)
        if (!rstn_i) begin
          vcnt   <= '0;
          v_half <= 1'b0;
          vo_v   <= 1'b0;
        end else begin
          if (vtake) begin
            vcnt <= (int'(vcnt) == NVI - 1) ? '0 : vcnt + 1'b1;
            if (int'(vcnt) == NVI - 1) v_half <= !v_half;
          end
          if (vtake && NDN > 0) vo_v <= 1'b1;
          else if (k + V < NUM_LANES && vl_pop[k]) vo_v <= 1'b0;
        end
      always_ff @(posedge clk_i)  // no reset: read only with vo_v
        if (vtake && NDN > 0) begin
          automatic int rlo;
          automatic int rhi;
          rlo = f_rlo(LROW);
          rhi = f_rhi(LROW);
          for (int j = 0; j < NV; j++) begin
            automatic int o;
            o = rlo + j;
            if (o <= rhi && LROW != f_endr(o))
              vo_d[o - RLO_DN] <= (LROW == f_startr(o)) ? vin_val : fold(up[o - RLO], vin_val);
          end
        end
      assign vl_v[k] = vo_v;
      assign vl_d[k] = vo_d;
    end else begin : G_BLOCK
      // ── block lanes: whole rows; V accumulators per open window row (slot = window row mod NV) and column ──
      assign hl_v[k] = 1'b0;
      assign hl_d[k] = '0;
      if (k > 0) begin : G_HL0
        assign hl_pop[k-1] = 1'b0;
      end
      localparam int HB   = ACT ? w_first_holding(FR) : 0;         // head windows (started above the lane): [HB, HB + NH - 1]
      localparam int NH   = ACT ? w_above(FR) : 0;
      localparam int HEND = ACT ? head_end(FR, LR) : -1;           // the row their local parts end by
      localparam int NHT  = ACT ? head_through(FR, LR) : 0;        // head windows that go on below the lane
      localparam int NDN  = ACT ? w_below(LR) : 0;                 // windows going on below (the link vector's entries)
      localparam int OBS  = ACT ? w_first_holding(R1 + 1 > IN_ROWS - 1 ? IN_ROWS - 1 : R1 + 1) : 0;  // the receiver's head base
      logic                  vq_v, vq_pop;
      logic [RW+OCW+DATA_WIDTH-1:0] vq_h;
      logic [$clog2(QD+1)-1:0] vq_room;
      logic [NA-1:0]                         vp;
      logic [NA-1:0][RW+OCW+DATA_WIDTH-1:0]  vd;
      always_comb
        for (int j = 0; j < NA; j++) begin
          vp[j] = hf_v[j];
          vd[j] = {e_r, hf_oc[j], hf_val[j]};
        end
      ps_mq #(.W(RW + OCW + DATA_WIDTH), .NP(NA), .D(QD)) VQ (.clk_i(clk_i), .rstn_i(rstn_i), .push_i(vp), .data_i(vd),
                                                               .pop_i(vq_pop), .valid_o(vq_v), .head_o(vq_h), .room_o(vq_room));
      assign stall = int'(vq_room) < 2 * NA;
      logic [RW-1:0]         v_r;
      logic [OCW-1:0]        v_oc;
      logic [DATA_WIDTH-1:0] v_val;
      assign {v_r, v_oc, v_val} = vq_h;

      logic [DATA_WIDTH-1:0] vacc[NV][OC];
      logic [DATA_WIDTH-1:0] hs[NV][OC];   // head windows' local parts, by window row - HB
      /* verilator lint_off UNUSEDSIGNAL */  // lane 0 has no head windows
      logic [OC-1:0]         hs_rdy;       // every head window's local part of that column is in hs
      /* verilator lint_on UNUSEDSIGNAL */
      logic [DATA_WIDTH-1:0] ov[OC][NV];   // the outgoing vector per column, by window row - OBS
      logic [OC-1:0]         ov_loc, ov_mrg;  // its local entries / its merged head entries are in
      logic [OCW:0]          m_oc, s_oc;   // the next column to merge / to send
      logic                  vtake, mtake;
      logic                  v_half, m_half;  // the result buffer's half of V's set and of the merge's: the merge may be a set behind
      logic                  v_free;          // the element's column holds nothing of the set before that its row would overwrite
      // Merge: the lane before's vector for column m_oc with the head windows' local parts.
      logic [NV-1:0][DATA_WIDTH-1:0] up;
      if (k > 0) begin : G_UP
        assign up = vl_d[k-1];
        assign vl_pop[k-1] = mtake;
        assign mtake = NH > 0 && int'(m_oc) < OC && vl_v[k-1] && hs_rdy[m_oc[OCW-1:0]] && (NHT == 0 || !ov_mrg[m_oc[OCW-1:0]]) &&
                       int'(cq_room) >= 2 * NV && !vtake;  // one source of completions a cycle: the merge waits
      end else begin : G_UP0
        assign up = '0;
        assign mtake = 1'b0;
      end
      // hs_rdy falls as the merge takes the column and ov_loc / ov_mrg as its vector goes, so set, before those rows, they are the last set's.
      assign v_free  = !(NH > 0 && int'(v_r) <= HEND && hs_rdy[v_oc]) && !(NDN > 0 && int'(v_r) == LR && ov_loc[v_oc]);
      assign vtake   = vq_v && v_free && int'(cq_room) >= 2 * NV;
      assign vq_pop  = vtake;
      always_comb begin
        cp_v = '0;
        cp_d = '0;
        if (vtake) begin
          automatic int rlo;
          automatic int rhi;
          rlo = f_rlo(int'(v_r));
          rhi = f_rhi(int'(v_r));
          for (int j = 0; j < NV; j++) begin
            automatic int o;
            automatic logic first;
            automatic logic [DATA_WIDTH-1:0] v;
            o = rlo + j;
            first = int'(v_r) == f_startr(o) || int'(v_r) == FR;
            v = first ? v_val : fold(vacc[o % NV][v_oc], v_val);
            if (o <= rhi && int'(v_r) == f_endr(o) && f_startr(o) >= FR) begin
              cp_v[j] = 1'b1;
              cp_d[j] = {v_half, rank_of(o, int'(v_oc)), v};
            end
          end
        end else if (mtake) begin
          for (int j = 0; j < NV; j++) begin
            automatic int o;
            o = HB + j;
            if (j < NH && f_endr(o) <= LR) begin
              cp_v[j] = 1'b1;
              cp_d[j] = {m_half, rank_of(o, int'(m_oc)), fold(up[j], hs[j][m_oc[OCW-1:0]])};
            end
          end
        end
      end
      always_ff @(posedge clk_i)  // no reset: each entry is written before it is read in a set
        if (vtake) begin
          automatic int rlo;
          automatic int rhi;
          rlo = f_rlo(int'(v_r));
          rhi = f_rhi(int'(v_r));
          for (int j = 0; j < NV; j++) begin
            automatic int o;
            automatic logic first;
            automatic logic [DATA_WIDTH-1:0] v;
            automatic logic lastl;
            o = rlo + j;
            first = int'(v_r) == f_startr(o) || int'(v_r) == FR;
            v = first ? v_val : fold(vacc[o % NV][v_oc], v_val);
            lastl = int'(v_r) == f_endr(o) || int'(v_r) == LR;
            if (o <= rhi) begin
              if (!lastl) vacc[o % NV][v_oc] <= v;
              else if (f_startr(o) < FR) hs[o - HB][v_oc] <= v;
              else if (int'(v_r) != f_endr(o)) ov[v_oc][o - OBS] <= v;
            end
          end
        end else if (mtake)
          for (int j = 0; j < NV; j++) begin
            automatic int o;
            o = HB + j;
            if (j < NH && f_endr(o) > LR) ov[m_oc[OCW-1:0]][o - OBS] <= fold(up[j], hs[j][m_oc[OCW-1:0]]);
          end
      always_ff @(posedge clk_i or negedge rstn_i)
        if (!rstn_i) begin
          {hs_rdy, ov_loc, ov_mrg} <= '0;
          {v_half, m_half} <= '0;
          m_oc <= '0;
          s_oc <= '0;
        end else begin
          if (vtake && int'(v_r) == HEND) hs_rdy[v_oc] <= 1'b1;
          if (vtake && int'(v_r) == LR) ov_loc[v_oc] <= 1'b1;
          if (vtake && int'(v_r) == LR && int'(v_oc) == OC - 1) v_half <= !v_half;  // the set's last element
          if (mtake) begin
            hs_rdy[m_oc[OCW-1:0]] <= 1'b0;
            ov_mrg[m_oc[OCW-1:0]] <= 1'b1;
            m_oc <= (int'(m_oc) == OC - 1) ? '0 : m_oc + 1'b1;
            if (int'(m_oc) == OC - 1) m_half <= !m_half;
          end
          if (vl_v[k] && (k + 1 < NUM_LANES) && vl_pop[k]) begin
            ov_loc[s_oc[OCW-1:0]] <= 1'b0;
            ov_mrg[s_oc[OCW-1:0]] <= 1'b0;
            s_oc <= (int'(s_oc) == OC - 1) ? '0 : s_oc + 1'b1;
          end
        end
      // The +1 link out: column s_oc's vector once its local entries and (with head windows going through) its merged ones are in.
      assign vl_v[k] = NDN > 0 && int'(s_oc) < OC && ov_loc[s_oc[OCW-1:0]] && (NHT == 0 || ov_mrg[s_oc[OCW-1:0]]);
      always_comb for (int j = 0; j < NV; j++) vl_d[k][j] = ov[s_oc[OCW-1:0]][j];
    end
  end

  // The last lanes' links have no receiver.
  assign hl_pop[NUM_LANES-1] = 1'b0;
  for (genvar k = (ROWL ? NUM_LANES - V : NUM_LANES - 1); k < NUM_LANES; k++) begin : G_VL_END
    assign vl_pop[k] = 1'b0;
  end
endmodule
