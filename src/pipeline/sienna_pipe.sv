`timescale 1ns / 100ps

// One SIENNA pipeline on sienna_top's set contract: the mesh, the lane feed, the activation lanes, pooling and dropout; sienna_top holds COPIES of it.
// Its assertion messages say sienna_top, the module a design instantiates; sienna_top checks the host and output link widths.
module sienna_pipe #(
    parameter int    NUM_LANES         = 32,
    parameter int    N                 = 16,
    parameter int    TILE_SIZE         = 4,
    parameter int    HOST_WORDS        = N,  // words per host write, one matrix row; must divide N*N
    parameter int    COLLAPSE_K        = 1,  // 1: one full-depth mesh tile per output tile, N^2 PEs and no reduce
    parameter int    ACC_BANKS         = 4,  // mesh partial-sum banks per PE
    parameter int    RESULT_BANKS      = 4,  // mesh result banks
    parameter int    ACT_BANKS         = 2,  // activation banks, at least 2; sienna_top derives it from N, the lanes and the requantize latency
    parameter int    SETS_IN_FLIGHT    = 2 + 2 + ACC_BANKS + RESULT_BANKS + ACT_BANKS + 1,  // credits: every set the banks can hold (staging, operand, partial-sum, result, activation, pooling)
    parameter int    ID_W              = $clog2(SETS_IN_FLIGHT + 1),  // set id width; ids count accepted starts
    parameter int    WC_TILES          = 128,  // weight cache tiles in the mesh
    parameter int    WCTW              = $clog2(WC_TILES),
    parameter int    WCAW              = $clog2(WC_TILES * N * N),
    parameter int    SRAM_DEPTH        = N * N,
    parameter int    FIFO_DEPTH        = N * N,
    parameter int    ADDR_LINES        = $clog2(FIFO_DEPTH),
    parameter int    CONTROL_WIDTH     = 3,  // activation: 001 SELU, 010 sigmoid, 011 tanh, 100 ReLU, 101 linear
    parameter int    IN_ROWS           = 16,
    parameter int    IN_COLS           = 16,
    parameter int    POOL_H            = 2,
    parameter int    POOL_W            = 2,
    parameter int    STRIDE_ROWS       = 2,
    parameter int    STRIDE_COLS       = 2,
    parameter int    PADDING           = 1,
    parameter int    PACK_ENTRIES      = 8,  // distinct activation / int8 output settings one packed set may mix; entry 0 is the per-set ports
    parameter int    DROPOUT_P_PERCENT = 50,
    parameter int    LFSR_WIDTH        = 32,
    parameter int    LINK_STAGES       = 0,  // register stages on the host, staging, result and output links (L0, L1, L3, L9); the write buses and the completion get as many as the put
    parameter int    OUT_MAX           = 64,  // the most L9 credits a downstream consumer may grant per lane
    parameter int    OUT_CRW           = 1,   // L9 credit width
    parameter int    LANE_OUT_SLOTS    = 32,  // the collector's L5 slots per lane: one barrel group; below K (32) a lane can never start (a_l5_starved)
    parameter int    DESC_SHARE        = 8    // C14: lanes per descriptor table (gpnae_desc_tab); 1 gives each lane its own
) (
    input logic clk_i,
    input logic rstn_i,

    credit_link_if.consumer         host,  // L0: a put per set, data its sideband (sienna_set_side.svh); credits are free staging banks, withheld while SETS_IN_FLIGHT sets are in flight
    input logic [N-1:0][sienna_fmt_pkg::ACC_DATA_WIDTH-1:0] bias_i,  // with the put: added to column c when the sideband's bias_valid is set; float builds: the row widened to fp32 bits
    credit_link_if.consumer         wc_region[2],  // L2, to the mesh: a put opens a fill of that cache region; its credit returns once the fill's last set is broadcast
    input logic                     wc_write_enable_i,  // weight cache write of north_write_data_i at word wc_write_addr_i
    input logic [WCAW-1:0]          wc_write_addr_i,
    input logic                     north_write_enable_i,
    input logic [HOST_WORDS-1:0][sienna_fmt_pkg::DATA_WIDTH-1:0] north_write_data_i,
    input logic                     north_write_reset_i,
    input logic                     west_write_enable_i,
    input logic [HOST_WORDS-1:0][sienna_fmt_pkg::DATA_WIDTH-1:0] west_write_data_i,
    input logic                     west_write_reset_i,
    input logic                     coef_wr_i,  // the lanes' coefficient memory load path, while they are idle (gpnae_pkg's map)
    input logic [8:0]               coef_addr_i,
    input logic [31:0]              coef_data_i,
    output logic                    coef_ready_o,  // no set in the pipeline and every lane idle: a load path write is taken

    credit_link_if.producer         out[NUM_LANES],  // L9: lane k's pooled, dropped-out results, one word per put, while the consumer's credit is held
    // L9 lanes drift apart by up to a set's windows (pool_stream emits each lane's own windows in its order) + the L9 slots: a consumer must
    // not make one lane's credits wait on another lane's later windows.

    output logic pipeline_complete_o,  // with the put of a set's last word
    output logic [ID_W-1:0] done_set_id_o,  // id of the set pipeline_complete_o reports
    output logic systolic_busy_o,
    output logic gpnae_busy_o,
    output logic maxpool_busy_o,
    output logic dropout_busy_o
);

  // The build's widths, from the define through sienna_fmt_pkg: no parameter can disagree with the mesh's.
  localparam int DATA_WIDTH        = sienna_fmt_pkg::DATA_WIDTH;  // every word: operands, results, activations
  localparam int ACC_DATA_WIDTH    = sienna_fmt_pkg::ACC_DATA_WIDTH;  // sums and bias: int32 in int8, fp32 in every float format
  localparam int RESULT_DATA_WIDTH = sienna_fmt_pkg::RESULT_DATA_WIDTH;  // mesh result words: int32 in int8, DATA_WIDTH in floats

  localparam int GPNAE_ADDR_LINES = 5;
  localparam int GPNAE_CTRL_WIDTH = 3;
  localparam int GPNAE_FIFO_DEPTH = 2 ** GPNAE_ADDR_LINES;
  // Work is split evenly across the lanes rather than filling each to its FIFO depth. With
  // 8 lanes those coincide (256/8 = 32 = GPNAE_FIFO_DEPTH), which is why the old code could use
  // the depth directly; at any other lane count it would leave the later lanes empty and index
  // gpnae_out_mem past its end.
  localparam int PER_LANE = SRAM_DEPTH / NUM_LANES;

  localparam int SEED_POS[5] = '{7, 9, 11, 27, 31};  // 0x85EBCA6B in signed digits: these + terms, the - terms below (12 terms, not the binary 18)
  localparam int SEED_NEG[7] = '{0, 2, 4, 14, 18, 20, 25};
  localparam int FCNT_W = $clog2(PER_LANE + 1);  // what fill_count/done_count actually range over
  // A lane's share longer than its FIFO (N64 and beyond with 32 lanes): the set streams into the lanes (option (b), Soham 2026-11-24). The
  // stage grants the first L3_INIT beats at once, as it grants a whole set otherwise, then one a cycle as every lane has room; the lanes
  // start a group with K words waiting (gpnae EARLY_START). Off at every shorter share, so those builds are unchanged.
  localparam bit LANE_STREAM = PER_LANE > GPNAE_FIFO_DEPTH;
  localparam int L3_INIT = LANE_STREAM ? GPNAE_FIFO_DEPTH : PER_LANE;  // beats granted at a set's start
  localparam int OUTW = (FCNT_W > GPNAE_ADDR_LINES + 1) ? FCNT_W : GPNAE_ADDR_LINES + 1;  // lane_outst: up to a whole share
  localparam int TOT_W = $clog2(SRAM_DEPTH + 1);

  localparam int FIFO2_DEPTH = 16;
  // A 1x1 window with stride 1 and no padding is the identity: windows skip FIFO2 and maxpool and go straight to dropout.
  localparam bit POOL_BYPASS = (POOL_H == 1) && (POOL_W == 1) && (STRIDE_ROWS == 1) && (STRIDE_COLS == 1) && (PADDING == 0);
  localparam int MP_WIN = POOL_H * POOL_W;  // a maxpool window's elements, granted at once on L8
  localparam int MP_CRW = $clog2(MP_WIN + 1);
  localparam int MP_AHEAD = 2;  // windows maxpool grants ahead, so FIFO2 streams one element a cycle
  localparam int LANE_K = 32;
  // A copy of gpnae_pkg::lane_join (this file once compiled ahead of the package): sets per barrel group, ceil((LOOP + 1) / n) capped at K / n and the FIFO's.
  function automatic int join_of(input int n, input int k, input int fifo, input int loop);
    int j;
    if (n <= 0 || n >= k) return 1;
    j = (loop + n) / n;
    if (j > k / n) j = k / n;
    if (j > fifo / n) j = fifo / n;
    if (j < 1) j = 1;
    return j;
  endfunction
  localparam int JOIN = join_of(PER_LANE, LANE_K, GPNAE_FIFO_DEPTH, sienna_fmt_pkg::HORNER_STEP_LATENCY);  // gpnae's K: a lane starts a group only with this many L5 credits

  localparam int POOL_OUT_ROWS = (IN_ROWS + 2 * PADDING - POOL_H) / STRIDE_ROWS + 1;
  localparam int POOL_OUT_COLS = (IN_COLS + 2 * PADDING - POOL_W) / STRIDE_COLS + 1;
  localparam int MAXPOOL_OUT_COUNT = POOL_OUT_ROWS * POOL_OUT_COLS;

  localparam int NUM_IDS = 1 << ID_W;  // more ids than sets in flight, so ids in flight never repeat
  localparam int CRW = $clog2(SETS_IN_FLIGHT + 1);
  localparam int PEW = $clog2(PACK_ENTRIES);
  localparam int LGN = $clog2(N);
  localparam int AM_AW = $clog2(ACT_BANKS * SRAM_DEPTH);  // the activation banks' word address
  localparam int ABW = (ACT_BANKS > 2) ? $clog2(ACT_BANKS) : 1;  // an activation bank's number
  localparam int L6W = $clog2(ACT_BANKS + 1);  // the L6 counters: up to ACT_BANKS banks
  localparam int STG_W  = WCTW + 7;  // the mesh's staging sideband
  localparam int L3_W   = NUM_LANES * RESULT_DATA_WIDTH + 3;  // a result beat: {packed, last, first, one word per lane}
  localparam int L3_CRW = $clog2(PER_LANE + 1);  // a set's beats granted in one cycle
  localparam int BUS_STAGES = 2 * LINK_STAGES;  // rows, cache writes and bias pass as many stages as the put (L0 then L1)
  localparam int BUS_W = 5 + 2 * HOST_WORDS * DATA_WIDTH + WCAW + N * ACC_DATA_WIDTH;
  localparam int L5W = $clog2(LANE_OUT_SLOTS + 1);
  localparam int L5_MAX = (LANE_OUT_SLOTS > LANE_K) ? LANE_OUT_SLOTS : LANE_K;  // the lane's out counter; never below K, which it checks
  localparam int NUM_GROUPS = (MAXPOOL_OUT_COUNT + NUM_LANES - 1) / NUM_LANES;  // the window dispatcher's groups
  localparam int ADV_R = NUM_LANES / POOL_OUT_COLS;  // rows and columns a lane moves by per group of windows
  localparam int ADV_C = NUM_LANES % POOL_OUT_COLS;

  `include "sienna_set_side.svh"
  localparam int SIDE_W = $bits(set_side_t);

  // Activation stage: read a mesh result into FIFO1, fill the lanes, write gpnae_out_mem.
  // A partial set is summed in the mesh's PEs and leaves no result; it passes this stage in G_IDLE as a null.
  typedef enum logic [1:0] {G_IDLE, G_FEED, G_LATCH, G_ROUND} g_state_t;
  // Pooling stage: dispatch (identity) or stream (pool_stream) the set, then wait for dropout to drain.
  typedef enum logic [1:0] {P_IDLE, P_DISPATCH, P_WAIT} p_state_t;

  // A packed set's lanes each take one column: N must divide the lanes; the mesh packs only collapsed; pooling must be the identity.
  function automatic logic [PEW-1:0] ent_of(input logic [N/2-1:0][PEW-1:0] map, input logic [2:0] sh, input int col);
    return (sh == '0) ? map[0] : map[col >> (LGN - int'(sh))];
  endfunction
  // 3:2 compressor: a + b + c == sum + carry.
  function automatic logic [63:0] seed_csa(input logic [31:0] a, input logic [31:0] b, input logic [31:0] c);
    return {a ^ b ^ c, ((a & b) | (a & c) | (b & c)) << 1};
  endfunction
  // x * 0x85EBCA6B mod 2^32 as four words that sum to it: the signed-digit terms (x << i, ~(x << i) for a - term, its +1s as the row 7)
  // through three levels of 3:2 compressors, 13 -> 9 -> 6 -> 4; seed_mul_add finishes it.
  function automatic logic [127:0] seed_mul_rows(input logic [31:0] x);
    logic [31:0] l0[13], l1[9], l2[6];
    for (int i = 0; i < 5; i++) l0[i] = x << SEED_POS[i];
    for (int i = 0; i < 7; i++) l0[5+i] = ~(x << SEED_NEG[i]);
    l0[12] = 32'd7;
    for (int i = 0; i < 4; i++) {l1[2*i], l1[2*i+1]} = seed_csa(l0[3*i], l0[3*i+1], l0[3*i+2]);  // 13 -> 9
    l1[8] = l0[12];
    for (int i = 0; i < 3; i++) {l2[2*i], l2[2*i+1]} = seed_csa(l1[3*i], l1[3*i+1], l1[3*i+2]);  // 9 -> 6
    return {seed_csa(l2[0], l2[1], l2[2]), seed_csa(l2[3], l2[4], l2[5])};  // 6 -> 4
  endfunction
  // The four words to two: 4 -> 3 -> 2; their one carry add is the next stage's.
  // The four words' sum, begun: 4 -> 3 -> 2, then the low 16 bits' add with its carry and the high 16 for either carry, as
  // {lo[16:0], hi0[15:0], hi1[15:0]}; the next stage only selects the high half.
  function automatic logic [48:0] seed_mul_part(input logic [127:0] r);
    logic [63:0] sc;
    logic [16:0] lo;
    logic [15:0] hi0;
    sc  = seed_mul_two(r);
    lo  = {1'b0, sc[47:32]} + {1'b0, sc[15:0]};
    hi0 = sc[63:48] + sc[31:16];
    return {lo, hi0, hi0 + 16'd1};
  endfunction
  // seed_mul_part from the two words already compressed, over two stages of byte adds (DC builds these adders as ripples: 16 bits
  // in one stage were the tops' 1.22-1.26 ns). Stage a: each byte's sum, the high bytes for either carry, as
  // {lo_l[8:0], lo_h0[8:0], lo_h1[8:0], hi_l0[8:0], hi_l1[8:0], hi_h0[7:0], hi_h1[7:0]} (hi_l1 the low byte of hi0 + 1).
  function automatic logic [61:0] seed_part_a(input logic [63:0] sc);
    logic [8:0] lo_l, lo_h0, lo_h1, hi_l0, hi_l1;
    logic [7:0] hi_h0, hi_h1;
    lo_l  = {1'b0, sc[39:32]} + {1'b0, sc[7:0]};
    lo_h0 = {1'b0, sc[47:40]} + {1'b0, sc[15:8]};
    lo_h1 = {1'b0, sc[47:40]} + {1'b0, sc[15:8]} + 9'd1;
    hi_l0 = {1'b0, sc[55:48]} + {1'b0, sc[23:16]};
    hi_l1 = {1'b0, sc[55:48]} + {1'b0, sc[23:16]} + 9'd1;
    hi_h0 = sc[63:56] + sc[31:24];
    hi_h1 = sc[63:56] + sc[31:24] + 8'd1;
    return {lo_l, lo_h0, lo_h1, hi_l0, hi_l1, hi_h0, hi_h1};
  endfunction
  // Stage b: the carry selects, giving seed_mul_part's {lo[16:0], hi0[15:0], hi1[15:0]}.
  function automatic logic [48:0] seed_part_b(input logic [61:0] a);
    logic [8:0] lo_l, lo_h0, lo_h1, hi_l0, hi_l1;
    logic [7:0] hi_h0, hi_h1;
    {lo_l, lo_h0, lo_h1, hi_l0, hi_l1, hi_h0, hi_h1} = a;
    return {lo_l[8] ? lo_h1 : lo_h0, lo_l[7:0], hi_l0[8] ? hi_h1 : hi_h0, hi_l0[7:0], hi_l1[8] ? hi_h1 : hi_h0, hi_l1[7:0]};
  endfunction
  // The lane seed from a seed_mul_part result: the high half's select, the fold, the all-zero LFSR state replaced.
  function automatic logic [LFSR_WIDTH-1:0] seed_fold(input logic [48:0] part);
    logic [31:0] m;
    logic [LFSR_WIDTH-1:0] x;
    m = {part[48] ? part[15:0] : part[31:16], part[47:32]};
    x = LFSR_WIDTH'(m ^ (m >> 16));
    return (x == '0) ? '1 : x;
  endfunction
  function automatic logic [63:0] seed_mul_two(input logic [127:0] r);
    logic [31:0] s1, c1;
    {s1, c1} = seed_csa(r[127:96], r[95:64], r[63:32]);
    return seed_csa(s1, c1, r[31:0]);
  endfunction
  function automatic logic is_byp_code(input logic [CONTROL_WIDTH-1:0] c);
    return (c == CONTROL_WIDTH'(3'b100)) || (c == CONTROL_WIDTH'(3'b101));
  endfunction
  // Lane k's element i goes to this entry of the activation bank: k * PER_LANE + i along a row, or for a packed set element i down column k % N.
  function automatic logic [AM_AW-1:0] am_entry(input logic [ABW-1:0] bank, input int k, input int i, input logic pk);
    return AM_AW'(int'(bank) * SRAM_DEPTH + (pk ? ((k / N) * PER_LANE + i) * N + k % N : k * PER_LANE + i));
  endfunction
  // The banks are used in turn: the fill and the dispatcher each step to the next one.
  function automatic logic [ABW-1:0] next_bank(input logic [ABW-1:0] b);
    return (int'(b) == ACT_BANKS - 1) ? '0 : b + 1'b1;
  endfunction

  // ── The stages' state and the set bookkeeping ──
  g_state_t g_state;
  p_state_t p_state;
  logic host_accept, g_accept, g_done, p_accept, p_release, pool_done;
  // g_done: the stage may take the next set; bank_done: bank bank_sel holds a whole set (later than g_done for an int8 ReLU or linear set).
  logic bank_done, byp_all_in, rq_drain;
  logic [ABW-1:0] bank_sel;
  logic lane_v;  // a beat for the fill counters and the lanes
  logic byp_wr;  // int8: a ReLU or linear beat to write
  logic [ABW-1:0] byp_bank;  // and its bank
  logic byp_pack;  // int8: the draining beat's set was packed
  logic [FCNT_W-1:0] byp_idx;  // its element within each lane's block
  logic hold_done;  // int8: a hold set's last beat is in hold_mem: its L6 reservation goes back, pooling may pass it
  logic fill_add;  // int8: the fill beat this cycle came through add_lanes
  logic [ACT_BANKS-1:0] act_full;  // per activation bank: a finished activation not yet dispatched
  logic [ABW-1:0] act_wr, act_rd;  // bank the lanes write, bank the dispatcher reads
  int act_wr_base, act_rd_base;
  logic [CRW-1:0] sets_out;  // sets put and not yet complete
  logic [CRW-1:0] l0_out;  // host credits granted and not yet put
  logic entry_full;  // SETS_IN_FLIGHT sets are in flight or granted: the entry withholds credits
  logic [CRW-1:0] mesh_sets;  // accepted sets the activation stage has not taken yet
  logic [ID_W-1:0] g_next_id, g_set_id, p_next_id, p_set_id, host_next_id;
  logic [ID_W-1:0] g_next_id1;  // g_next_id + 1
  logic g_nx_accum;  // set_accum[g_next_id], kept as a register: the id's mux into g_accept / g_null_done -> gp_sets was int8's plain-clock
                     // path (g_next_id -> gp_sets, 0.958 ns at 398414f N8 T4), and it widens with NUM_IDS
  // Dropout mode and seed travel with each set, indexed by its id, so sets in flight keep their own.
  logic                  set_train[NUM_IDS];
  logic                  p_train;  // set_train[p_set_id] as a register, loaded with p_set_id: dropout's mode in every lane (the select by
                                   // p_set_id into each lane's scale enable and output mux was the fp32 top's DROPOUT, 0.94 ns at ee4faf2)
  logic [LFSR_WIDTH-1:0] set_seed [NUM_IDS];
  logic                  set_accum[NUM_IDS];  // the set is a partial sum: accumulate it, output nothing
  logic set_hold[NUM_IDS], set_add[NUM_IDS];  // int8 residual: a hold set, an add set
  logic g_hold, g_add;  // the activation stage's set is a hold set, an add set
  logic [2:0] set_pack[NUM_IDS];  // each set's pack shift, block map and table activations (entry 0 = the set's own)
  logic [N/2-1:0][PEW-1:0] set_map[NUM_IDS];
  logic [PACK_ENTRIES-1:0][CONTROL_WIDTH-1:0] set_ents[NUM_IDS];
  logic [PACK_ENTRIES-1:0][CONTROL_WIDTH-1:0] g_ents;  // the activation stage's copy of its set's entry codes, taken at g_accept
  logic [1:0] set_tier[NUM_IDS];  // each set's accuracy tier
  logic [1:0] g_tier;  // the activation stage's copy, taken at g_accept
  logic g_pack;  // the activation stage's set is packed
  logic [PEW-1:0] lane_ent[NUM_LANES];  // the entry each lane uses for that set
  logic [PEW-1:0] p_lane_ent[NUM_LANES];  // and each pooling lane for the pooled set
  logic [CONTROL_WIDTH-1:0] lane_act[NUM_LANES];
  logic act_bypass;  // every lane's code is ReLU or linear: the set's set_byp, taken at g_accept with g_ents
  logic set_byp[NUM_IDS];  // each set's bypass flag, found as the set arrives, so no cycle of the stage runs the lanes' AND
  logic side_byp;  // the arriving set's: every lane's entry code is ReLU or linear
  // ── Lane sets overlap (#3a-1): a lane's barrel group may run several sets ──
  // gpnae's set mode: a lane set puts PER_LANE words per lane, the last flagged, and a group takes up to LANE_K / PER_LANE whole sets; it
  // starts with JOIN of them (enough to fill the barrel's round of LOOP + 1 slots, which a set of a few words left mostly empty), or fewer
  // when no such set is coming (lane_flush). A group's sets share one control word, tier and parameter word: a set joins the lane set put
  // before it only where those are equal (set_join), and one that does not is granted only once every lane has taken all its words
  // (lanes_clear). The lanes' control is registered (ln_*) and loads only while the stage holds a lane set, so ReLU, linear, hold and partial
  // sets pass meanwhile. A lane set leaves the stage once its words are in; the collector queue (cq_*: one entry per lane set, each with its
  // reserved bank) writes each lane's results into its set's bank and completes the banks in order.
  logic set_lane[NUM_IDS], set_join[NUM_IDS];  // per id: the set runs the lanes; it may share their groups with the set put before it
  logic side_lane, side_join;  // the arriving set's
  logic pv_lane, pv_resid;  // the previous put: a lane set; a hold or add set
  logic [PACK_ENTRIES-1:0][CONTROL_WIDTH-1:0] pv_act;
  logic [N/2-1:0][PEW-1:0] pv_map;
  logic [2:0] pv_shift;
  logic [1:0] pv_tier;
  sienna_fmt_pkg::lane_entry_t [PACK_ENTRIES-1:0] pv_entry;
  logic g_nx_lane, g_nx_join;  // set_lane / set_join[g_next_id], kept as registers as g_nx_accum is
  logic lanes_clear;  // every lane has taken every word put to it, and none is on its way
  logic lane_flush;  // no lane set that may join the lanes' queued sets is coming: they start their groups with what they hold
  logic rq_lane_pend;  // int8: a lane beat is still in requantize or add_lanes
  logic ln_load;  // the stage holds a lane set: the lanes' control registers take its words
  logic [NUM_LANES-1:0][GPNAE_CTRL_WIDTH-1:0] ln_ctrl;  // the lanes' control word and tier, registered
  logic [1:0] ln_tier;
  logic lane_put;  // a beat into the lanes (L4)
  logic [FCNT_W-1:0] lf_cnt;  // the lane words of the set being put: L4's last flag at PER_LANE
  logic [ABW-1:0] cq_bank[ACT_BANKS];  // the collector queue: each lane set's bank and packing, from its accept
  logic [ACT_BANKS-1:0] cq_pack, cq_v;
  logic [NUM_LANES-1:0] cq_ld[ACT_BANKS];  // the lanes that returned all of the entry's results
  logic [ABW-1:0] cq_wr, cq_rd;
  logic [ABW-1:0] cq_hp[NUM_LANES];  // per lane: the entry its next result belongs to
  logic [FCNT_W-1:0] cq_d[NUM_LANES];  // and its index there
  logic cq_push, cq_fire, byp_done;  // a lane set accepted; the oldest lane set's results all in; a ReLU, linear (or float bypass) bank full
  logic [CRW-1:0] gp_sets;  // sets past the activation stage and not yet complete; pooling takes them in id order
  logic g_null_done;  // a partial set, summed in the PEs, passes with no result and no activation bank
  logic complete_q;
  logic set_complete;  // a set completes this cycle, with its last word into the output register
  logic [ID_W-1:0] set_done_id;
  logic streaming_complete;  // every lane's windows of the pooled set are out of dropout
  // int8: the requantize and GPNAE parameters of the set the activation stage holds (g_*); p_zp: dropout's drop value for the pooled set.
  sienna_fmt_pkg::requant_scale_t [N-1:0] g_scale;  // per output channel: the requantize scale
  sienna_fmt_pkg::lane_entry_t [NUM_LANES-1:0] g_lane;  // per lane: its column block's entry
  logic [NUM_LANES-1:0][7:0]  g_zp, g_zout, p_zp;  // per lane: its entry's zero points; p_zp the pooled set's drop value
  logic [NUM_LANES-1:0][15:0] g_mx;
  logic [NUM_LANES-1:0][4:0]  g_shx;
  logic [NUM_LANES-1:0][23:0] g_mout;
  logic [NUM_LANES-1:0][5:0]  g_shout;
  sienna_fmt_pkg::lane_params_t [NUM_LANES-1:0] g_par, g_par_q;  // per lane: the bundle gpnae takes, and its register (timing: the entry select and the ADD's zero point mux stay out of the lane's rescale stage; the first element reaches a lane five cycles after g_accept, the bundle one)
  sienna_fmt_pkg::add_params_t g_add_w;  // the activation stage's set's ADD words
  logic [7:0] g_add_zpo;  // its ADD's output zero point, the lanes' input zero point (P-3)
  // ── The activation banks (act_mem): a write port per lane for the fill or the requantized bypass beat and one per lane for the L5 collector,
  // a combinational read port per pooling lane ──
  logic fill_v;  // the parallel lane fill's beat
  logic [NUM_LANES-1:0][DATA_WIDTH-1:0] fill_d;
  logic [NUM_LANES-1:0][DATA_WIDTH-1:0] fill_w;  // the float bypass fill's words: ReLU drops a negative word to +0
  logic fill_wr;
  logic [2*NUM_LANES-1:0] am_we, am_we_q;  // the write ports, and their register ahead of the banks (the fill's code mux and ReLU into the 64-port write mux was the bf16 top's path)
  logic [2*NUM_LANES-1:0][AM_AW-1:0] am_waddr, am_waddr_q;
  logic [2*NUM_LANES-1:0][DATA_WIDTH-1:0] am_wdata, am_wdata_q;
  logic [2*NUM_LANES-1:0][ABW-1:0] am_wbank, am_wbank_q;  // each write port's bank and the element's index in its lane's block: the
  logic [2*NUM_LANES-1:0][FCNT_W-1:0] am_widx, am_widx_q;  // identity build's per-lane banks address by these (G_ACT_LANES)
  logic [FCNT_W-1:0] am_ridx_n;  // identity build: the block index every pooling lane reads next cycle (its own block, in order)
  logic [ABW-1:0] am_rbank_n;  // and the bank
  logic bank_done_q;  // bank_done a cycle on, when its last word is in the bank
  logic [ABW-1:0] bank_sel_q;
  logic [NUM_LANES-1:0][AM_AW-1:0] am_raddr;  // the current position's addresses (checked against the word read)
  logic [NUM_LANES-1:0][AM_AW-1:0] am_raddr_n;  // next cycle's: the synchronous read's
  logic                            am_re_n;  // the dispatcher reads next cycle
  logic [NUM_LANES-1:0][DATA_WIDTH-1:0] am_rdata;
  // ── The mesh's result beats and status ──
  logic [NUM_LANES-1:0][RESULT_DATA_WIDTH-1:0] wide_rd_data;  // a result beat: element k of lane k's block; int32 sums in int8, narrowed sums in floats
  logic                                 wide_rd_valid;  // a result beat arrives on L3
  logic                  systolic_mult_complete;
  logic north_queue_empty, west_queue_empty;
  // ── The links: L0 host, L1 staging, L3 results, L6 activation bank; the write buses beside them ──
  logic live;  // out of reset for a cycle: no consumer here advertises before it
  logic drained;  // the pipeline has been empty a while: every internal link must hold all its credits (set in the checks)
  set_side_t side;  // the put's sideband
  logic [1:0] l1_cnt;  // staging credits held here or passed to the host and not yet spent
  logic l0_grant;
  logic [BUS_W-1:0] bus_in, bus_out;
  logic m_north_we, m_west_we, m_north_rst, m_west_rst, m_wc_we;
  logic [HOST_WORDS-1:0][DATA_WIDTH-1:0] m_north, m_west;
  logic [WCAW-1:0] m_wc_addr;
  logic [N-1:0][ACC_DATA_WIDTH-1:0] m_bias;
  logic l3_armed;  // beats granted for a set the stage has not taken yet
  logic l3_grant, l6_room, rq_room;
  logic l4_room;  // every lane holds L3_INIT words of L4 credits (a whole set's, or the FIFO's when the set streams)
  logic l3_more;  // LANE_STREAM: one more of the set's beats granted this cycle
  logic [FCNT_W-1:0] l3_owed;  // LANE_STREAM: the set's beats not granted yet
  logic [GPNAE_ADDR_LINES:0] l3_pend;  // LANE_STREAM: beats granted to a lane set and not yet put to the lanes
  logic l3_first, l3_last, l3_pk;
  logic g_fed;  // a beat of the stage's set has arrived
  logic [L6W-1:0] l6_cnt;  // banks the activation stage may fill
  logic [L6W-1:0] l6_rsv;  // of those, reserved by a grant whose set has not filled its bank yet
  logic [L6W-1:0] l6_owed;  // pooling's advertisement still to send
  logic l6_credit;
  // ── The backend lanes: L4 in, L5 out, the fill and collect counters ──
  logic [      DATA_WIDTH-1:0] gpnae_signal_i     [NUM_LANES];  // L4: the word put to lane k
  logic                        gpnae_wr_en        [NUM_LANES];  // L4 put
  logic                        gpnae_last         [NUM_LANES];  // L4: the set's last word for the lane
  logic [GPNAE_CTRL_WIDTH-1:0] gpnae_ctrl         [NUM_LANES];
  logic [      DATA_WIDTH-1:0] gpnae_result       [NUM_LANES];  // L5 data
  logic                        gpnae_done         [NUM_LANES];  // L5 put
  logic                        fifo2_wr_valid     [NUM_LANES];  // L7 put (with a 1x1 pool, dropout's input)
  logic                        fifo2_rd_ready     [NUM_LANES];  // FIFO2 pops: an L8 put
  logic [      DATA_WIDTH-1:0] fifo2_wr_data      [NUM_LANES];
  logic [      DATA_WIDTH-1:0] byp_data           [NUM_LANES];  // with a 1x1 pool: the dispatched word, straight to dropout
  logic [       NUM_LANES-1:0] byp_valid;
  logic [      DATA_WIDTH-1:0] fifo2_rd_data      [NUM_LANES];
  logic                        fifo2_rd_valid     [NUM_LANES];
  logic                        maxpool_out_valid  [NUM_LANES];  // a window's result into dropout
  logic                        dropout_in_valid   [NUM_LANES];
  logic [      DATA_WIDTH-1:0] dropout_data_in    [NUM_LANES];
  logic                        dropout_valid_out  [NUM_LANES];
  logic [          FCNT_W-1:0] fill_count         [NUM_LANES];
  logic                        load_finalized     [NUM_LANES];
  logic [          FCNT_W-1:0] fill_count_n       [NUM_LANES];
  logic                        load_finalized_n   [NUM_LANES];
  logic                        gpnae_last_n       [NUM_LANES];
  logic                        gpnae_wr_en_n      [NUM_LANES];
  logic [      DATA_WIDTH-1:0] gpnae_signal_n     [NUM_LANES];
  logic [$clog2(FIFO2_DEPTH):0] fifo2_count[NUM_LANES];
  logic [GPNAE_ADDR_LINES:0] l4_cnt[NUM_LANES];  // L4 credits the stage holds per lane
  logic                      l4_cr [NUM_LANES];  // L4 credit, lane to stage
  logic                      l5_cr [NUM_LANES];  // L5 credit, collector to lane
  logic [L5W-1:0]            l5_owed[NUM_LANES];  // the collector's advertisement still to send
  logic [L5W-1:0]            l5_out[NUM_LANES];  // L5 credits the lane holds
  logic [NUM_LANES-1:0][OUTW-1:0] lane_outst;  // words put to a lane whose results are not back
  logic [NUM_LANES-1:0][FCNT_W-1:0] l4_n;  // L4 puts per lane for the stage's set
  logic [NUM_LANES-1:0] l5_want;  // the lane's result is due: the stage holds its set and not all results are in
  logic [NUM_LANES-1:0] lane_idle;  // each lane's idle_o
  // C14: the lanes' descriptor and tail-set tables, one per DESC_SHARE lanes (every lane takes the same load-path writes, so one copy serves
  // the group; each lane copies its group's rows as the group starts). A table takes a write only while every lane it serves is idle, as
  // each lane's own words do (coef_ready_o already holds the host until every lane is).
  localparam int DT_SHARE = (DESC_SHARE < 1) ? 1 : (DESC_SHARE > NUM_LANES) ? NUM_LANES : DESC_SHARE;
  localparam int DT_N     = (NUM_LANES + DT_SHARE - 1) / DT_SHARE;
  gpnae_pkg::desc_t dt_desc[DT_N][gpnae_pkg::NUM_TIERS][gpnae_pkg::NUM_DESC];
  gpnae_pkg::tail_t dt_tail[DT_N][gpnae_pkg::NUM_TIERS];
  // L7 (L9 through dropout with a 1x1 pool): the dispatcher's words into each pooling lane, a credit counter per lane.
  logic [15:0]               pin_cnt[NUM_LANES];
  logic                      pin_cr [NUM_LANES];
  logic [NUM_LANES-1:0]      pin_room;  // the lane takes the next dispatched word: a credit beyond the put now in flight
  // Dropout's lane seeds: the id pooling will accept next, and its seed registered (stage 1 of three).
  logic p_null;  // the pooling stage passes a partial or hold set this cycle
  // The lane seeds are mixed when an id's seed is written (host_accept), not when it is read, and kept per lane and id (lane_tab in each
  // lane): the multiply then takes six shallow stages long before its use (four tight ones before the reseed were the tops' worst, 1.09-1.22
  // ns). sw_* carry a written seed and its id to the lanes' write pipelines.
  localparam int SW_LAT = 7;  // host_accept to the lane table's write
  logic [SW_LAT-1:0] sw_v;
  logic [ID_W-1:0]   sw_id[SW_LAT];
  logic [31:0]       sw_seed;
  logic [ID_W-1:0]   sa_src[NUM_IDS];  // per id: the id whose seed it takes (its own, or the next where it is a partial or hold set)
  // seed_tab: every lane's mixed seed per id, one 1024-bit row per id, in a mem_array (a stub in the ideal-memory flows, a macro later):
  // written by the lanes' write pipelines together, read at the two ids pooling may take next (sync read), then chosen a cycle later.
  logic [NUM_LANES*LFSR_WIDTH-1:0]       seed_wd;  // the row being written: lane g's seed at g*LFSR_WIDTH
  logic [1:0][NUM_LANES*LFSR_WIDTH-1:0]  seed_rd;  // the rows of the id pooling accepts next and of the one after
  logic [1:0][ID_W-1:0]                  seed_ra;
  logic                                  seed_rsel_q;  // the second row: an accept or a pass, registered beside the read
`ifndef SYNTHESIS
  logic [31:0] seed_after[NUM_IDS];  // the previous seed path, kept as a reference: each lane's lane_seed must equal it at every reseed
  logic [31:0] seed_x1;
`endif
  logic p_accept_q, p_accept_qq;  // the accept one and two cycles on: the LFSR loads at the second, as the first beat can reach dropout (the dispatcher's put is registered; dropout takes a beat with its reseed)
  // ── C14b: pool_stream (any pool but the identity): each lane streams its own activation bank, its windows out in its own order ──
  localparam int PS_LAW = (PER_LANE > 1) ? $clog2(PER_LANE) : 1;  // a block's element address
  logic                             ps_start, ps_idle, ps_done;
  logic [NUM_LANES-1:0]             ps_rd_en, ps_out_valid, ps_out_ready;
  logic [NUM_LANES-1:0][PS_LAW-1:0] ps_rd_idx;
  logic [NUM_LANES-1:0][DATA_WIDTH-1:0] ps_out_data;
  logic [NUM_LANES-1:0][31:0]       ps_win_cnt;  // constants: each lane's windows per set
  // ── The window dispatcher (the identity pool) ──
  logic [        $clog2(NUM_GROUPS+1)-1:0] disp_g;
  logic [           $clog2(POOL_H+1)-1:0] disp_pr;
  logic [           $clog2(POOL_W+1)-1:0] disp_pc;
  logic                                   disp_done;
  logic [    $clog2(POOL_OUT_ROWS+1)-1:0] lane_r     [NUM_LANES];
  logic [    $clog2(POOL_OUT_COLS+1)-1:0] lane_c     [NUM_LANES];
  logic [$clog2(MAXPOOL_OUT_COUNT+1)-1:0] lane_win   [NUM_LANES];
  logic [                  NUM_LANES-1:0] lane_active;
  logic [DATA_WIDTH-1:0] lane_val[NUM_LANES];
  logic                  disp_can_write;
  logic [NUM_LANES-1:0] lane_in_img;  // the lane's element is inside the image (not padding)
  // ── The pooling lanes' window counts ──
  logic [TOT_W-1:0] lane_windows_total[NUM_LANES];
  logic [TOT_W-1:0] mp_out_count[NUM_LANES];  // this set's windows out of maxpool
  logic [TOT_W-1:0] dropout_out_count[NUM_LANES], dropout_out_count_n[NUM_LANES];
  logic any_mp_active;  // a lane has windows of the pooled set still to leave maxpool; never with a 1x1 pool, which skips it
  logic any_dropout_active;
`ifndef SYNTHESIS
  logic add_in_s, hold_wr_s;
  logic [NUM_LANES-1:0][DATA_WIDTH-1:0] add_q1_s, add_q2_s, hold_d_s;  // simulation only: the ADD stage's inputs and the hold beats, for the truth dump
  logic hm_any;  // simulation only: hold_mem holds unread hold beats (TB_sienna's layer mode, +hold_check)
`endif

  if (POOL_BYPASS && IN_ROWS * IN_COLS != SRAM_DEPTH) begin : G_BAD_IDENTITY  // the identity pool's windows are the set's elements, one block per lane
    $fatal(1, "sienna_top: the identity pool needs IN_ROWS*IN_COLS (%0d x %0d) to be SRAM_DEPTH %0d", IN_ROWS, IN_COLS, SRAM_DEPTH);
  end
  if (SRAM_DEPTH != N * N) begin : G_BAD_SRAM_DEPTH  // L3 grants SRAM_DEPTH/NUM_LANES beats, the mesh pushes N*N/NUM_LANES
    $fatal(1, "sienna_top: SRAM_DEPTH %0d must be N*N (%0d)", SRAM_DEPTH, N * N);
  end
  if (ACT_BANKS < 2 || ACT_BANKS < JOIN + 1) begin : G_BAD_ACT_BANKS  // a bank filling while pooling copies one; JOIN lane sets waiting for
    // their group hold a bank each, so one more must be free for the set they wait for
    $fatal(1, "sienna_top: ACT_BANKS %0d must be at least 2 and above JOIN %0d", ACT_BANKS, JOIN);
  end
`ifndef SYNTHESIS  // parameter checks; synthesis tools ignore or reject initial blocks
  // Lanes take contiguous blocks of PER_LANE elements, so the division has to be exact: a remainder would be dropped silently, and PER_LANE
  // must fit a lane's input FIFO.
  initial begin
    if ((SRAM_DEPTH % NUM_LANES) != 0)
      $error("sienna_top: NUM_LANES (%0d) must divide SRAM_DEPTH (%0d)", NUM_LANES, SRAM_DEPTH);
    if (LANE_STREAM && LANE_K > GPNAE_FIFO_DEPTH)  // a streaming lane starts on K words waiting: they must fit its FIFO
      $error("sienna_top: PER_LANE (%0d) exceeds GPNAE_FIFO_DEPTH (%0d), and K (%0d) does not fit it for the lanes to stream", PER_LANE,
             GPNAE_FIFO_DEPTH, LANE_K);
  end
  initial if (PACK_ENTRIES < 2 || (PACK_ENTRIES & (PACK_ENTRIES - 1)) != 0) $error("sienna_top: PACK_ENTRIES (%0d) must be a power of two >= 2", PACK_ENTRIES);
  initial if (NUM_IDS < SETS_IN_FLIGHT) $error("sienna_top: ID_W=%0d is too narrow for %0d sets in flight", ID_W, SETS_IN_FLIGHT);
`endif


  always_ff @(posedge clk_i) if (ln_load) g_par_q <= g_par;  // no reset: a lane takes it at a group's start, after a lane set loaded it
  assign act_wr_base = int'(act_wr) * SRAM_DEPTH;
  assign act_rd_base = int'(act_rd) * SRAM_DEPTH;

  // Intermediate Memory Buffer
  // Every build keeps the activation banks as one array per (lane, bank) of PER_LANE words, written by that lane's fill or collector port
  // and read by that lane only: one write and one read port each, an FPGA RAM or an OpenRAM macro for any N, T and lane count.
  // The identity pool (1x1, stride 1, no padding; every model's build): pooling lane k passes GPNAE lane k's own block, in order. Lane k's
  // j-th output word is element j of its block (am_entry), not window j*NUM_LANES + k: the consumers (TB_sienna, regression.py, the FPGA
  // driver) reorder by that. Any other pool (C14b): pool_stream's lane k reads its own block, the words some window uses, in order, and
  // emits the windows it owns (their last element is in its block) in raster order; the consumers reorder by that too.
  // Both read synchronously (an SRAM's): the word is there the cycle after its address.
  if (1) begin : G_ACT_LANES
    localparam int LAW = PS_LAW;
    logic [ABW-1:0] rbank_q;  // the bank read last cycle: its words are this cycle's
    always_ff @(posedge clk_i) if (am_re_n) rbank_q <= am_rbank_n;  // no reset: read only with the readers' words
    for (genvar k = 0; k < NUM_LANES; k++) begin : LANE
      logic [ACT_BANKS-1:0][DATA_WIDTH-1:0] rd;
      logic             re_k;  // the lane's read this cycle, at its block index ri_k
      logic [LAW-1:0]   ri_k;
      assign re_k = POOL_BYPASS ? am_re_n : ps_rd_en[k];
      assign ri_k = POOL_BYPASS ? LAW'(am_ridx_n) : ps_rd_idx[k];
      for (genvar b = 0; b < ACT_BANKS; b++) begin : BANK
        logic fw, cw;  // the fill (or bypass beat) port and the collector port write this bank
        assign fw = am_we_q[k] && am_wbank_q[k] == ABW'(b);
        assign cw = am_we_q[NUM_LANES+k] && am_wbank_q[NUM_LANES+k] == ABW'(b);
        mem_array #(.DEPTH(PER_LANE), .WIDTH(DATA_WIDTH), .NW(1), .NR(1), .SYNC_READ(1'b1)) mem (
            .clk_i(clk_i), .we_i(fw || cw), .waddr_i(LAW'(cw ? am_widx_q[NUM_LANES+k] : am_widx_q[k])), .wmask_i(1'b1),
            .wdata_i(cw ? am_wdata_q[NUM_LANES+k] : am_wdata_q[k]), .re_i(re_k && am_rbank_n == ABW'(b)), .raddr_i(ri_k),
            .rdata_o(rd[b]));
`ifndef SYNTHESIS
        // The collector writes a set's results and the fill another set's words: never the same bank of a lane in one cycle.
        a_act_one_writer: assert property (@(posedge clk_i) disable iff (!rstn_i) !(fw && cw))
          else $error("sienna_top: a_act_one_writer: lane %0d's fill and collector both write activation bank %0d", k, b);
`endif
      end
      assign am_rdata[k] = rd[rbank_q];
    end
  end
`ifndef SYNTHESIS
  // The banks' words in image order (bank * SRAM_DEPTH + element), whichever mapping holds them: the truth dump's view (TB_sienna).
  logic [DATA_WIDTH-1:0] act_view[ACT_BANKS*SRAM_DEPTH];
  always_ff @(posedge clk_i)
    for (int p = 0; p < 2 * NUM_LANES; p++) if (am_we_q[p]) act_view[am_waddr_q[p]] <= am_wdata_q[p];
`endif
  // The write ports a cycle on: a set's bank is done (L6) the cycle its last word lands.
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) {am_we_q, bank_done_q} <= '0;
    else {am_we_q, bank_done_q} <= {am_we, bank_done};
  always_ff @(posedge clk_i) begin  // no reset: read only beside am_we_q and bank_done_q
    am_waddr_q <= am_waddr;
    am_wdata_q <= am_wdata;
    am_wbank_q <= am_wbank;
    am_widx_q  <= am_widx;
    bank_sel_q <= bank_sel;
  end

  // =========================================================================
  // LINKS: L0 host -> here, L1 here -> mesh, L3 mesh -> activation, L6 activation -> pooling; L2 passes to the mesh
  // =========================================================================
  credit_link_if #(.DATA_W(SIDE_W), .CRW(1)) l0 ();  // the host link after its register stages
  credit_link_if #(.DATA_W(STG_W), .CRW(1)) l1p ();  // staging, this side of its register stages
  credit_link_if #(.DATA_W(STG_W), .CRW(1)) l1m ();  // staging, the mesh's side
  credit_link_if #(.DATA_W(L3_W), .CRW(L3_CRW)) l3m ();  // results, the mesh's side
  credit_link_if #(.DATA_W(L3_W), .CRW(L3_CRW)) l3c ();  // results, this side
  credit_link_if #(.DATA_W(ABW), .CRW(1)) l6 ();  // activation bank: a put when a bank holds a whole set, data the bank
  credit_link_if #(.DATA_W(1), .CRW(1)) wcm[2] ();  // the cache regions, to the mesh
  credit_reg #(.STAGES(LINK_STAGES), .DATA_W(SIDE_W), .CRW(1)) l0_reg (.clk_i(clk_i), .rstn_i(rstn_i), .up(host), .dn(l0));
  credit_reg #(.STAGES(LINK_STAGES), .DATA_W(STG_W), .CRW(1)) l1_reg (.clk_i(clk_i), .rstn_i(rstn_i), .up(l1p), .dn(l1m));
  credit_reg #(.STAGES(LINK_STAGES), .DATA_W(L3_W), .CRW(L3_CRW)) l3_reg (.clk_i(clk_i), .rstn_i(rstn_i), .up(l3m), .dn(l3c));
  for (genvar r = 0; r < 2; r++) begin : G_WC
    assign wcm[r].put = wc_region[r].put;
    assign wcm[r].data = wc_region[r].data;
    assign wc_region[r].credit = wcm[r].credit;
  end

  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) live <= 1'b0;
    else live <= 1'b1;

  // L0 and L1: a host put is the set's start and goes to the mesh at once; a staging credit passes to the host while the entry admits.
  assign side = l0.data;
  assign host_accept = l0.put;
  assign l1p.put = l0.put;
  assign l1p.data = {side.wc_last, side.weight_tile, side.weight_cached, side.pack_shift, side.bias_valid, side.accumulate};
  credit_counter #(.MAX(2), .CRW(1)) l1_cc (.clk_i(clk_i), .rstn_i(rstn_i), .put_i(l1p.put), .credit_i(l1p.credit), .has_credit_o(),
                                            .count_o(l1_cnt));
  assign entry_full = (int'(sets_out) + int'(l0_out)) >= SETS_IN_FLIGHT;
  assign l0_grant = live && (int'(l1_cnt) > int'(l0_out)) && !entry_full;  // uncast: CRW is 1 bit when SETS_IN_FLIGHT is 1
  assign l0.credit = l0_grant;

  // Rows, cache writes and bias pass as many stages as the put (L0 then L1), so a set's rows reach its bank before its put.
  assign bus_in = {north_write_enable_i, west_write_enable_i, north_write_reset_i, west_write_reset_i, wc_write_enable_i,
                   north_write_data_i, west_write_data_i, wc_write_addr_i, bias_i};
  if (BUS_STAGES == 0) begin : G_BUS_WIRE
    assign bus_out = bus_in;
  end else begin : G_BUS_REGS
    localparam int CTL_W = 5;  // the enables and resets lead bus_in and are reset; the rest is datapath, not reset (D-8)
    logic [CTL_W-1:0] ctl_q[BUS_STAGES];
    logic [BUS_W-CTL_W-1:0] dat_q[BUS_STAGES];
    always_ff @(posedge clk_i or negedge rstn_i)
      if (!rstn_i) for (int i = 0; i < BUS_STAGES; i++) ctl_q[i] <= '0;
      else begin
        ctl_q[0] <= bus_in[BUS_W-1-:CTL_W];
        for (int i = 1; i < BUS_STAGES; i++) ctl_q[i] <= ctl_q[i-1];
      end
    always_ff @(posedge clk_i) begin
      dat_q[0] <= bus_in[BUS_W-CTL_W-1:0];
      for (int i = 1; i < BUS_STAGES; i++) dat_q[i] <= dat_q[i-1];
    end
    assign bus_out = {ctl_q[BUS_STAGES-1], dat_q[BUS_STAGES-1]};
  end
  assign {m_north_we, m_west_we, m_north_rst, m_west_rst, m_wc_we, m_north, m_west, m_wc_addr, m_bias} = bus_out;

  // L3: the stage grants a set's PER_LANE beats while idle with a bank reserved; it takes the next result set when its beats are granted.
  // Not while a partial set waits to pass: the next result's beats could then arrive before the stage takes its set.
  // A lane set that cannot join the lanes' groups waits until they have taken every word (lanes_clear); so does any grant ahead of the set.
  assign l3_grant = live && (g_state == G_IDLE) && !l3_armed && l6_room && rq_room && l4_room && !(mesh_sets != 0 && g_nx_accum) &&
                    (lanes_clear || (mesh_sets != 0 && (!g_nx_lane || g_nx_join)));
  if (!LANE_STREAM) begin : G_L3_SET
    assign l3c.credit = l3_grant ? L3_CRW'(PER_LANE) : '0;
    assign l3_more    = 1'b0;
    assign l3_owed    = '0;
    assign l3_pend    = '0;
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_stream;
    assign unused_stream = l3_more ^ ^l3_owed ^ ^l3_pend;
    /* verilator lint_on UNUSEDSIGNAL */
  end else begin : G_L3_STREAM
    // The rest of the set, a beat a cycle while it has the stage: freely for a set the lanes do not take (ReLU or linear, hold), else
    // while every lane's credits exceed the beats granted and not yet put to it (each such beat is one L4 put in every lane).
    logic lanes_room;
    always_comb begin
      lanes_room = 1'b1;
      for (int i = 0; i < NUM_LANES; i++) if (int'(l4_cnt[i]) <= int'(l3_pend)) lanes_room = 1'b0;
    end
    // At most L3_INIT beats outstanding on L3 (granted, not yet arrived): a lane set keeps it through lanes_room, a set the lanes do not
    // take through l3_out, so L3's checker has L3_INIT slots.
    logic [GPNAE_ADDR_LINES:0] l3_out;
    assign l3_more    = live && (g_state == G_ROUND) && (l3_owed != '0) && (act_bypass ? (int'(l3_out) < L3_INIT) : lanes_room);
    assign l3c.credit = l3_grant ? L3_CRW'(L3_INIT) : L3_CRW'(l3_more);
    always_ff @(posedge clk_i or negedge rstn_i)
      if (!rstn_i) begin
        l3_owed <= '0;
        l3_pend <= '0;
        l3_out  <= '0;
      end else begin
        l3_out <= l3_out + (GPNAE_ADDR_LINES + 1)'(l3_grant ? L3_INIT : int'(l3_more)) - (GPNAE_ADDR_LINES + 1)'(l3c.put);
        if (l3_grant) l3_owed <= FCNT_W'(PER_LANE - L3_INIT);
        else if (l3_more) l3_owed <= l3_owed - 1'b1;
        if (l3_grant) l3_pend <= (GPNAE_ADDR_LINES + 1)'(L3_INIT);
        else l3_pend <= l3_pend + (GPNAE_ADDR_LINES + 1)'(l3_more && !act_bypass) - (GPNAE_ADDR_LINES + 1)'(gpnae_wr_en[0]);
      end
`ifndef SYNTHESIS
    // No lane is put a word it has no credit for (the stage puts without checking: the grant reserved them), and a set's grants add up.
    for (genvar i = 0; i < NUM_LANES; i++) begin : G_STREAM_CHK
      a_l4_reserved: assert property (@(posedge clk_i) disable iff (!rstn_i) gpnae_wr_en[i] |-> l4_cnt[i] != '0)
        else $error("sienna_top: a_l4_reserved: lane %0d is put a word with no L4 credit", i);
    end
    a_l3_owed: assert property (@(posedge clk_i) disable iff (!rstn_i) g_done && !act_bypass |-> l3_owed == '0)
      else $error("sienna_top: a_l3_owed: a lane set completed with %0d beats not granted", l3_owed);
`endif
  end
  assign wide_rd_valid = l3c.put;
  assign wide_rd_data = l3c.data[NUM_LANES*RESULT_DATA_WIDTH-1:0];
  assign {l3_pk, l3_last, l3_first} = l3c.data[L3_W-1-:3];

  // L6: activation bank link inside this module; the activation stage spends a credit per bank it fills, pooling returns one per release.
  credit_counter #(.MAX(ACT_BANKS), .CRW(1)) l6_cc (.clk_i(clk_i), .rstn_i(rstn_i), .put_i(l6.put), .credit_i(l6.credit), .has_credit_o(),
                                            .count_o(l6_cnt));
  // A hold set gives its reservation back at hold_done's edge, so a grant may take it at the same edge (l6_rsv's update nets the two):
  // without the term the grant waited a cycle per hold set whenever the hold set held the last free bank (B8: TB_sienna's residual cross).
  assign l6_room = ({1'b0, l6_cnt} + (L6W + 1)'(hold_done)) > {1'b0, l6_rsv};  // a bit wider: l6_cnt may already be ACT_BANKS
  assign l6.put = bank_done_q;
  assign l6.data = bank_sel_q;
  assign l6_credit = p_release || (live && l6_owed != 0);
  assign l6.credit = l6_credit;


  SystolicMesh #(
      .MATRIX_SIZE(N),
      .TILE_SIZE  (TILE_SIZE),
      .WIDE_READ  (NUM_LANES),
      .HOST_WORDS (HOST_WORDS),
      .COLLAPSE_K (COLLAPSE_K),
      .WC_TILES   (WC_TILES),
      .ACC_BANKS  (ACC_BANKS),
      .RESULT_BANKS(RESULT_BANKS),
      .RES_MAX    (PER_LANE),
      .RES_CRW    (L3_CRW)
  ) systolic_array_inst (
      .clk_i                 (clk_i),
      .rstn_i                (rstn_i),
      .staging               (l1m),
      .bias_i                (m_bias),
      .wc_region             (wcm),
      .wc_write_enable_i     (m_wc_we),
      .wc_write_addr_i       (m_wc_addr),
      .north_write_enable_i  (m_north_we),
      .north_write_data_i    (m_north),
      .north_write_reset_i   (m_north_rst),
      .west_write_enable_i   (m_west_we),
      .west_write_data_i     (m_west),
      .west_write_reset_i    (m_west_rst),
      .north_queue_empty_o   (north_queue_empty),
      .west_queue_empty_o    (west_queue_empty),
      .matrix_mult_complete_o(systolic_mult_complete),
      .result                (l3m)
  );

  // L4, L5 per lane: the stage spends an L4 credit per word; the collector grants LANE_OUT_SLOTS and returns each the cycle after its result.
  always_comb begin
    l4_room = 1'b1;
    for (int i = 0; i < NUM_LANES; i++) if (int'(l4_cnt[i]) < L3_INIT) l4_room = 1'b0;
    for (int i = 0; i < NUM_LANES; i++) begin
      l5_cr[i]   = live && (l5_owed[i] != '0);  // the advertisement, then each result's slot the cycle after it is written
      l5_want[i] = cq_v[cq_hp[i]] && !cq_ld[cq_hp[i]][i];  // the entry the lane's next result belongs to is queued and not yet complete
    end
  end

  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      lane_outst <= '0;
      for (int i = 0; i < NUM_LANES; i++) begin
        l5_owed[i] <= L5W'(LANE_OUT_SLOTS);
        l5_out[i]  <= '0;
      end
    end else begin
      for (int i = 0; i < NUM_LANES; i++) begin
        l5_owed[i]    <= l5_owed[i] + L5W'(gpnae_done[i]) - L5W'(l5_cr[i]);
        l5_out[i]     <= l5_out[i] + L5W'(l5_cr[i]) - L5W'(gpnae_done[i]);
        lane_outst[i] <= lane_outst[i] + OUTW'(gpnae_wr_en[i]) - OUTW'(gpnae_done[i]);
        if (g_state == G_IDLE) l4_n[i] <= '0;
        else if (gpnae_wr_en[i]) l4_n[i] <= l4_n[i] + 1'b1;
      end
    end
  end

  assign coef_ready_o = (&lane_idle) && (sets_out == '0) && !host_accept;

  // Dropout's lane seeds take four register stages and the LFSR loads the cycle after the accept (a beat reaches dropout two cycles after it
  // at the soonest): stage 1 the seed of the id pooling will accept next, from a per-id table of the seed of the id or of the one after it where
  // the id is a partial or hold set (pooling passes those); stage 2 the two half products of the constant multiply; stage 3 their sum; stage 4
  // folded. The id read skips the one accepted or passed this cycle: an accept follows an accept by four cycles at least and a null by one, and
  // nulls are two apart, so the id accepted three cycles on is the one read now. The table is a cycle behind set_seed, which is written at an
  // id's host_accept, long before its accept here; its +1 only drives the final select, so the accept's own cone stays out of the read mux.
  always_comb
    for (int i = 0; i < NUM_IDS; i++) sa_src[i] = (set_accum[i] || set_hold[i]) ? ID_W'(unsigned'(i + 1)) : ID_W'(unsigned'(i));  // unsigned: a size cast of the int keeps its sign, and ids 8-15 read X in 4-state
  assign seed_ra[0] = sa_src[p_next_id];
  assign seed_ra[1] = sa_src[ID_W'(p_next_id + 1'b1)];
  // Two copies written together, one per read port: each a one-write, one-read array (an FPGA RAM or an OpenRAM macro). No reset: a row
  // is read at a reseed only after its id's write.
  for (genvar sr = 0; sr < 2; sr++) begin : G_SEED_TAB
    mem_array #(.DEPTH(NUM_IDS), .WIDTH(NUM_LANES * LFSR_WIDTH), .NW(1), .NR(1), .SYNC_READ(1'b1)) seed_tab (
        .clk_i(clk_i), .we_i(sw_v[SW_LAT-1]), .waddr_i(sw_id[SW_LAT-1]), .wmask_i(1'b1), .wdata_i(seed_wd), .re_i(1'b1), .raddr_i(seed_ra[sr]),
        .rdata_o(seed_rd[sr]));
  end
  always_ff @(posedge clk_i) seed_rsel_q <= p_accept || p_null;
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) sw_v <= '0;
    else sw_v <= {sw_v[SW_LAT-2:0], host_accept};
  always_ff @(posedge clk_i) begin  // no reset: read only beside sw_v
    sw_seed  <= 32'(side.seed);
    sw_id[0] <= host_next_id;
    for (int k = 1; k < SW_LAT; k++) sw_id[k] <= sw_id[k-1];
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk_i)  // the reference: no reset, read only at p_accept, after its set's host_accept
    for (int i = 0; i < NUM_IDS; i++) seed_after[i] <= 32'(set_seed[sa_src[i]]);
  always_ff @(posedge clk_i) seed_x1 <= (p_accept || p_null) ? seed_after[ID_W'(p_next_id + 1'b1)] : seed_after[p_next_id];
`endif
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) {p_accept_q, p_accept_qq} <= '0;
    else {p_accept_q, p_accept_qq} <= {p_accept, p_accept_q};

  generate
    genvar g;
    for (genvar t = 0; t < DT_N; t++) begin : G_DTAB
      logic dt_idle;  // every lane the table serves is idle
      always_comb begin
        dt_idle = 1'b1;
        for (int l = t * DT_SHARE; l < (t + 1) * DT_SHARE && l < NUM_LANES; l++) dt_idle &= lane_idle[l];
      end
      gpnae_desc_tab DTAB (.clk_i(clk_i), .rstn_i(rstn_i), .wr_i(coef_wr_i && dt_idle), .waddr_i(coef_addr_i), .wdata_i(coef_data_i),
                           .desc_o(dt_desc[t]), .tail_o(dt_tail[t]));
    end
    for (g = 0; g < NUM_LANES; g++) begin : backend_lanes
      localparam int PIN_MAX = POOL_BYPASS ? OUT_MAX : FIFO2_DEPTH;  // L7, or L9 through dropout with a 1x1 pool
      localparam int PIN_CRW = POOL_BYPASS ? OUT_CRW : 1;
      localparam logic [31:0] LANE_C = 32'h9E3779B9 * (g + 1);  // the lane's seed mix constant
      logic [$clog2(PIN_MAX + 1)-1:0] pin_n;
      logic [$clog2(OUT_MAX + 1)-1:0] drp_n;  // C14b: dropout's credits pool_stream's lane holds (the pooling input's credits)
      // The lane's seed: (seed ^ C_g) * 0x85EBCA6B, folded, mixed at the id's write (w_*) into lane_tab, then read as the id is accepted.
      logic [31:0]           w_xq;  // the written seed ^ C_g
      logic [127:0]          w_rows;  // three compressor levels: four words
      logic [63:0]           w_sc;  // two more: two words
      logic [61:0]           w_pa;  // their add: the byte sums
      logic [48:0]           w_part;  // then the carry selects
      logic [LFSR_WIDTH-1:0] w_seed;  // then the select, fold and zero fix
      logic [LFSR_WIDTH-1:0] lane_x1, lane_d1, lane_d2;  // the chosen row's seed and two stages, so lane_seed lands as before
      logic [LFSR_WIDTH-1:0] lane_seed;
`ifndef SYNTHESIS
      logic [31:0] seed_xq;  // the reference: the previous per-lane mix of seed_x1, four stages
      logic [127:0] seed_rows;
      logic [48:0] lane_part_q;
      logic [LFSR_WIDTH-1:0] ref_seed;
`endif
      // The output register, as final_result_o was.
      logic                  oq_put;
      logic [DATA_WIDTH-1:0] oq_data;
      credit_link_if #(.DATA_W(DATA_WIDTH + 1), .CRW(1)) l4 ();  // L4: {last, word}
      credit_link_if #(.DATA_W(DATA_WIDTH), .CRW(1)) l5 ();  // L5: one result per put
      credit_link_if #(.DATA_W(DATA_WIDTH), .CRW(PIN_CRW)) pin ();  // the dispatcher's words
      credit_link_if #(.DATA_W(DATA_WIDTH), .CRW(OUT_CRW)) drp ();  // into dropout: window results, or pin itself
      credit_link_if #(.DATA_W(DATA_WIDTH), .CRW(OUT_CRW)) l9p ();  // out of dropout, into the output register
      credit_link_if #(.DATA_W(DATA_WIDTH), .CRW(OUT_CRW)) l9q ();  // out of the output register, into L9's register stages
      assign l4.put  = gpnae_wr_en[g];
      assign l4.data = {gpnae_last[g], gpnae_signal_i[g]};
      assign l4_cr[g] = l4.credit;
      credit_counter #(.MAX(GPNAE_FIFO_DEPTH), .CRW(1)) l4_cc (.clk_i(clk_i), .rstn_i(rstn_i), .put_i(l4.put), .credit_i(l4.credit),
                                                               .has_credit_o(), .count_o(l4_cnt[g]));
      assign gpnae_done[g]   = l5.put;
      assign gpnae_result[g] = l5.data;
      assign l5.credit       = l5_cr[g];

      gpnae #(
          .ADDR_LINES   (GPNAE_ADDR_LINES),
          .CONTROL_WIDTH(GPNAE_CTRL_WIDTH),
          .OUT_MAX      (L5_MAX),
          .OUT_CRW      (1),
          .SET_WORDS    (PER_LANE),
          .SET_JOIN     (JOIN),
          .SET_MAX      (JOIN),  // a group takes JOIN sets, no more: the next groups' sets keep banks while it runs (C13)
          .EARLY_START  (LANE_STREAM),
          .DESC_EXT     (1'b1)  // the group's shared table (C14)
      ) gpnae (
          .clk_i         (clk_i),
          .rstn_i        (rstn_i),
          .in            (l4),
          .out           (l5),
          .control_word_i(ln_ctrl[g]),
          .flush_i       (lane_flush),
          .tier_i        (ln_tier),
          .par_i         (g_par_q[g]),
          .coef_wr_i     (coef_wr_i),
          .coef_addr_i   (coef_addr_i),
          .coef_data_i   (coef_data_i),
          .idle_o        (lane_idle[g]),
          .desc_tab_i    (dt_desc[g/DT_SHARE]),
          .tail_tab_i    (dt_tail[g/DT_SHARE])
      );

      // L7 into FIFO2, or with a 1x1 pool straight into dropout on L9's credits; L8 FIFO2 -> maxpool -> dropout; L9 out.
      assign pin.put  = POOL_BYPASS ? byp_valid[g] : fifo2_wr_valid[g];
      assign pin.data = POOL_BYPASS ? byp_data[g] : fifo2_wr_data[g];
      assign pin_cr[g] = pin.credit != '0;
      credit_counter #(.MAX(PIN_MAX), .CRW(PIN_CRW)) pin_cc (.clk_i(clk_i), .rstn_i(rstn_i), .put_i(pin.put), .credit_i(pin.credit),
                                                             .has_credit_o(), .count_o(pin_n));
      assign pin_cnt[g]  = POOL_BYPASS ? 16'(pin_n) : 16'(drp_n);  // the pooling input's credits: L9's through dropout either way
      assign pin_room[g] = int'(pin_n) > int'(pin.put);  // the dispatcher's put is registered: one credit is already spoken for

      if (POOL_BYPASS) begin : G_NOPOOL
        assign drp.put    = pin.put;
        assign drp.data   = pin.data;
        assign pin.credit = drp.credit;
        assign fifo2_rd_valid[g]    = 1'b0;
        assign fifo2_rd_ready[g]    = 1'b0;
        assign fifo2_rd_data[g]     = '0;
        assign fifo2_count[g]       = '0;
        assign maxpool_out_valid[g] = 1'b0;
        assign drp_n = '0;
      end else begin : G_POOL
        // C14b: pool_stream's lane puts its windows into dropout on dropout's credits (L9's, passed through), one per credit.
        credit_counter #(.MAX(OUT_MAX), .CRW(OUT_CRW)) drp_cc (.clk_i(clk_i), .rstn_i(rstn_i), .put_i(drp.put), .credit_i(drp.credit),
                                                               .has_credit_o(), .count_o(drp_n));
        assign ps_out_ready[g] = drp_n != '0;
        assign drp.put  = ps_out_valid[g] && ps_out_ready[g];
        assign drp.data = ps_out_data[g];
        assign pin.credit = '0;  // no pooling input link: pool_stream reads the lane's bank
        // The trace's pooling input: the bank words pool_stream reads (on rd_data the cycle after the read).
        logic rd_q;
        always_ff @(posedge clk_i or negedge rstn_i)
          if (!rstn_i) rd_q <= 1'b0;
          else rd_q <= ps_rd_en[g];
        assign fifo2_rd_valid[g] = rd_q;
        assign fifo2_rd_ready[g] = rd_q;
        assign fifo2_rd_data[g]  = am_rdata[g];
        assign fifo2_count[g]    = '0;
        assign maxpool_out_valid[g] = drp.put;
      end

      // A nonlinear mix, since an XOR-only one makes the 16 lanes' masks linearly tied: (seed ^ C_g) * 0x85EBCA6B, folded, over stages 2 to 4
      // (the sum, then its fold and the all-zero check: together they were the fp32 top's path).
      // The write: eight stages from host_accept, one compressor group, half the add or the fold per stage.
      always_ff @(posedge clk_i) begin  // no reset: read only beside sw_v
        w_xq   <= sw_seed ^ LANE_C;
        w_rows <= seed_mul_rows(w_xq);
        w_sc   <= seed_mul_two(w_rows);
        w_pa   <= seed_part_a(w_sc);
        w_part <= seed_part_b(w_pa);
        w_seed <= seed_fold(w_part);  // an all-zero LFSR state would lock up: seed_fold replaces it
      end
      assign seed_wd[g*LFSR_WIDTH+:LFSR_WIDTH] = w_seed;
      // The read: seed_tab's registered rows stand where the old per-id table copy stood, then the row's choice and two stages.
      always_ff @(posedge clk_i) begin  // no reset: read only at the reseed, after its set's host_accept and the write
        lane_x1   <= seed_rsel_q ? seed_rd[1][g*LFSR_WIDTH+:LFSR_WIDTH] : seed_rd[0][g*LFSR_WIDTH+:LFSR_WIDTH];
        lane_d1   <= lane_x1;
        lane_d2   <= lane_d1;
        lane_seed <= lane_d2;
      end
`ifndef SYNTHESIS
      always_ff @(posedge clk_i) begin  // the reference: the previous four-stage mix of seed_x1
        seed_xq     <= seed_x1 ^ LANE_C;
        seed_rows   <= seed_mul_rows(seed_xq);
        lane_part_q <= seed_mul_part(seed_rows);
        ref_seed    <= seed_fold(lane_part_q);
      end
      a_lane_seed_ref: assert property (@(posedge clk_i) disable iff (!rstn_i) p_accept_qq |-> lane_seed == ref_seed)
        else $error("sienna_top: a_lane_seed_ref: lane %0d's mixed-at-write seed %h differs from the read-time mix %h at the reseed", g, lane_seed, ref_seed);
`endif

      assign dropout_in_valid[g] = drp.put;
      assign dropout_data_in[g]  = drp.data;
      dropout #(
          .DATA_WIDTH       (DATA_WIDTH),
          .DROPOUT_P_PERCENT(DROPOUT_P_PERCENT),
          .LFSR_WIDTH       (LFSR_WIDTH),
          .SEED_LEAD        (2)
      ) dropout_inst (
          .clk          (clk_i),
          .rst_n        (rstn_i),
          .in           (drp),
          .out          (l9p),
          .training_mode(p_train),
          .reseed_i     (p_accept_qq),
          .seed_i       (lane_seed),
          .seed_early_i (lane_d1),  // lane_seed two cycles ahead
          .zero_point_i (p_zp[g])
      );
      assign dropout_valid_out[g] = l9p.put;

      // The output register, as final_result_o was; L9's credits pass it unregistered, which only spends them earlier.
      always_ff @(posedge clk_i or negedge rstn_i)
        if (!rstn_i) begin
          oq_put  <= 1'b0;
          oq_data <= '0;
        end else begin
          oq_put <= l9p.put;
          if (l9p.put) oq_data <= l9p.data;
        end
      assign l9q.put    = oq_put;
      assign l9q.data   = oq_data;
      assign l9p.credit = l9q.credit;
      credit_reg #(.STAGES(LINK_STAGES), .DATA_W(DATA_WIDTH), .CRW(OUT_CRW)) l9_reg (.clk_i(clk_i), .rstn_i(rstn_i), .up(l9q), .dn(out[g]));

`ifndef SYNTHESIS
      credit_link_checker #(.SLOTS(GPNAE_FIFO_DEPTH)) l4_chk (.clk_i(clk_i), .rstn_i(rstn_i), .drained_i(drained), .lnk(l4));
      credit_link_checker #(.SLOTS(LANE_OUT_SLOTS)) l5_chk (.clk_i(clk_i), .rstn_i(rstn_i), .drained_i(drained), .lnk(l5));
`endif
    end
  endgenerate

  always_comb begin
    for (int i = 0; i < NUM_LANES; i++) begin
      gpnae_ctrl[i] = (sienna_fmt_pkg::HAS_REQUANT_EPILOGUE && lane_act[i] == CONTROL_WIDTH'(3'b100) && !act_bypass) ? CONTROL_WIDTH'(3'b101)
                                                                                                                  : lane_act[i];  // the requantize clamp applies ReLU
    end
  end

  // ReLU and linear need no polynomial: when every lane's code is one of them, each beat goes straight into its bank and the lanes stay idle.
  // The flag is a register: the AND over every lane's code, read from g_ents, was the int8 top's LANE path (g_ents -> each lane's fn_q, 1.021 ns
  // at 398414f N8 T4) and grows with NUM_LANES. It is found once per set from the put's sideband, where it has a cycle to itself.
  always_comb
    for (int k = 0; k < NUM_LANES; k++) lane_act[k] = g_ents[lane_ent[k]];
  always_comb begin
    side_byp = 1'b1;
    for (int k = 0; k < NUM_LANES; k++) side_byp &= is_byp_code(side.act[ent_of(side.pack_map, side.pack_shift, k % N)]);
  end
`ifndef SYNTHESIS
  logic lanes_byp;  // the AND the flag stands for, read from the stage's own copies
  always_comb begin
    lanes_byp = 1'b1;
    for (int k = 0; k < NUM_LANES; k++) lanes_byp &= is_byp_code(lane_act[k]);
  end
  a_act_bypass_set: assert property (@(posedge clk_i) disable iff (!rstn_i) act_bypass == lanes_byp)
    else $error("sienna_top: a_act_bypass_set: act_bypass %0b is not the AND of the lanes' codes (%0b)", act_bypass, lanes_byp);
`endif

  // =========================================================================
  // GPNAE TO CENTRAL BUFFER WRITE LOGIC
  // =========================================================================
  // Beat b of the wide read holds in word k the element lane k would have taken: k * PER_LANE + b along a row, or for a packed set element b
  // down column k % N, ((k / N) * PER_LANE + b) * N + k % N (a packed set needs N to divide the lanes). Lane k's element i goes to that entry of
  // the bank: on port k the float bypass fill or the requantized bypass beat (one of the two per build), on port NUM_LANES + k the L5
  // collector, which writes a lane's result the cycle it arrives and wins over the fill (the higher port) as the statement order did.
  assign fill_wr = !sienna_fmt_pkg::HAS_REQUANT_EPILOGUE && g_state != G_IDLE && act_bypass && fill_v;
  always_comb
    for (int k = 0; k < NUM_LANES; k++) begin
      fill_w[k] = (lane_act[k] == CONTROL_WIDTH'(3'b100)) ? sienna_fmt_pkg::fmt_relu(fill_d[k], '0) : fill_d[k];
      if (sienna_fmt_pkg::HAS_REQUANT_EPILOGUE) begin  // the bypass beat lands where its own tag says, so it may leave after its set left the stage
        am_we[k]    = byp_wr && int'(byp_idx) < PER_LANE;
        am_waddr[k] = am_entry(byp_bank, k, int'(byp_idx), byp_pack);
        am_wbank[k] = byp_bank;
        am_widx[k]  = byp_idx;
        am_wdata[k] = fill_d[k];
      end else begin
        am_we[k]    = fill_wr && int'(fill_count[k]) < PER_LANE;
        am_waddr[k] = am_entry(act_wr, k, int'(fill_count[k]), g_pack);
        am_wbank[k] = act_wr;
        am_widx[k]  = fill_count[k];
        am_wdata[k] = fill_w[k];
      end
      am_we[NUM_LANES+k]    = gpnae_done[k];  // a_l5_in_set: every result has its set's entry
      am_waddr[NUM_LANES+k] = am_entry(cq_bank[cq_hp[k]], k, int'(cq_d[k]), cq_pack[cq_hp[k]]);
      am_wbank[NUM_LANES+k] = cq_bank[cq_hp[k]];
      am_widx[NUM_LANES+k]  = cq_d[k];
      am_wdata[NUM_LANES+k] = gpnae_result[k];
    end

  // =========================================================================
  // WINDOW DISPATCHER FSM
  // =========================================================================
  // Windows go to lanes round-robin, so NUM_LANES of them can be dispatched at once: lane L
  // takes windows L, L+NUM_LANES, ... exactly as before, but all lanes are written in the same
  // cycle instead of one per cycle. act_mem has a combinational read port per lane, so the parallel
  // reads are free. Row and column are carried per lane rather than divided out of a window index,
  // which would cost NUM_LANES dividers by a non-power-of-two.
  if (POOL_BYPASS) begin : G_DISP
    assign ps_start = 1'b0;
    assign ps_rd_en = '0;
    assign ps_rd_idx = '0;
    assign ps_out_ready = '0;
    assign {ps_idle, ps_done, ps_out_valid, ps_out_data, ps_win_cnt} = '0;
    always_comb  // the addresses apart from the values read at them: one block for both would read as a loop to Verilator
      for (int L = 0; L < NUM_LANES; L++) begin
        automatic logic signed [31:0] ir = signed'(lane_r[L] * STRIDE_ROWS + disp_pr) - signed'(PADDING);
        automatic logic signed [31:0] ic = signed'(lane_c[L] * STRIDE_COLS + disp_pc) - signed'(PADDING);
        lane_in_img[L] = (ir >= 0) && (ir < IN_ROWS) && (ic >= 0) && (ic < IN_COLS);
        am_raddr[L] = lane_in_img[L] ? AM_AW'(act_rd_base + ir * IN_COLS + ic) : '0;
      end
    // The dispatcher's next position, as its update below makes it (a_disp_next ties the two), and the addresses read there.
    always_comb begin
      automatic logic adv_n, init_n;
      automatic logic [ABW-1:0] act_rd_n;  // the bank pooling reads next cycle: act_rd as its update makes it (next_bank on a release)
      automatic logic [$clog2(POOL_H+1)-1:0] pr_n;
      automatic logic [$clog2(POOL_W+1)-1:0] pc_n;
      automatic logic g_step;
      init_n   = (p_state == P_IDLE);
      adv_n    = (p_state == P_DISPATCH) && !disp_done && disp_can_write;
      act_rd_n = p_release ? next_bank(act_rd) : act_rd;
      pr_n     = disp_pr;
      pc_n     = disp_pc;
      g_step   = 1'b0;
      if (init_n) begin
        pr_n = '0;
        pc_n = '0;
      end else if (adv_n) begin
        if (disp_pc < POOL_W - 1) pc_n = disp_pc + 1;
        else begin
          pc_n = '0;
          if (disp_pr < POOL_H - 1) pr_n = disp_pr + 1;
          else begin
            pr_n   = '0;
            g_step = (disp_g < NUM_GROUPS - 1);
          end
        end
      end
      am_re_n = (p_state == P_DISPATCH) || p_accept;
      am_rbank_n = act_rd_n;
      am_ridx_n  = FCNT_W'(init_n ? 0 : (g_step ? int'(disp_g) + 1 : int'(disp_g)));  // the identity build's groups are the blocks' elements
      for (int L = 0; L < NUM_LANES; L++) begin
        automatic int r_n, c_n;
        automatic logic signed [31:0] ir, ic;
        r_n = init_n ? (L / POOL_OUT_COLS) : int'(lane_r[L]);
        c_n = init_n ? (L % POOL_OUT_COLS) : int'(lane_c[L]);
        if (g_step) begin
          c_n = int'(lane_c[L]) + ADV_C;
          r_n = int'(lane_r[L]) + ADV_R + ((c_n >= POOL_OUT_COLS) ? 1 : 0);
          if (c_n >= POOL_OUT_COLS) c_n = c_n - POOL_OUT_COLS;
        end
        ir = signed'(r_n * STRIDE_ROWS + int'(pr_n)) - signed'(PADDING);
        ic = signed'(c_n * STRIDE_COLS + int'(pc_n)) - signed'(PADDING);
        am_raddr_n[L] = ((ir >= 0) && (ir < IN_ROWS) && (ic >= 0) && (ic < IN_COLS)) ? AM_AW'(int'(act_rd_n) * SRAM_DEPTH + ir * IN_COLS + ic) : '0;
      end
    end
    always_comb
      for (int L = 0; L < NUM_LANES; L++) begin
        lane_active[L] = (lane_win[L] < MAXPOOL_OUT_COUNT);
        lane_val[L] = lane_in_img[L] ? am_rdata[L] : sienna_fmt_pkg::LOWEST_VALUE;  // the pad: -infinity in floats, -128 in int8
      end

  `ifndef SYNTHESIS
    // The synchronous read's address is the position's: what was read last cycle (am_raddr_n) is what the current position addresses.
    logic [NUM_LANES-1:0][AM_AW-1:0] am_raddr_q;
    always_ff @(posedge clk_i) am_raddr_q <= am_raddr_n;
    a_disp_next: assert property (@(posedge clk_i) disable iff (!rstn_i) p_state == P_DISPATCH && !disp_done |-> am_raddr_q == am_raddr)
      else $error("sienna_top: a_disp_next: the act_mem read was addressed for another position than the dispatcher's");
  `endif
    // One active lane without an L7 credit (L9 with a 1x1 pool) stalls the whole group, which keeps every lane on the same element.
    always_comb begin
      disp_can_write = 1'b1;
      for (int L = 0; L < NUM_LANES; L++)
        if (lane_active[L] && !pin_room[L]) disp_can_write = 1'b0;
    end

    always_ff @(posedge clk_i or negedge rstn_i) begin
      if (!rstn_i || p_state == P_IDLE) begin
        disp_g   <= '0;
        disp_pr  <= '0;
        disp_pc  <= '0;
        disp_done <= '0;
        for (int L = 0; L < NUM_LANES; L++) begin
          lane_win[L] <= L[$clog2(MAXPOOL_OUT_COUNT+1)-1:0];
          lane_r[L]   <= (L / POOL_OUT_COLS);
          lane_c[L]   <= (L % POOL_OUT_COLS);
        end
        for (int i = 0; i < NUM_LANES; i++) fifo2_wr_valid[i] <= 1'b0;
        byp_valid <= '0;
      end else if (p_state == P_DISPATCH) begin
        for (int i = 0; i < NUM_LANES; i++) fifo2_wr_valid[i] <= 1'b0;
        byp_valid <= '0;

        if (!disp_done && disp_can_write) begin
          for (int L = 0; L < NUM_LANES; L++) begin
            if (lane_active[L]) begin
              if (POOL_BYPASS) begin
                byp_data[L]  <= lane_val[L];
                byp_valid[L] <= 1'b1;
              end else begin
                fifo2_wr_data[L]  <= lane_val[L];
                fifo2_wr_valid[L] <= 1'b1;
              end
            end
          end

          if (disp_pc < POOL_W - 1) begin
            disp_pc <= disp_pc + 1;
          end else begin
            disp_pc <= '0;
            if (disp_pr < POOL_H - 1) begin
              disp_pr <= disp_pr + 1;
            end else begin
              disp_pr <= '0;
              if (disp_g < NUM_GROUPS - 1) begin
                disp_g <= disp_g + 1;
                // Advance every lane by NUM_LANES windows: whole rows plus a column step, wrapping at most once
                // since a lane's column is below POOL_OUT_COLS; one add and compare, not a loop of subtractions.
                for (int L = 0; L < NUM_LANES; L++) begin
                  automatic int c_tmp = lane_c[L] + ADV_C;
                  automatic int r_tmp = lane_r[L] + ADV_R + ((c_tmp >= POOL_OUT_COLS) ? 1 : 0);
                  if (c_tmp >= POOL_OUT_COLS) c_tmp = c_tmp - POOL_OUT_COLS;
                  lane_c[L]   <= c_tmp[$clog2(POOL_OUT_COLS+1)-1:0];
                  lane_r[L]   <= r_tmp[$clog2(POOL_OUT_ROWS+1)-1:0];
                  lane_win[L] <= lane_win[L] + NUM_LANES;
                end
              end else begin
                disp_done <= 1'b1;
              end
            end
          end
        end
      end else begin
        for (int i = 0; i < NUM_LANES; i++) fifo2_wr_valid[i] <= 1'b0;
        byp_valid <= '0;
      end
    end
  end else begin : G_PSTREAM
    // C14b: pool_stream replaces the dispatcher, FIFO2 and Maxpool_2D. It starts as pooling accepts a set, reads the bank act_rd (which
    // holds until the release), and is done once every lane's windows have gone into dropout: the release, then P_WAIT for dropout.
    assign am_re_n    = 1'b1;   // the banks' read register follows act_rd: a lane's word is the bank's read a cycle before
    assign am_rbank_n = act_rd;
    assign am_ridx_n  = '0;     // the identity pool's index; unused here
    assign ps_start   = p_accept;
    always_ff @(posedge clk_i or negedge rstn_i)
      if (!rstn_i) disp_done <= 1'b0;
      else if (p_state == P_IDLE) disp_done <= 1'b0;
      else if (p_state == P_DISPATCH && ps_done) disp_done <= 1'b1;
    always_comb
      for (int i = 0; i < NUM_LANES; i++) begin  // the dispatcher's put to FIFO2 has no counterpart: the trace shows the bank reads instead
        fifo2_wr_valid[i] = 1'b0;
        fifo2_wr_data[i]  = '0;
        byp_data[i]       = '0;
      end
    assign byp_valid = '0;
    pool_stream #(
        .N          (N),
        .NUM_LANES  (NUM_LANES),
        .IN_ROWS    (IN_ROWS),
        .IN_COLS    (IN_COLS),
        .POOL_H     (POOL_H),
        .POOL_W     (POOL_W),
        .STRIDE_ROWS(STRIDE_ROWS),
        .STRIDE_COLS(STRIDE_COLS),
        .PADDING    (PADDING),
        .DATA_WIDTH (DATA_WIDTH)
    ) pstream (
        .clk_i      (clk_i),
        .rstn_i     (rstn_i),
        .start_i    (ps_start),
        .idle_o     (ps_idle),
        .done_o     (ps_done),
        .rd_en_o    (ps_rd_en),
        .rd_idx_o   (ps_rd_idx),
        .rd_data_i  (am_rdata),
        .out_valid_o(ps_out_valid),
        .out_data_o (ps_out_data),
        .out_ready_i(ps_out_ready),
        .win_cnt_o  (ps_win_cnt)
    );
`ifndef SYNTHESIS
    a_ps_start_idle: assert property (@(posedge clk_i) disable iff (!rstn_i) ps_start |-> ps_idle)
      else $error("sienna_top: a_ps_start_idle: pooling accepted a set while pool_stream still held the last");
    a_ps_done_dispatch: assert property (@(posedge clk_i) disable iff (!rstn_i) ps_done |-> p_state == P_DISPATCH)
      else $error("sienna_top: a_ps_done_dispatch: pool_stream finished a set pooling was not running");
`endif
  end

  // =========================================================================
  // STAGE CONTROLLERS: the mesh, activation (G) and pooling (P) each hold one set
  // =========================================================================
  // The stage takes the next real set once its beats are granted; the beats follow when the mesh has the result.
  assign g_next_id1 = g_next_id + 1'b1;
  assign g_accept = (g_state == G_IDLE) && l3_armed && (mesh_sets != 0) && !g_nx_accum;
  assign g_done = (g_state == G_ROUND) && byp_all_in;  // every beat is in: a lane set's results come back through the collector queue
  assign g_null_done = (g_state == G_IDLE) && (mesh_sets != 0) && g_nx_accum && !rq_drain;
  // Pooling completes sets in id order: a partial in one cycle, never right after another completion, so pulses stay one cycle.
  assign p_null = (p_state == P_IDLE) && (gp_sets != 0) && (set_accum[p_next_id] || set_hold[p_next_id]) && !complete_q;
  assign p_accept = (p_state == P_IDLE) && (gp_sets != 0) && !set_accum[p_next_id] && !set_hold[p_next_id] && act_full[act_rd];
  assign p_release = (p_state == P_DISPATCH) && disp_done;  // the bank is read out: dispatched, or every window into dropout
  assign pool_done = (p_state == P_WAIT) && streaming_complete;

  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      g_state   <= G_IDLE;
      p_state   <= P_IDLE;
      act_full  <= '0;
      gp_sets   <= '0;
      complete_q <= 1'b0;
      act_wr    <= '0;
      act_rd    <= '0;
      sets_out  <= '0;
      l0_out    <= '0;
      l3_armed  <= 1'b0;
      l6_rsv    <= '0;
      l6_owed   <= L6W'(ACT_BANKS);
      g_fed     <= 1'b0;
      mesh_sets <= '0;
      g_next_id <= '0;
      g_nx_accum <= 1'b0;  // set_accum's reset value
      {g_nx_lane, g_nx_join} <= 2'b00;  // set_lane / set_join's
      {pv_lane, pv_resid} <= 2'b00;
      g_set_id  <= '0;
      p_next_id <= '0;
      p_set_id  <= '0;
      p_train   <= 1'b0;
      host_next_id <= '0;
      g_pack    <= 1'b0;
      g_ents    <= '0;
      act_bypass <= 1'b0;  // as the AND of the reset entries (code 0) was
      g_tier    <= '0;
      g_hold    <= 1'b0;
      g_add     <= 1'b0;
      for (int k = 0; k < NUM_IDS; k++) begin
        set_train[k] <= 1'b0;
        set_seed[k]  <= '1;
        set_accum[k] <= 1'b0;
        set_pack[k]  <= '0;
        set_map[k]   <= '0;
        set_ents[k]  <= '0;
        set_byp[k]   <= 1'b0;
        set_lane[k]  <= 1'b0;
        set_join[k]  <= 1'b0;
        set_tier[k]  <= '0;
        set_hold[k]  <= 1'b0;
        set_add[k]   <= 1'b0;
      end
      for (int k = 0; k < NUM_LANES; k++) begin
        lane_ent[k]   <= '0;
        p_lane_ent[k] <= '0;
      end
    end else begin
      complete_q <= set_complete;
      if (host_accept) begin
        set_accum[host_next_id] <= side.accumulate;
        set_pack[host_next_id] <= side.pack_shift;
        set_map[host_next_id]  <= side.pack_map;
        set_ents[host_next_id] <= side.act;
        set_byp[host_next_id]  <= side_byp;
        set_lane[host_next_id] <= side_lane;
        set_join[host_next_id] <= side_join;
        {pv_lane, pv_resid} <= {side_lane, side.res_hold || side.res_add};
        set_tier[host_next_id] <= side.tier;
        set_train[host_next_id] <= side.train;
        set_seed[host_next_id]  <= side.seed;
        set_hold[host_next_id] <= sienna_fmt_pkg::HAS_RESIDUAL_ADD && side.res_hold;  // no hold or add set where the build has no ADD
        set_add[host_next_id]  <= sienna_fmt_pkg::HAS_RESIDUAL_ADD && side.res_add;
        host_next_id <= host_next_id + 1'b1;
      end
      if (l3_grant) l3_armed <= 1'b1;
      else if (g_accept) l3_armed <= 1'b0;
      if (g_state == G_IDLE) g_fed <= 1'b0;
      else if (wide_rd_valid) g_fed <= 1'b1;
      l6_rsv  <= l6_rsv + L6W'(l3_grant) - L6W'(l6.put) - L6W'(hold_done);  // a hold set reserved a bank at its grant and fills none
      l6_owed <= l6_owed + L6W'(p_release) - L6W'(l6_credit);
      case (g_state)
        G_IDLE:     if (g_accept) g_state <= G_FEED;
        G_FEED:     g_state <= G_LATCH;
        G_LATCH:    g_state <= G_ROUND;
        G_ROUND:    if (g_done) g_state <= G_IDLE;
        default:    g_state <= G_IDLE;
      endcase
      case (p_state)
        P_IDLE:     if (p_accept) p_state <= P_DISPATCH;
        P_DISPATCH: if (disp_done) p_state <= P_WAIT;
        P_WAIT:     if (streaming_complete) p_state <= P_IDLE;
        default:    p_state <= P_IDLE;
      endcase
      if (l6.put) act_full[l6.data] <= 1'b1;  // pooling, the L6 consumer, owns the bank flags
      if (g_done && !g_hold) act_wr <= next_bank(act_wr);  // a hold set fills no bank
      if (p_release) begin
        act_full[act_rd] <= 1'b0;
        act_rd <= next_bank(act_rd);
      end
      gp_sets <= gp_sets + CRW'(bank_done_q) + CRW'(g_null_done) + CRW'(hold_done) - CRW'(set_complete);
      sets_out  <= sets_out + CRW'(host_accept) - CRW'(set_complete);
      l0_out    <= l0_out + CRW'(l0_grant) - CRW'(host_accept);
      mesh_sets <= mesh_sets + CRW'(host_accept) - CRW'(g_accept || g_null_done);
      if (g_accept) g_set_id <= g_next_id;
      if (g_accept) begin
        g_pack <= (set_pack[g_next_id] != '0);
        g_ents <= set_ents[g_next_id];
        act_bypass <= set_byp[g_next_id];
        g_tier <= set_tier[g_next_id];
        g_hold <= set_hold[g_next_id];
        g_add  <= set_add[g_next_id];
        for (int k = 0; k < NUM_LANES; k++) lane_ent[k] <= ent_of(set_map[g_next_id], set_pack[g_next_id], k % N);
      end
      if (p_accept)
        for (int k = 0; k < NUM_LANES; k++) p_lane_ent[k] <= ent_of(set_map[p_next_id], set_pack[p_next_id], k % N);
      if (g_accept || g_null_done) g_next_id <= g_next_id1;
      // g_nx_accum follows g_next_id, and the put that writes the entry it reads (that id's previous set has left: ids are unique in flight)
      if (g_accept || g_null_done) g_nx_accum <= (host_accept && host_next_id == g_next_id1) ? side.accumulate : set_accum[g_next_id1];
      else if (host_accept && host_next_id == g_next_id) g_nx_accum <= side.accumulate;
      if (g_accept || g_null_done)
        {g_nx_lane, g_nx_join} <= (host_accept && host_next_id == g_next_id1) ? {side_lane, side_join} : {set_lane[g_next_id1], set_join[g_next_id1]};
      else if (host_accept && host_next_id == g_next_id) {g_nx_lane, g_nx_join} <= {side_lane, side_join};
      if (p_accept || p_null) begin
        p_set_id  <= p_next_id;
        p_train   <= set_train[p_next_id];
        p_next_id <= p_next_id + 1'b1;
      end
    end
  end

  // Requantizing builds (D-2): parameters per set id; the stages copy their set's words and entries at accept, so a lane picks among N or 8, not NUM_IDS times that.
  if (sienna_fmt_pkg::HAS_RESIDUAL_ADD && !sienna_fmt_pkg::HAS_REQUANT_EPILOGUE) begin : G_BAD_FLAGS  // the hold and add path lives in the requantize pipeline
    $fatal(1, "sienna_top: HAS_RESIDUAL_ADD needs HAS_REQUANT_EPILOGUE, whose tag line carries the hold and add beats");
  end
  if (sienna_fmt_pkg::HAS_REQUANT_EPILOGUE) begin : G_REQ_SETS
    // Per set id, written at the host's accept: each output channel's requantize scale and each pack entry's requantize and lane words,
    // in one-write, one-read memories (FPGA RAM or SRAM macros; as registers they were 29k flops at int8 N8), each read registered at its
    // stage's accept and held, as the registers g_scale, ge_entry, pe_zp and pe_zout were. The pooling stage reads only the entries'
    // two zero points, so it has a narrow copy of its own.
    localparam int SC_W = N * $bits(sienna_fmt_pkg::requant_scale_t);
    localparam int EN_W = PACK_ENTRIES * $bits(sienna_fmt_pkg::lane_entry_t);
    sienna_fmt_pkg::lane_entry_t [PACK_ENTRIES-1:0] ge_entry;  // the activation stage's copy of its set's entries
    logic [PACK_ENTRIES-1:0][7:0] s_zp_w, s_zout_w;  // the accepted set's entries' zero points, for the pooling stage's copy
    logic [7:0]   pe_add_zpo;  // the pooled set's ADD output zero point, for the drop value
    logic         pe_add;  // the pooled set is an add set
    logic [PACK_ENTRIES-1:0][CONTROL_WIDTH-1:0] pe_act;  // the pooling stage's copy of its set's codes, zp and zout, for the drop value
    logic [PACK_ENTRIES-1:0][7:0]  pe_zp, pe_zout;
    always_comb
      for (int e = 0; e < PACK_ENTRIES; e++) begin
        s_zp_w[e]   = sienna_fmt_pkg::le_zero_point(side.entry[e]);
        s_zout_w[e] = sienna_fmt_pkg::le_selu_out_zero_point(side.entry[e]);
      end
    // No reset: an id's words are written by its own accept before any stage reads them.
    mem_array #(.DEPTH(NUM_IDS), .WIDTH(SC_W), .NW(1), .NR(1), .SYNC_READ(1'b1)) s_scale_mem (
        .clk_i(clk_i), .we_i(host_accept), .waddr_i(host_next_id), .wmask_i(1'b1), .wdata_i(side.scale), .re_i(g_accept), .raddr_i(g_next_id),
        .rdata_o(g_scale));
    mem_array #(.DEPTH(NUM_IDS), .WIDTH(EN_W), .NW(1), .NR(1), .SYNC_READ(1'b1)) s_entry_mem (
        .clk_i(clk_i), .we_i(host_accept), .waddr_i(host_next_id), .wmask_i(1'b1), .wdata_i(side.entry), .re_i(g_accept), .raddr_i(g_next_id),
        .rdata_o(ge_entry));
    mem_array #(.DEPTH(NUM_IDS), .WIDTH(16 * PACK_ENTRIES), .NW(1), .NR(1), .SYNC_READ(1'b1)) s_zp_mem (  // the edge p_set_id loads on
        .clk_i(clk_i), .we_i(host_accept), .waddr_i(host_next_id), .wmask_i(1'b1), .wdata_i({s_zout_w, s_zp_w}), .re_i(p_accept || p_null),
        .raddr_i(p_next_id), .rdata_o({pe_zout, pe_zp}));
    always_ff @(posedge clk_i or negedge rstn_i)  // reset, as set_ents is, so p_zp reads tanh's 0 before the first pooled set
      if (!rstn_i) pe_act <= '0;
      else if (p_accept || p_null) pe_act <= set_ents[p_next_id];
    if (sienna_fmt_pkg::HAS_RESIDUAL_ADD) begin : G_ADD_SETS
      sienna_fmt_pkg::add_params_t s_add[NUM_IDS];  // residual: an add set's ADD words
      always_ff @(posedge clk_i) begin  // no reset, as s_entry
        if (host_accept) s_add[host_next_id] <= side.add;
        if (g_accept) g_add_w <= s_add[g_next_id];  // the activation stage's copy, like ge_entry
        if (p_accept || p_null) pe_add_zpo <= sienna_fmt_pkg::ap_out_zero_point(s_add[p_next_id]);
      end
      always_ff @(posedge clk_i or negedge rstn_i)  // reset, as pe_act is
        if (!rstn_i) pe_add <= 1'b0;
        else if (p_accept || p_null) pe_add <= set_add[p_next_id];
      assign g_add_zpo = sienna_fmt_pkg::ap_out_zero_point(g_add_w);
    end else begin : G_NO_ADD_SETS
      assign g_add_w    = '0;
      assign g_add_zpo  = '0;
      assign pe_add_zpo = '0;
      assign pe_add     = 1'b0;
    end
    for (genvar k = 0; k < NUM_LANES; k++) begin : G_LANE_PAR
      assign g_lane[k]  = ge_entry[lane_ent[k]];
      assign g_zp[k]    = sienna_fmt_pkg::le_zero_point(g_lane[k]);
      assign g_mx[k]    = sienna_fmt_pkg::le_in_rescale_mantissa(g_lane[k]);
      assign g_shx[k]   = sienna_fmt_pkg::le_in_rescale_shift(g_lane[k]);
      assign g_mout[k]  = sienna_fmt_pkg::le_selu_out_mantissa(g_lane[k]);
      assign g_shout[k] = sienna_fmt_pkg::le_selu_out_shift(g_lane[k]);
      assign g_zout[k]  = sienna_fmt_pkg::le_selu_out_zero_point(g_lane[k]);
      // the lane's input zero point: the ADD's zp_o after an ADD, else its requantize entry's (P-3)
      assign g_par[k]   = sienna_fmt_pkg::lp_make(g_mx[k], g_shx[k], g_add ? g_add_zpo : g_zp[k], g_mout[k], g_shout[k], g_zout[k]);
      // D-5: a dropped value is the output zero point of the pooled column's activation (tanh, and every code the lane runs as tanh: 0).
      always_comb
        case (pe_act[p_lane_ent[k]])
          CONTROL_WIDTH'(3'b001): p_zp[k] = pe_zout[p_lane_ent[k]];  // SELU: its requantized output's zero point
          CONTROL_WIDTH'(3'b010): p_zp[k] = 8'h80;  // sigmoid: its fixed output zero point -128 (output scale 1/256)
          CONTROL_WIDTH'(3'b100), CONTROL_WIDTH'(3'b101): p_zp[k] = pe_add ? pe_add_zpo : pe_zp[p_lane_ent[k]];  // ReLU, linear: the ADD's or the requantize output's
          default: p_zp[k] = 8'h00;  // tanh: zero point 0
        endcase
    end
  end else begin : G_NO_REQ_SETS
    logic unused_add_words;  // only add_lanes reads it, in a build with the residual ADD
    logic unused_lane_words;  // a float lane takes no parameters
    assign g_scale   = '0;
    assign g_lane    = '0;
    assign g_zp      = '0;
    assign g_mx      = '0;
    assign g_shx     = '0;
    assign g_mout    = '0;
    assign g_shout   = '0;
    assign g_zout    = '0;
    assign g_par     = '0;
    assign p_zp      = '0;
    assign g_add_w   = '0;
    assign g_add_zpo = '0;
    assign unused_add_words = ^g_add_w;
    assign unused_lane_words = ^{g_add, g_add_zpo, g_zp, g_mx, g_shx, g_mout, g_shout, g_zout};
  end

  // =========================================================================
  // PARALLEL LANE FILL: each result beat gives every lane its next element at once
  // =========================================================================
  // Requantizing builds: the lanes, the bypass write and every fill counter see requantized beats, REQUANT_LATENCY cycles after the wide read.
  if (sienna_fmt_pkg::HAS_REQUANT_EPILOGUE) begin : G_REQ
    localparam int RQL = sienna_fmt_pkg::REQUANT_LATENCY;
    localparam int ATW = 2 + ABW + FCNT_W;  // add_lanes' tag: {bypass, bank, packed, element index}
    logic rq_v;  // requantize's output beat
    logic [NUM_LANES-1:0][DATA_WIDTH-1:0] rq_d;
    // Each beat's destination rides beside int8Requantizer, which takes its own scale, zero point and clamp at stage 1.
    logic [FCNT_W-1:0] rq_in;  // beats of the stage's set that entered the pipeline
    logic [RQL-1:0] tg_v;  // a beat at each pipeline stage
    logic [RQL-1:0] tg_byp, tg_hold, tg_add;
    logic [ABW-1:0] tg_bank[RQL];
    logic [RQL-1:0] tg_pack;
    logic [FCNT_W-1:0] tg_idx[RQL];
    // The residual ADD (HAS_RESIDUAL_ADD): hold beats wait in hold_mem by beat index; add beats meet them there and go through add_lanes.
    logic hold_wr, add_in, rq_out, add_v, add_busy;
    logic [NUM_LANES-1:0][DATA_WIDTH-1:0] add_d;
    logic [ATW-1:0] add_tag;
    // The fill sees one source a cycle: requantize's non-ADD beats, or add_lanes' beats with their own tags.
    logic f_byp, f_pack;
    logic [ABW-1:0] f_bank;
    logic [FCNT_W-1:0] f_idx;
    if (RQL < 2) begin : G_BAD_RQL  // the tag line below shifts RQL-1 stages behind a registered first one
      $fatal(1, "sienna_top: REQUANT_LATENCY %0d; the requantize tag line needs at least 2", RQL);
    end
    requant_lanes #(
        .NUM_LANES(NUM_LANES),
        .N        (N),
        .PER_LANE (PER_LANE)
    ) rq (
        .clk_i   (clk_i),
        .rstn_i  (rstn_i),
        .clear_i (g_state == G_IDLE),
        .valid_i (wide_rd_valid),
        .acc_i   (wide_rd_data),
        .scale_i (g_scale),
        .packed_i(g_pack),
        .entry_i (g_lane),
        .valid_o (rq_v),
        .result_o(rq_d)
    );
    always_ff @(posedge clk_i or negedge rstn_i) begin
      if (!rstn_i) begin
        rq_in <= '0;
        tg_v  <= '0;
      end else begin
        if (g_state == G_IDLE) rq_in <= '0;
        else if (wide_rd_valid) rq_in <= rq_in + 1'b1;
        tg_v <= {tg_v[RQL-2:0], wide_rd_valid};
      end
    end
    always_ff @(posedge clk_i) begin  // no reset: read only beside tg_v / fill_v
      tg_byp  <= {tg_byp[RQL-2:0], act_bypass};
      tg_bank[0] <= act_wr;
      for (int i = 1; i < RQL; i++) tg_bank[i] <= tg_bank[i-1];
      tg_hold <= {tg_hold[RQL-2:0], g_hold};
      tg_add  <= {tg_add[RQL-2:0], g_add};
      tg_pack <= {tg_pack[RQL-2:0], g_pack};
      tg_idx[0] <= rq_in;
      for (int i = 1; i < RQL; i++) tg_idx[i] <= tg_idx[i-1];
    end
    assign byp_all_in = (rq_in == PER_LANE[FCNT_W-1:0]);  // the last beat is in: the stage may leave while it drains
    assign hold_wr     = rq_v && tg_hold[RQL-1];
    assign add_in      = rq_v && tg_add[RQL-1];
    assign rq_out      = rq_v && !tg_hold[RQL-1] && !tg_add[RQL-1];
    if (sienna_fmt_pkg::HAS_RESIDUAL_ADD) begin : G_ADD
      localparam int HMW = (PER_LANE > 1) ? $clog2(PER_LANE) : 1;  // hold_mem's index: a beat index below PER_LANE
      logic [HMW-1:0] hold_idx, add_idx;  // hold_mem's write index (hold beat) and read index (add beat)
      logic [HMW-1:0] add_idx_e;  // add_idx a cycle early (the tags shift every cycle): hold_mem is read then, into hold_q
      logic [NUM_LANES-1:0][DATA_WIDTH-1:0] hold_q;  // the hold beat at add_idx, registered (the read select's 256-bit fanout into add_lanes' q1 - zp1 was int8's 1.091 ns, tg_idx -> s1_d1)
      logic [NUM_LANES-1:0][DATA_WIDTH-1:0] hold_rd_e;  // hold_mem at add_idx_e
`ifndef SYNTHESIS
      logic [PER_LANE-1:0] hm_v;  // hold_mem's beats written by a hold set and not yet read by its add set
      logic [PER_LANE-1:0] hm_below;  // unread beats below the add beat's read index: an add set reads in beat order
      logic hold_left_q;  // a hold set left the stage at the last edge
      logic [ABW-1:0] act_wr_q;  // act_wr before that edge
      sienna_fmt_pkg::add_params_t g_add_w_q;  // the ADD words before the last edge
`endif
      assign hold_idx    = HMW'(tg_idx[RQL-1]);
      assign add_idx     = HMW'(tg_idx[RQL-1]);  // an add beat reads the hold beat of its own index
      assign add_idx_e   = HMW'(tg_idx[RQL-2]);
      assign hold_done   = hold_wr && (tg_idx[RQL-1] == PER_LANE[FCNT_W-1:0] - 1'b1);
      // The hold set's requantized beats (N^2 words) in one mem_array: written at the hold beat's own index; a synchronous read (one write,
      // one read port: an FPGA RAM or an OpenRAM macro) at add_idx_e, a cycle early, so its word is there with the add beat. No reset, read
      // only after its own write.
      logic hold_fwd_q;  // the read met a hold beat written at the same edge: an SRAM gives the old word, the add beat needs the new one
      logic [NUM_LANES-1:0][DATA_WIDTH-1:0] hold_fwd_d;
      mem_array #(.DEPTH(PER_LANE), .WIDTH(NUM_LANES * DATA_WIDTH), .SYNC_READ(1'b1)) hold_mem (
          .clk_i(clk_i), .we_i(hold_wr), .waddr_i(hold_idx), .wmask_i(1'b1), .wdata_i(rq_d), .re_i(1'b1), .raddr_i(add_idx_e), .rdata_o(hold_rd_e));
      always_ff @(posedge clk_i) begin  // no reset: read only through hold_q, as the beats
        hold_fwd_q <= hold_wr && hold_idx == add_idx_e;
        hold_fwd_d <= rq_d;
      end
      // What the combinational read at add_idx_e and its register gave a cycle later: the word, or the hold beat written to it at that edge.
      assign hold_q = hold_fwd_q ? hold_fwd_d : hold_rd_e;
      add_lanes #(.NUM_LANES(NUM_LANES), .TAG_W(ATW)) addl (
          .clk_i(clk_i), .rstn_i(rstn_i), .valid_i(add_in), .q1_i(hold_q), .q2_i(rq_d),
          .tag_i({tg_byp[RQL-1], tg_bank[RQL-1], tg_pack[RQL-1], tg_idx[RQL-1]}), .words_i(g_add_w),
          .valid_o(add_v), .result_o(add_d), .tag_o(add_tag), .busy_o(add_busy));
`ifndef SYNTHESIS
      assign add_q1_s = hold_q;
      // Spec Risk 3: a hold set's done never meets a bank done (rq_room keeps add_lanes empty through a hold set's drain).
      a_hold_done_no_bank: assert property (@(posedge clk_i) disable iff (!rstn_i) !(hold_done && bank_done))
        else $error("sienna_top: a_hold_done_no_bank: a hold set's last beat reached hold_mem in the cycle a bank completed");
      always_ff @(posedge clk_i or negedge rstn_i)
        if (!rstn_i) hm_v <= '0;
        else begin
          if (hold_wr) hm_v[hold_idx] <= 1'b1;
          if (add_in) hm_v[add_idx] <= 1'b0;
        end
      assign hm_any = |hm_v;  // hold_mem holds a hold set's beats its add set has not read: TB_sienna's layer-mode hold window
      assign hm_below = hm_v & ((PER_LANE'(1) << add_idx) - PER_LANE'(1));
      a_hold_push_empty: assert property (@(posedge clk_i) disable iff (!rstn_i) hold_wr |-> !hm_v[hold_idx])
        else $error("sienna_top: a_hold_push_empty: hold beat %0d overwrote one its add set had not read", tg_idx[RQL-1]);
      a_add_pop_full: assert property (@(posedge clk_i) disable iff (!rstn_i)
                                       add_in |-> (tg_idx[RQL-1] < PER_LANE[FCNT_W-1:0]) && hm_v[add_idx] && (hm_below == '0))
        else $error("sienna_top: a_add_pop_full: add beat %0d read hold_mem[%0d] where no hold beat waits, or before an earlier unread one",
                    tg_idx[RQL-1], add_idx);
      always_ff @(posedge clk_i or negedge rstn_i)
        if (!rstn_i) {hold_left_q, act_wr_q} <= '0;
        else {hold_left_q, act_wr_q} <= {g_done && g_hold, act_wr};
      always_ff @(posedge clk_i) g_add_w_q <= g_add_w;
      a_hold_no_lane: assert property (@(posedge clk_i) disable iff (!rstn_i) !((g_state != G_IDLE) && g_hold && !act_bypass))
        else $error("sienna_top: a_hold_no_lane: a hold set runs a lane activation");
      a_hold_no_bank: assert property (@(posedge clk_i) disable iff (!rstn_i) !(hold_wr && byp_wr))
        else $error("sienna_top: a_hold_no_bank: a hold beat met a bank write");
      a_hold_keeps_act_wr: assert property (@(posedge clk_i) disable iff (!rstn_i) !(hold_left_q && (act_wr != act_wr_q)))
        else $error("sienna_top: a_hold_keeps_act_wr: act_wr toggled as a hold set left the stage");
      a_add_par_stable: assert property (@(posedge clk_i) disable iff (!rstn_i) (|(tg_v & tg_add)) |-> (g_add_w == g_add_w_q))
        else $error("sienna_top: a_add_par_stable: the ADD words changed under an add beat still in requantize");
      a_add_last_no_accept: assert property (@(posedge clk_i) disable iff (!rstn_i) g_accept |-> (!add_busy && !(|(tg_v & tg_add))))
        else $error("sienna_top: a_add_last_no_accept: a set was accepted while add beats were still in add_lanes or requantize");
`endif
    end else begin : G_NO_ADD  // no hold or add set is ever accepted (set_hold, set_add)
      assign hold_done = 1'b0;
      assign add_v     = 1'b0;
      assign add_d     = '0;
      assign add_tag   = '0;
      assign add_busy  = 1'b0;
`ifndef SYNTHESIS
      assign add_q1_s = '0;
      assign hm_any   = 1'b0;
`endif
    end
    assign fill_v   = rq_out || add_v;
    assign fill_d   = add_v ? add_d : rq_d;
    assign fill_add = add_v;
    assign {f_byp, f_bank, f_pack, f_idx} = add_v ? add_tag : {tg_byp[RQL-1], tg_bank[RQL-1], tg_pack[RQL-1], tg_idx[RQL-1]};
    assign rq_drain = |tg_v || add_busy;
    // The next set's beats may enter while a ReLU, linear or hold set's beats drain: each beat carries its own bank, index and kind, and
    // int8Requantizer takes its parameters at stage 1. After an add set, grant only once no add beat is in requantize or add_lanes, so
    // add_lanes' beats and requantize's never reach the fill in the same cycle. (The grant also waited for requantize's first RQL - 2
    // stages to empty: free at REQUANT_LATENCY 4, it held every int8 ReLU set 9 cycles at 11, 44 cycles per set at N32 against 36.)
    assign rq_room = !(|(tg_v & tg_add)) && !add_busy;
    assign lane_v     = fill_v && !f_byp;
    assign byp_wr     = fill_v && f_byp;
    assign byp_bank   = f_bank;
    assign byp_pack   = f_pack;
    assign byp_idx    = f_idx;
    // A ReLU or linear set's bank is full when its last beat leaves (from requantize or add_lanes); a lane set's when the collector has it.
    assign byp_done   = byp_wr && (f_idx == PER_LANE[FCNT_W-1:0] - 1'b1);
    assign bank_sel   = byp_done ? f_bank : cq_bank[cq_rd];
    assign rq_lane_pend = (|(tg_v & ~tg_byp)) || add_busy;  // add_lanes' beats may be lane beats
`ifndef SYNTHESIS
    assign {add_in_s, hold_wr_s} = {add_in, hold_wr};
    assign add_q2_s = rq_d;
    assign hold_d_s = rq_d;
    a_rq_tag_aligned: assert property (@(posedge clk_i) disable iff (!rstn_i) rq_v == tg_v[RQL-1])
      else $error("sienna_top: the requantize sideband is out of step with requant_lanes");
    a_rq_bank_empty: assert property (@(posedge clk_i) disable iff (!rstn_i) bank_done |-> !act_full[bank_sel])
      else $error("sienna_top: a set completed into a full activation bank");
    a_rq_add_alone: assert property (@(posedge clk_i) disable iff (!rstn_i) (wide_rd_valid && rq_in == '0) |-> (!(|(tg_v & tg_add)) && !add_busy))
      else $error("sienna_top: a set's first beat entered requantize while an add set's beats were still in requantize or add_lanes");
    a_fill_one_source: assert property (@(posedge clk_i) disable iff (!rstn_i) !(rq_out && add_v))
      else $error("sienna_top: a_fill_one_source: a requantized beat and an add beat reached the fill in the same cycle");
`endif
  end else begin : G_NO_REQ
    requant_lanes #(  // a pass-through: the lanes take the mesh's result words as they are
        .NUM_LANES(NUM_LANES),
        .N        (N),
        .PER_LANE (PER_LANE)
    ) rq (
        .clk_i   (clk_i),
        .rstn_i  (rstn_i),
        .clear_i (g_state == G_IDLE),
        .valid_i (wide_rd_valid),
        .acc_i   (wide_rd_data),
        .scale_i (g_scale),
        .packed_i(g_pack),
        .entry_i (g_lane),
        .valid_o (fill_v),
        .result_o(fill_d)
    );
    assign lane_v     = fill_v;
    assign byp_wr     = 1'b0;
    assign byp_bank   = '0;
    assign byp_pack   = 1'b0;
    assign byp_idx    = '0;
    assign hold_done  = 1'b0;
    assign fill_add   = 1'b0;
    assign byp_all_in = (fill_count[0] == PER_LANE[FCNT_W-1:0]);
    assign rq_drain   = 1'b0;
    assign rq_room    = 1'b1;
    assign rq_lane_pend = 1'b0;
    assign byp_done   = g_done && act_bypass;  // a float ReLU or linear set fills its bank in the stage
    assign bank_sel   = byp_done ? act_wr : cq_bank[cq_rd];
`ifndef SYNTHESIS
    assign {add_in_s, hold_wr_s} = '0;
    assign add_q1_s = '0;
    assign add_q2_s = '0;
    assign hold_d_s = '0;
    assign hm_any = 1'b0;
`endif
  end

  // The lane fill: a lane beat goes to every lane as it arrives, the stage's set or one still draining from requantize (each beat's own kind
  // says which: int8 tags; a float set fills while the stage holds it), last on every PER_LANE-th. fill_count counts the stage's beats.
  assign lane_put = lane_v && (sienna_fmt_pkg::HAS_REQUANT_EPILOGUE || !act_bypass);
  always_comb begin
    for (int i = 0; i < NUM_LANES; i++) begin
      fill_count_n[i]     = fill_count[i];
      load_finalized_n[i] = load_finalized[i];
      gpnae_last_n[i]     = 1'b0;
      gpnae_wr_en_n[i]    = 1'b0;
      gpnae_signal_n[i]   = gpnae_signal_i[i];
      if (lane_put) begin
        gpnae_signal_n[i] = fill_d[i];
        gpnae_wr_en_n[i]  = 1'b1;
        gpnae_last_n[i]   = (lf_cnt == PER_LANE[FCNT_W-1:0] - 1'b1);  // L4: last rides each set's final put
      end
    end
    if (g_state == G_IDLE) begin
      for (int i = 0; i < NUM_LANES; i++) begin
        fill_count_n[i]     = '0;
        load_finalized_n[i] = 1'b0;
      end
    end else begin
      if (lane_v && !sienna_fmt_pkg::HAS_REQUANT_EPILOGUE)  // int8 counts its beats in rq_in, and its lane beats may trail the stage
        for (int i = 0; i < NUM_LANES; i++) fill_count_n[i] = fill_count[i] + 1'b1;
      // Every lane holds its whole set from the cycle after its last word is put (TB_sienna's PERF lane count).
      for (int i = 0; i < NUM_LANES; i++)
        if ((fill_count[i] == PER_LANE[FCNT_W-1:0]) && !load_finalized[i] && !act_bypass) load_finalized_n[i] = 1'b1;
    end
  end

  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      lf_cnt <= '0;
      for (int i = 0; i < NUM_LANES; i++) begin
        fill_count[i]     <= '0;
        load_finalized[i] <= 1'b0;
        gpnae_wr_en[i]    <= 1'b0;
        gpnae_last[i]     <= 1'b0;
        gpnae_signal_i[i] <= '0;
      end
    end else begin
      if (lane_put) lf_cnt <= (lf_cnt == PER_LANE[FCNT_W-1:0] - 1'b1) ? '0 : lf_cnt + 1'b1;
      for (int i = 0; i < NUM_LANES; i++) begin
        fill_count[i]     <= fill_count_n[i];
        load_finalized[i] <= load_finalized_n[i];
        gpnae_wr_en[i]    <= gpnae_wr_en_n[i];
        gpnae_last[i]     <= gpnae_last_n[i];
        gpnae_signal_i[i] <= gpnae_signal_n[i];
      end
    end
  end

  // ── Lane sets overlap: the join flags, the lanes' control, the grant's hold-back, the flush and the collector queue ──
  assign side_lane = !side_byp && !side.accumulate;  // a hold set's codes are ReLU or linear (a_hold_no_lane)
  assign side_join = side_lane && pv_lane && !pv_resid && !side.res_hold && !side.res_add && (side.act == pv_act) && (side.pack_map == pv_map) &&
                     (side.pack_shift == pv_shift) && (side.tier == pv_tier) && (side.entry == pv_entry);
  always_ff @(posedge clk_i)  // no reset: read only where pv_lane (reset) is set
    if (host_accept) {pv_act, pv_map, pv_shift, pv_tier, pv_entry} <= {side.act, side.pack_map, side.pack_shift, side.tier, side.entry};

  assign ln_load = (g_state != G_IDLE) && !act_bypass;
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) begin
      ln_ctrl <= '0;
      ln_tier <= '0;
    end else if (ln_load) begin
      for (int k = 0; k < NUM_LANES; k++) ln_ctrl[k] <= gpnae_ctrl[k];
      ln_tier <= g_tier;
    end

  always_comb begin
    lanes_clear = !rq_lane_pend && !lane_v && !gpnae_wr_en[0];  // every lane is put to at once
    for (int i = 0; i < NUM_LANES; i++) if (int'(l4_cnt[i]) != GPNAE_FIFO_DEPTH) lanes_clear = 1'b0;
  end
  // Registered: a stale cycle only starts a group with fewer sets, as the sets it takes are whole and of one segment either way.
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) lane_flush <= 1'b1;
    else lane_flush <= !(((g_state != G_IDLE) && !act_bypass) || rq_lane_pend || lane_v || (mesh_sets != 0 && g_nx_lane && g_nx_join));

  assign cq_push = g_accept && g_nx_lane;
  assign cq_fire = cq_v[cq_rd] && (&cq_ld[cq_rd]) && !byp_done && !hold_done;  // one bank completes a cycle; a lane set's waits a cycle
  assign bank_done = byp_done || cq_fire;
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) begin
      cq_v  <= '0;
      cq_wr <= '0;
      cq_rd <= '0;
      for (int k = 0; k < ACT_BANKS; k++) cq_ld[k] <= '0;
      for (int k = 0; k < NUM_LANES; k++) begin
        cq_hp[k] <= '0;
        cq_d[k]  <= '0;
      end
    end else begin
      for (int k = 0; k < NUM_LANES; k++)
        if (gpnae_done[k]) begin
          if (cq_d[k] == PER_LANE[FCNT_W-1:0] - 1'b1) begin
            cq_d[k]  <= '0;
            cq_hp[k] <= next_bank(cq_hp[k]);
            cq_ld[cq_hp[k]][k] <= 1'b1;
          end else cq_d[k] <= cq_d[k] + 1'b1;
        end
      if (cq_fire) begin
        cq_v[cq_rd] <= 1'b0;
        cq_rd <= next_bank(cq_rd);
      end
      if (cq_push) begin  // a free entry (a_cq_push_free): no lane result is due to it
        cq_v[cq_wr]  <= 1'b1;
        cq_ld[cq_wr] <= '0;
        cq_wr <= next_bank(cq_wr);
      end
    end
  always_ff @(posedge clk_i)  // no reset: read only where cq_v is set
    if (cq_push) begin
      cq_bank[cq_wr] <= act_wr;  // the bank this set fills, as a ReLU set's beats carry it
      cq_pack[cq_wr] <= (set_pack[g_next_id] != '0);
    end

  // =========================================================================
  // POOLING LANES: the dispatcher -> dropout (identity) or pool_stream -> dropout on credit links; each lane counts its set's windows out
  // =========================================================================
  always_comb begin
    for (int i = 0; i < NUM_LANES; i++) begin
      lane_windows_total[i] = POOL_BYPASS ? (MAXPOOL_OUT_COUNT[TOT_W-1:0] / NUM_LANES) + ((i < (MAXPOOL_OUT_COUNT % NUM_LANES)) ? 1'b1 : 1'b0)
                                          : TOT_W'(ps_win_cnt[i]);  // pool_stream: the windows the lane owns
    end
  end

  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      for (int i = 0; i < NUM_LANES; i++) mp_out_count[i] <= '0;
    end else if (p_state == P_IDLE) begin
      for (int i = 0; i < NUM_LANES; i++) mp_out_count[i] <= '0;
    end else begin
      for (int i = 0; i < NUM_LANES; i++) if (maxpool_out_valid[i]) mp_out_count[i] <= mp_out_count[i] + 1'b1;
    end
  end

  always_comb begin
    for (int i = 0; i < NUM_LANES; i++) begin
      dropout_out_count_n[i] = dropout_valid_out[i] ? dropout_out_count[i] + 1'b1 : dropout_out_count[i];
    end
  end

  always_ff @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      for (int i = 0; i < NUM_LANES; i++) dropout_out_count[i] <= '0;
    end else if (p_state == P_IDLE) begin
      for (int i = 0; i < NUM_LANES; i++) dropout_out_count[i] <= '0;
    end else begin
      for (int i = 0; i < NUM_LANES; i++) dropout_out_count[i] <= dropout_out_count_n[i];
    end
  end

  // streaming_complete as a register, decided a cycle ahead from the counts' next values: each lane's next count is its total when it
  // is the total and holds, or one under and counts (two compares against constants, no increment in front). The compare of the counts
  // into pool_done -> set_complete -> gp_sets was the tops' plain-clock group (dropout_out_count -> gp_sets, 0.98 ns at ee4faf2).
  logic sc_next;
  always_comb begin
    sc_next = 1'b1;
    for (int i = 0; i < NUM_LANES; i++) begin
      if (p_state == P_IDLE) begin
        if (lane_windows_total[i] != '0) sc_next = 1'b0;  // the counts clear
      end else if (dropout_valid_out[i] ? (dropout_out_count[i] != lane_windows_total[i] - 1'b1)
                                        : (dropout_out_count[i] != lane_windows_total[i])) sc_next = 1'b0;
    end
  end
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) streaming_complete <= (MAXPOOL_OUT_COUNT == 0);  // the counts reset to 0
    else streaming_complete <= sc_next;
`ifndef SYNTHESIS
  logic sc_comb;  // the compare it replaces
  always_comb begin
    sc_comb = 1'b1;
    for (int i = 0; i < NUM_LANES; i++) if (dropout_out_count[i] != lane_windows_total[i]) sc_comb = 1'b0;
  end
  a_p_train: assert property (@(posedge clk_i) disable iff (!rstn_i) p_state != P_IDLE |-> p_train == set_train[p_set_id])
    else $error("sienna_pipe: a_p_train: p_train %b is not set %0d's train bit %b", p_train, p_set_id, set_train[p_set_id]);
  a_streaming_complete: assert property (@(posedge clk_i) disable iff (!rstn_i) streaming_complete == sc_comb)
    else $error("sienna_pipe: a_streaming_complete: the registered %b differs from the counts' compare %b", streaming_complete, sc_comb);
`endif

  // One cycle per set, in issue order, with the put of its last word on L9; a partial set completes with no outputs as it passes pooling.
  assign set_complete = pool_done || p_null;
  assign set_done_id  = p_null ? p_next_id : p_set_id;
  if (LINK_STAGES == 0) begin : G_DONE_WIRE
    assign pipeline_complete_o = set_complete;
    assign done_set_id_o       = set_done_id;
  end else begin : G_DONE_REGS  // as many stages as L9, so the completion still arrives with the last word
    logic            done_q[LINK_STAGES];
    logic [ID_W-1:0] id_q  [LINK_STAGES];
    always_ff @(posedge clk_i or negedge rstn_i)
      if (!rstn_i) for (int i = 0; i < LINK_STAGES; i++) begin done_q[i] <= 1'b0; id_q[i] <= '0; end
      else begin
        done_q[0] <= set_complete;
        id_q[0]   <= set_done_id;
        for (int i = 1; i < LINK_STAGES; i++) begin done_q[i] <= done_q[i-1]; id_q[i] <= id_q[i-1]; end
      end
    assign pipeline_complete_o = done_q[LINK_STAGES-1];
    assign done_set_id_o       = id_q[LINK_STAGES-1];
  end

  assign systolic_busy_o = (mesh_sets != 0) || ((g_state != G_IDLE) && !g_fed);  // a set not yet pushed to the activation stage
  // Busy once a beat is in (the stage takes its set before the result), and while beats still drain through int8's requantize after the
  // stage let its set go.
  assign gpnae_busy_o = ((g_state != G_IDLE) && g_fed) || rq_drain || (cq_v != '0);

  always_comb begin
    any_mp_active = 1'b0;
    for (int i = 0; i < NUM_LANES; i++) if (!POOL_BYPASS && mp_out_count[i] < lane_windows_total[i]) any_mp_active = 1'b1;
  end
  assign maxpool_busy_o = (p_state != P_IDLE) && any_mp_active;

  always_comb begin
    any_dropout_active = 1'b0;
    for (int i = 0; i < NUM_LANES; i++) if (dropout_valid_out[i]) any_dropout_active = 1'b1;
  end
  assign dropout_busy_o = any_dropout_active;

`ifndef SYNTHESIS
  localparam int QUIET = GPNAE_FIFO_DEPTH + 8 + 4 * LINK_STAGES;  // past the lanes' 32-cycle advertisement after reset
  localparam bit PACK_OK = (NUM_LANES % N == 0) && (COLLAPSE_K != 0) && POOL_BYPASS;
  // The accept's terms, registered: sampled assertion values miss a combinational host_accept when the host drives the start at the edge.
  logic acc_q, acc_accum_q, acc_prev_accum_q, last_accum;  // acc_prev_accum_q: the accept before this one was a partial sum
  logic acc_hold_q, acc_add_q;  // the registered accept was a hold set, an add set
  logic acc_credit_q, acc_mready_q;  // a host credit was granted and a staging credit held, at the put
  logic [2:0] acc_shift_q;
  logic mput_q, mrows_q;  // the mesh-side put's terms, registered: the set's rows are in its bank (B only when uncached)
  logic [L3_CRW-1:0] l3_rx;  // a result beat's frame: beat index within the stage's set
  int quiet_n;  // cycles the pipeline has been empty
  int drain_n;  // drain rises since reset; testbenches print it and require drained after their last set
  logic drained_q;
  logic [NUM_LANES-1:0] l5_put_v, l5_starved;
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) {acc_q, acc_accum_q, acc_shift_q, acc_prev_accum_q, last_accum, acc_credit_q, acc_mready_q, acc_hold_q, acc_add_q} <= '0;
    else begin
      {acc_q, acc_accum_q, acc_shift_q, acc_prev_accum_q, acc_hold_q, acc_add_q} <= {host_accept, side.accumulate, side.pack_shift, last_accum, side.res_hold, side.res_add};
      {acc_credit_q, acc_mready_q} <= {l0_out != 0, l1_cnt != 0};
      if (host_accept) last_accum <= side.accumulate;
    end
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) {mput_q, mrows_q} <= '0;
    else {mput_q, mrows_q} <= {l1m.put, !west_queue_empty && (l1m.data[5] || !north_queue_empty)};  // data[5]: weight_cached
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) l3_rx <= '0;
    else if (g_state == G_IDLE) l3_rx <= '0;
    else if (wide_rd_valid) l3_rx <= l3_rx + 1'b1;
  // Stage handshake invariants; live only with --assert.
  a_credit_range: assert property (@(posedge clk_i) disable iff (!rstn_i) int'(sets_out) + int'(l0_out) <= SETS_IN_FLIGHT)
    else $error("sienna_top: more sets in flight and host credits granted than SETS_IN_FLIGHT");
  a_credit_accept: assert property (@(posedge clk_i) disable iff (!rstn_i) acc_q |-> acc_credit_q)
    else $error("sienna_top: a host put with no host credit granted");
  a_credit_return: assert property (@(posedge clk_i) disable iff (!rstn_i) pool_done |-> sets_out != 0)
    else $error("sienna_top: a set finished with no set in flight");
  a_mesh_takes_start: assert property (@(posedge clk_i) disable iff (!rstn_i) acc_q |-> acc_mready_q)  // the staging put is the host's
    else $error("sienna_top: a staging put to the mesh with no staging credit");
  a_put_has_rows: assert property (@(posedge clk_i) disable iff (!rstn_i) mput_q |-> mrows_q)
    else $error("sienna_top: a set put to the mesh before its rows (A, and B unless cached) were written");
  a_l3_frame: assert property (@(posedge clk_i) disable iff (!rstn_i)
                               wide_rd_valid |-> (g_state != G_IDLE) && (l3_first == (l3_rx == '0)) &&
                                                 (l3_last == (int'(l3_rx) == PER_LANE - 1)) && (l3_pk == g_pack))
    else $error("sienna_top: result beat %0d out of frame (first %0b, last %0b, packed %0b against the stage's %0b)", l3_rx, l3_first,
                l3_last, l3_pk, g_pack);
  // Protocol checkers on the mesh side of L1 and L3, and on L6, checked whenever the pipeline has been empty a while.
  // last_accum: a partial set completes as it passes the stage, before the mesh broadcasts its staging bank, so an open sum is never drained.
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) quiet_n <= 0;
    else if (host_accept || sets_out != 0 || mesh_sets != 0 || gp_sets != 0 || g_state != G_IDLE || p_state != P_IDLE || last_accum)
      quiet_n <= 0;
    else if (quiet_n < QUIET) quiet_n <= quiet_n + 1;
  assign drained = (quiet_n == QUIET);
  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) begin
      drain_n   <= 0;
      drained_q <= 1'b0;
    end else begin
      drained_q <= drained;
      if (drained && !drained_q) drain_n <= drain_n + 1;
    end
  credit_link_checker #(.SLOTS(2)) l1_chk (.clk_i(clk_i), .rstn_i(rstn_i), .drained_i(drained), .lnk(l1m));
  credit_link_checker #(.SLOTS(L3_INIT)) l3_chk (.clk_i(clk_i), .rstn_i(rstn_i), .drained_i(drained), .lnk(l3m));  // a set's grant, or the stream's
  credit_link_checker #(.SLOTS(ACT_BANKS)) l6_chk (.clk_i(clk_i), .rstn_i(rstn_i), .drained_i(drained), .lnk(l6));
  // L4, L5 (Task 2 carries, Review Focus 5): a lane's words and results, checked on registered terms.
  always_comb begin
    for (int i = 0; i < NUM_LANES; i++) begin
      l5_put_v[i]   = gpnae_done[i];
      l5_starved[i] = (lane_outst[i] != '0) && (int'(l5_out[i]) == LANE_OUT_SLOTS) && (LANE_OUT_SLOTS < LANE_K);
    end
  end
  // A set's L4 words per lane: lane_link's a_set_words (every PER_LANE-th put flagged last, no other).
  // The lanes' control changes only with no word of the sets before in a lane: a group never takes words of two controls.
  a_lane_ctl: assert property (@(posedge clk_i) disable iff (!rstn_i)
                               (ln_ctrl != $past(ln_ctrl) || ln_tier != $past(ln_tier) || g_par_q != $past(g_par_q)) |-> $past(lanes_clear))
    else $error("sienna_top: a_lane_ctl: the lanes' control changed while a lane held words of the sets before (lane 0: %0d out)", lane_outst[0]);
  a_cq_push_free: assert property (@(posedge clk_i) disable iff (!rstn_i) cq_push |-> !cq_v[cq_wr])
    else $error("sienna_top: a_cq_push_free: a lane set was queued over entry %0d, still in use", cq_wr);
  a_nx_lane: assert property (@(posedge clk_i) disable iff (!rstn_i) {g_nx_lane, g_nx_join} == {set_lane[g_next_id], set_join[g_next_id]})
    else $error("sienna_top: a_nx_lane: g_nx_lane / g_nx_join %0b%0b are not set_lane / set_join[%0d]", g_nx_lane, g_nx_join, g_next_id);
  a_l5_in_set: assert property (@(posedge clk_i) disable iff (!rstn_i) (l5_put_v & ~l5_want) == '0)
    else $error("sienna_top: a_l5_in_set: a lane result arrived with none due (results %b, due %b)", l5_put_v, l5_want);
  a_l5_starved: assert property (@(posedge clk_i) disable iff (!rstn_i) l5_starved == '0)
    else $error("sienna_top: a_l5_starved: a lane waits for %0d L5 credits and holds all %0d the collector advertised", LANE_K,
                LANE_OUT_SLOTS);
  a_g_from_mesh: assert property (@(posedge clk_i) disable iff (!rstn_i) g_accept |-> mesh_sets != 0)
    else $error("sienna_top: the activation stage took a result the host never started");
  a_act_bank_free: assert property (@(posedge clk_i) disable iff (!rstn_i) g_done |-> !act_full[act_wr])
    else $error("sienna_top: activation finished into a full bank");
  a_act_bank_full: assert property (@(posedge clk_i) disable iff (!rstn_i) p_release |-> act_full[act_rd])
    else $error("sienna_top: pooling released an empty bank");
  // gp_sets counts sets out of order since lane sets overlap (#3a-1): a partial or bypass set behind a lane set leaves the stage while the lane
  // set's results are still in the collector. Pooling then waits on act_full; the only set it may wait on is the oldest collector entry's, or the
  // set whose bank is being marked full (bank_done_q: the collector freed its entry a cycle before L6's put lands in act_full).
  a_real_has_bank: assert property (@(posedge clk_i) disable iff (!rstn_i)
                                    ((p_state == P_IDLE) && (gp_sets != 0) && !set_accum[p_next_id] && !set_hold[p_next_id]) |->
                                    (act_full[act_rd] || (bank_done_q && (bank_sel_q == act_rd)) || (cq_v[cq_rd] && (cq_bank[cq_rd] == act_rd))))
    else $error("sienna_top: pooling's next set is a real result with no activation bank holding it and none collecting into it");
  a_nx_accum: assert property (@(posedge clk_i) disable iff (!rstn_i) g_nx_accum == set_accum[g_next_id])
    else $error("sienna_top: a_nx_accum: g_nx_accum %0b is not set_accum[%0d] %0b", g_nx_accum, g_next_id, set_accum[g_next_id]);
  a_null_no_result: assert property (@(posedge clk_i) disable iff (!rstn_i) g_null_done |-> !g_accept)
    else $error("sienna_top: a partial set and a mesh result were taken in the same cycle");
  a_complete_pulse: assert property (@(posedge clk_i) disable iff (!rstn_i) set_complete |=> !set_complete)
    else $error("sienna_top: pipeline_complete_o held for more than one cycle");
  a_complete_dispatched: assert property (@(posedge clk_i) disable iff (!rstn_i) pool_done |-> disp_done)
    else $error("sienna_top: pooling completed a set it never dispatched");
  a_pack_lanes: assert property (@(posedge clk_i) disable iff (!rstn_i) (acc_q && acc_shift_q != '0) |-> PACK_OK)
    else $error("sienna_top: a packed set needs N (%0d) to divide NUM_LANES (%0d), collapse-k 1 and a 1x1 pool", N, NUM_LANES);
  a_pack_range: assert property (@(posedge clk_i) disable iff (!rstn_i) acc_q |-> int'(acc_shift_q) < LGN)
    else $error("sienna_top: pack shift %0d leaves blocks narrower than 2 of N=%0d", acc_shift_q, N);
  a_pack_one_pass: assert property (@(posedge clk_i) disable iff (!rstn_i) (acc_q && acc_shift_q != '0) |-> !acc_accum_q && !acc_prev_accum_q)
    else $error("sienna_top: a packed set cannot be a partial sum or continue one");
  if (sienna_fmt_pkg::HAS_RESIDUAL_ADD) begin : G_HOLD_PAIRS
    logic acc_prev_hold_q, last_hold;  // the accept before this one was a hold set
    always_ff @(posedge clk_i or negedge rstn_i)
      if (!rstn_i) {acc_prev_hold_q, last_hold} <= '0;
      else begin
        acc_prev_hold_q <= last_hold;
        if (host_accept) last_hold <= side.res_hold;
      end
    a_hold_then_add: assert property (@(posedge clk_i) disable iff (!rstn_i)
                                      acc_q |-> (acc_add_q == acc_prev_hold_q) && !(acc_hold_q && acc_add_q) &&
                                                !((acc_hold_q || acc_add_q) && (acc_accum_q || acc_shift_q != '0)))
      else $error("sienna_top: a_hold_then_add: hold and add sets come in pairs, hold first, neither a partial sum nor packed");
  end
  if (!sienna_fmt_pkg::HAS_RESIDUAL_ADD) begin : G_NO_RESIDUAL_ADD
    a_no_residual_add: assert property (@(posedge clk_i) disable iff (!rstn_i) acc_q |-> !(acc_hold_q || acc_add_q))
      else $error("sienna_top: a_no_residual_add: a set was put as a hold or add set, but this build has no residual ADD");
  end
`ifdef ASSERT_SELFTEST
  a_selftest: assert property (@(posedge clk_i) disable iff (!rstn_i) 1'b0)
    else $error("sienna_top: assertion self-test fired, so assertions are live");
`endif
`endif

endmodule
