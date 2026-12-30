`timescale 1ns / 100ps

// add_lanes on add_lanes.mem: per set its ADD words, per beat each lane's q1 and q2; the tag rides QUANT_ADD_LATENCY cycles; busy_o is high exactly while a beat is inside; outputs to add_lanes_out.mem for the true-function gate.
module TB_add_lanes;
  localparam int NUM_LANES = 32, SETS = 6, PER = 8, TAG_W = 16, LAT = fmt_pkg::QUANT_ADD_LATENCY;
  logic clk_i = 0, rstn_i = 0, valid_i = 0, valid_o, busy_o;
  logic [NUM_LANES-1:0][7:0] q1_i = '0, q2_i = '0, result_o;
  logic [TAG_W-1:0] tag_i = '0, tag_o;
  fmt_pkg::add_params_t words_i = '0;
  logic [3:0][7:0] zp1_i, zp2_i;  // the zero point copies, one per 8 lanes, with the beat as the words
  assign zp1_i = {4{words_i.in1_zero_point}};
  assign zp2_i = {4{words_i.in2_zero_point}};
  if (!(fmt_pkg::HAS_RESIDUAL_ADD)) begin : G_BAD_FORMAT  // the bench's vectors are int8 words
    $fatal(1, "TB_add_lanes: build with FMT=int8 (+define+FMT_INT8), not %s", fmt_pkg::FORMAT_NAME);
  end
  always #5 clk_i = ~clk_i;

  add_lanes #(.NUM_LANES(NUM_LANES), .TAG_W(TAG_W)) dut (.*);

  logic [NUM_LANES-1:0][7:0] want_q[$];
  logic [TAG_W-1:0] tag_q[$];
  longint t_in[$];
  longint cyc = 0;
  int errs = 0, lat_errs = 0, tag_errs = 0, busy_errs = 0, busy_hi = 0, n_out = 0, diffs = 0;  // diffs: outputs off the bit-exact model, reported only
  integer fo;
  logic [LAT-1:0] vin = '0;  // valid_i at the last LAT edges, newest in bit 0

  // One block owns the checker's state: the cycle count, the input times and the pops.
  always @(posedge clk_i) begin
    cyc <= cyc + 1;
    if (rstn_i && busy_o !== (|vin)) busy_errs++;  // busy_o: a beat taken at one of the last LAT edges
    busy_hi += int'(busy_o === 1'b1);
    vin = rstn_i ? LAT'({vin, valid_i}) : '0;
    if (valid_i) t_in.push_back(cyc);
    if (valid_o && want_q.size() == 0) begin
      errs++;
      $display("[FAIL] an output beat with no input beat left to match it");
    end else if (valid_o) begin
      automatic logic [NUM_LANES-1:0][7:0] w = want_q.pop_front();
      automatic logic [TAG_W-1:0] tg = tag_q.pop_front();
      automatic longint t = t_in.pop_front();
      n_out++;
      if (cyc - t != LAT) lat_errs++;
      if (tag_o !== tg) tag_errs++;
      for (int k = 0; k < NUM_LANES; k++) begin
        $fwrite(fo, "%02x ", result_o[k]);
        if (result_o[k] !== w[k]) begin
          diffs++;
          if (diffs <= 20) $display("[EXACT] beat %0d lane %0d: got %0d, bit-exact model %0d (reported)", n_out - 1, k, $signed(result_o[k]), $signed(w[k]));
        end
      end
      $fwrite(fo, "\n");  // one line per output beat, lane 0 first
    end
  end

  // Valid low: random codes, tag and ADD words, so a stage that takes them off a beat shows up as wrong results.
  task automatic scramble();
    for (int k = 0; k < NUM_LANES; k++) {q1_i[k], q2_i[k]} = 16'($urandom);
    tag_i = TAG_W'($urandom);
    words_i = {$urandom, $urandom, $urandom, $urandom};
  endtask

  initial begin
    int fd;
    logic [31:0] c[8];
    logic [15:0] tg;
    logic [23:0] e;
    fd = $fopen("add_lanes.mem", "r");
    if (fd == 0) $fatal(1, "TB_add_lanes: no add_lanes.mem (regression.py --action add-vectors writes it)");
    fo = $fopen("add_lanes_out.mem", "w");
    if (fo == 0) $fatal(1, "TB_add_lanes: cannot write add_lanes_out.mem");
    repeat (3) @(posedge clk_i);
    #1 rstn_i = 1;
    for (int s = 0; s < SETS; s++) begin
      if ($fscanf(fd, "%h %h %h %h %h %h %h %h\n", c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]) != 8)
        $fatal(1, "TB_add_lanes: add_lanes.mem: set %0d has no line of 8 ADD words", s);
      for (int b = 0; b < PER; b++) begin
        automatic logic [NUM_LANES-1:0][7:0] w;
        if ($fscanf(fd, "%h", tg) != 1) $fatal(1, "TB_add_lanes: add_lanes.mem: set %0d beat %0d has no tag", s, b);
        @(posedge clk_i);
        #1;
        words_i = '{in1_zero_point: c[0][7:0], in2_zero_point: c[1][7:0], in1_mantissa: c[2], in2_mantissa: c[3], shift: c[4][5:0],
                   out_zero_point: c[5][7:0], act_min: c[6][7:0], act_max: c[7][7:0]};
        for (int k = 0; k < NUM_LANES; k++) begin
          if ($fscanf(fd, "%h", e) != 1) $fatal(1, "TB_add_lanes: add_lanes.mem: set %0d beat %0d lane %0d is missing", s, b, k);
          {q1_i[k], q2_i[k], w[k]} = e;
        end
        tag_i = tg;
        want_q.push_back(w);
        tag_q.push_back(tg);
        valid_i = 1;
        if (b == PER / 2) begin  // a bubble inside a set: valid low for a cycle
          @(posedge clk_i);
          #1 valid_i = 0;
          scramble();
        end
      end
      if (s % 2 == 1 || s == SETS - 1) begin  // a gap after odd sets; an even set's last beat is followed at once by the next set's first, new words and all
        @(posedge clk_i);
        #1 valid_i = 0;
        scramble();
      end
    end
    if ($fscanf(fd, "%h", e) == 1) $fatal(1, "TB_add_lanes: add_lanes.mem holds more than %0d sets of %0d beats", SETS, PER);  // at the end of the file this simulator's $fscanf gives 0, not -1
    repeat (LAT + 4) @(posedge clk_i);
    if (n_out != SETS * PER || want_q.size() != 0) errs++;
    if (busy_hi == 0) busy_errs++;  // busy_o never high: the check above saw nothing
    $fclose(fo);
    $display("add_lanes: %0d beats, %0d errors, %0d latency errors, %0d tag errors, %0d busy errors (%0d busy cycles); %0d outputs differ from the bit-exact model (reported)",
             n_out, errs, lat_errs, tag_errs, busy_errs, busy_hi, diffs);
    $display("values: not judged here; regression.py --action add-vectors --check gates add_lanes_out.mem on the true function");
    $display("RESULT: %s", (errs == 0 && lat_errs == 0 && tag_errs == 0 && busy_errs == 0) ? "PASSED" : "FAILED");
    $finish;
  end
endmodule
