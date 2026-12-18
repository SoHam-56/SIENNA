`timescale 1ns / 100ps

// pool_stream's queue: up to NP pushes a cycle (taken in index order, the valid ones packed), one pop, D entries of W bits, flops.
// room_o is D minus the entries held: a pusher that may push n items checks room_o >= n. Overflow and underflow are assertion errors.
module ps_mq #(
    parameter int W  = 8,
    parameter int NP = 1,
    parameter int D  = 8
) (
    input  logic                  clk_i,
    input  logic                  rstn_i,
    input  logic                  clear_i,  // empty the queue (a new set)
    input  logic [NP-1:0]         push_i,
    input  logic [NP-1:0][W-1:0]  data_i,
    input  logic                  pop_i,
    output logic                  valid_o,  // the head entry is there
    output logic [W-1:0]          head_o,
    output logic [$clog2(D+1)-1:0] room_o
);
  localparam int AW = (D > 1) ? $clog2(D) : 1;
  localparam int CW = $clog2(D + 1);
  logic [W-1:0]  q[D];
  logic [AW-1:0] rd;
  logic [CW-1:0] cnt;
  int            npush;

  always_comb begin
    npush = 0;
    for (int p = 0; p < NP; p++) npush += int'(push_i[p]);
  end
  assign valid_o = cnt != '0;
  assign head_o  = q[rd];
  assign room_o  = CW'(D) - cnt;

  always_ff @(posedge clk_i or negedge rstn_i)
    if (!rstn_i) begin
      rd  <= '0;
      cnt <= '0;
    end else if (clear_i) begin
      rd  <= '0;
      cnt <= '0;
    end else begin
      if (pop_i && valid_o) rd <= AW'((int'(rd) + 1) % D);
      cnt <= CW'(int'(cnt) + npush - int'(pop_i && valid_o));
    end

  always_ff @(posedge clk_i) begin  // no reset: an entry is read only after it is written
    automatic int k;
    k = 0;
    for (int p = 0; p < NP; p++)
      if (push_i[p]) begin
        q[(int'(rd) + int'(cnt) + k) % D] <= data_i[p];
        k++;
      end
  end

`ifndef SYNTHESIS
  a_mq_overflow: assert property (@(posedge clk_i) disable iff (!rstn_i) clear_i || (int'(cnt) + npush - int'(pop_i && valid_o) <= D))
    else $error("ps_mq: overflow: %0d held, %0d pushed, depth %0d", cnt, npush, D);
  a_mq_underflow: assert property (@(posedge clk_i) disable iff (!rstn_i) !(pop_i && !valid_o))
    else $error("ps_mq: pop of an empty queue");
`endif
endmodule
