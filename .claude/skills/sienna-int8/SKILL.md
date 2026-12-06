---
name: sienna-int8
description: Use when building or verifying SIENNA's int8 build (sub-project 2 of sienna-uniform-format) - int8 mesh with int32 accumulation, the generic affine requantize stage (int8Requantizer), fixed-point GPNAE, int8 pooling and dropout, the TFLite oracle, or the int8 golden models. Also use when someone asks how SIENNA's int8 results are gated and how they compare with the TFLite interpreter, why GPNAE is fixed point in int8, or what 2a covers against 2b.
---

> **Names since the restructure (Batch A Stage 4, 2026-10-24).** `sienna_top` is the one top: today's pipeline body is `src/pipeline/sienna_pipe.sv`, `sienna_layer` is `sienna_sched` under `sienna_top` with `SET_PORT = 0`, `sienna_multi` is `sienna_top` with `SET_PORT = 1, COPIES > 1`. The format is the build's define (`make FMT=` gives `+define+FMT_<FMT>`): `EXP_W`, `MAN_W`, `IS_INT`, `ACC_W` and `OUT_W` are gone from SIENNA's RTL and test_config_pkg, in favour of `sienna_fmt_pkg`'s constants (`DATA_WIDTH`, `ACC_DATA_WIDTH`, `RESULT_DATA_WIDTH`, `HAS_REQUANT_EPILOGUE`, `HAS_RESIDUAL_ADD`, the latencies) and bundles (`lane_entry_t`, `requant_scale_t`, `add_params_t`). File:line references below predate it.

# SIENNA: the int8 build (sub-project 2a)

**Since 2026-10-17 (Soham; sienna-int8-residual Task 2.6b): the requantize is the generic `int8Requantizer` (24-bit mantissa, 6-bit right shift, round half up, 4 stages), gated on the true function; the TFLite-exact `tfliteRequant`, the G0 rounding pin and `REQ_ROUNDING` are gone, and the TFLite models are test vehicles whose interpreter agreement is reported. The text below records 2a as built.**

**Status: 2a implemented and verified 2026-09-30 on the `int8` branch of all four repos, at N = 8-32; N = 64 is
deferred to one final sweep after check-in (Soham 2026-09-29). 2b: its pre-synthesis RTL part (the residual ADD and the
int8 sigmoid ladder, skill `sienna-int8-residual`) implemented and verified 2026-10-18 on branch `int8_residual` at
N = 8 and 16 at every tile size (gate G4, run rs2_g4); N = 32 and 64 run in the final sweep. The rest of 2b (model
lowering of the ADD, average pooling, depthwise, softmax) landed 2026-11-04 on branch `workloads` (commits 8de9a7b, ecc256f, 757cf36, 5874034): `make model FMT=int8` runs the four MLCommons int8 models whole (`load_int8_graph(whole=True)`, `execute_int8`, `model_int8_run`; depthwise as the layer engine's kk form with block-diagonal int8 taps; golden = the TFLite interpreter's reference kernels, gate = every stage on the true function + the interpreter's top-1 / anomaly score within `SCORE_BOUND['int8']` = 5%); all PASS at N = 16 and 64 (docs/perf_final.txt section 3, int8 rows).**
Gate reports, verbatim in the `sienna-report` skill's `history/`:
- 2026-10-01 rerun after the requantize split and the Taylor capture fix (farm runs `sp_*`, not in `history/`): G1
  `sp_g1` PASS, G2 `sp_g2` bit-exact, SIENNA int8 37/37 at N = 16 and 32 (both mesh modes, random power-up at N = 16),
  output words identical to the `hb_*` runs; see the two As-built lines below
- G4 SIENNA: `2026-09-30_sienna_int8_g4.txt` (farm runs `g8*`; GATE G4: PASS; regression 35/35 exact at N = 16 and 32
  in both mesh modes and at random power-up, TFLite int8 layers equal to the interpreter at N16 T4 and N32 T8, fp32 /
  bf16 identical in results, cycles and output words; N = 64 deferred to the final sweep)
- G3 SystolicMesh: `2026-09-29_mesh_gate_int8.txt` (Task 15; VERDICT: PASS at N = 8-32, every tile size, both collapse
  modes, random power-up; fp32 / bf16 cycles identical; N = 64 deferred to the final sweep)
- G2 GPNAE: `2026-09-29_gpnae_gate_int8.txt` (Task 12; VERDICT: PASS for correctness, the lane bit-exact everywhere;
  accuracy against GPNAE's tolerance over the full Q4.11 range: SELU 0/262144 (over the Q4.11 range only) and tanh
  0/65536 outside, sigmoid 3370/65536 outside then, from saturation below x = -3.5 (closed 2026-10-11 by the sigmoid
  ladder, sienna-int8-residual G2, `history/2026-10-11_g2_sigmoid_ladder_int8.txt`: 0 of 65,536 outside, a hard gate). Rerun 2026-10-01 after SELU fix A (farm
  run `gb_c3_g2b`, not in `history/`): positive SELU is exact to lambda * x < 512 (x < 487.29) and saturates beyond;
  the not-gated SELU case s_in = 0.21875 is 0 of 256 outside, worst 1 LSB (was 49 of 256, 102 LSB), and 64 positive
  SELU sets per seed, x = 0 to past the limit, are bit-exact. Open accuracy items then: sigmoid below x = -3.5 (closed,
  above), and SELU past x = 487.29 (the host guard rejected it; closed 2026-10-12 by sienna-int8-residual Task 1.16's
  block-float post stage: no 487.29 limit, see the Superseded bullet under As built); the int8 regression's `matmul_large_selu` (lane inputs 19-68 at
  N = 8-64, default seed) now has 0 saturated inputs (measured at N = 16 and 32; at N = 8 and 64 it follows from
  68 < 487.29) and passes against the unsaturated golden)
- G1 ArithmeticLibrary: `2026-09-29_aril_gate_int8.txt` (Task 8; VERDICT: PASS, all units bit-exact; fxMac sweeps
  2.58e10 results, 0 errors)
- G0 oracle: `2026-09-29_g0_oracle_int8.txt` (Task 2; G0: PASS, ROUNDING: DOUBLE pinned; 24,832,000 outputs,
  0 mismatches against BUILTIN_REF with DOUBLE rounding, SINGLE differs in 11,332; TensorFlow 2.18.1)

**REQUIRED BACKGROUND:** the `sienna-uniform-format` skill (one number format per build; this is its sub-project 2)
and the `sienna-rtl` skill.

## Goal (agreed with Soham, 2026-09-29; superseded 2026-10-17 by sienna-int8-residual Task 2.6b)

**Today:** the int8 path is generic (`int8Requantizer`, `int8QuantizedAdder`, any scale the host encoder accepts) and every
int8 output is gated on the true function, |hw - t| <= max(1% |t|, one step) (10% for activations); TFLite models are test
vehicles whose interpreter agreement is reported, not gated. The 2a goal below is history.

**History (2a):** an int8 build of SIENNA whose results are **bit-exact against TFLite's own int8 kernels** wherever TFLite defines the
operation: conv and fully connected layers with per-channel symmetric int8 weights, int8 activations with zero points,
int32 bias, TFLite's fixed-point requantize, and ReLU / ReLU6 fused as the requantize clamp. Results are then
comparable with published MLPerf Tiny int8 numbers.

Split in two: **2a** (this spec) is the hardware and its DV, proven on the regressions and on single-layer TFLite
int8 models. **2b** (own spec, after 2a passes) runs the four MLPerf Tiny int8 models end to end.

## Decisions

| Decision | Choice | Why |
|---|---|---|
| Reference (oracle) | TensorFlow installed into `sienna_jobs/venv`; its interpreter with the reference kernels (`BUILTIN_REF` op resolver); its converter for single-layer int8 test models | Soham: TFLite's own kernels, not our reading of them |
| Format selection | `EXP_W = 0, MAN_W = 7` is int8; `DATA_WIDTH = 1 + EXP_W + MAN_W = 8` unchanged; `sienna_fmt_pkg::is_int(exp_w)`; `supported()` accepts (0, 7); anything else fails elaboration with `$fatal` | same two knobs as fp32 / bf16 |
| Accumulate width | `ACC_W` = `sienna_fmt_pkg::acc_w` = 32 in every format (int32 for int8, fp32 for floats): PE products and partial sums, reducer tree, bias input. `OUT_W` = `out_w`, the mesh result word: 32 for int8 (mesh result memory and wide read into requantize), `DATA_WIDTH` for floats (bf16 results narrowed to 16 bits at the reducer's write) | a dot product of int8 needs int32; bf16 sums in fp32 since 2026-10-09 (`sienna-bf16-fp32-accum`), the uniform principle's second exception |
| Storage | int8 for host operands, staging banks, weight cache; int8 again from requantize on (lanes, activation banks, pooling, dropout, output) | where int8 saves area and bandwidth |
| Mesh arithmetic | int8 x int8 -> int16 sign-extended into an int32 two's-complement accumulate (wraps like TFLite); 1-cycle registered multiply and add, latencies from `sienna_fmt_pkg`, so U follows | no float unit needed; overflow impossible for K <= 133,000 (127 x 127 per product), documented, no saturation logic |
| Zero points | none in the mesh: weights are symmetric (zero point 0); the input zero-point term -z_a * sum(w_c) is folded into the int32 bias by software; conv padding with z_a is done in the software im2col | TFLite's own algebra; keeps the mesh a plain integer array |
| Requantize | new stage, generated only when `is_int`: per int32 output of channel c, `y = MultiplyByQuantizedMultiplier(acc, M_c, shift_c) + z_out`, then `clamp(y, act_min, act_max)` (int8 range, ReLU, ReLU6 in one clamp) | exactly TFLite's conv / FC epilogue |
| Requantize rounding | whichever of TFLite's two variants (single or double rounding) the installed reference kernels use; found and pinned by a test at G0, never assumed | the variants differ in the last bit |
| Requantize placement | at the GPNAE lane feed: one pipelined unit per lane (~3 stages, 32 x 32 multiplier) on the wide read; result memory stays int32 | unit count independent of T (32 lanes at N <= 32, 128 at N = 64); at the reducers it would be (N/T)^2 units (1,024 at N=64 T=2) |
| Requantize parameters | per set, like the bias: `M_c`, `shift_c` for the set's N output channels; layer-wide `z_out`, `act_min`, `act_max` in the set's configuration | sets of one layer share them; channels are the set's columns |
| Activation engine | GPNAE, fixed point (Soham's choice over a 256-entry LUT): the same Horner polynomial and barrel_mac / gpnae_poly structure, with 16-bit integer multiply and add units | one activation engine for every format |
| GPNAE number format | input int8 q -> `x = round(((q - z_in) * M_x) >> sh_x)`, int16 Q4.11 (range +/-16, saturating); 16 x 16 -> 32-bit products shifted back to Q4.11; 32-bit add (as built, SELU's positive branch departs: see SELU fix A under As built) | 8-bit intermediates cannot hold a polynomial's terms; 16 bits is 8x finer than any int8 output |
| GPNAE coefficients | re-encoded to 16-bit fixed point by `fit_poly_coeffs.py` into a new `poly_coeffs_int8.mem` (degree as the fit needs, as bf16 needed); fp32 / bf16 tables never change | published work; same kind of change as bf16's refit |
| Beyond the fitted range | the float lane's own ranges (tanh abs(x) <= 4, sigmoid abs(x) <= 3.5, SELU x >= -4); beyond them the lane outputs the saturated int8 value (tanh +/-127/128, sigmoid 0 / 255/256, SELU -lambda*alpha); `gpnae_tail` not instantiated in int8 builds | Soham 2026-09-29: same design as the other formats; the saturation error is judged by the tolerance (sigmoid ~2.8%, SELU ~1.9% at the thresholds, estimates) |
| GPNAE output | tanh: y * 128, zero point 0; sigmoid: y * 256, zero point -128 (TFLite's fixed output quantization); SELU: negative branch from the polynomial, positive branch lambda * x exact, per-layer `(M_out, sh_out, z_out)`; ReLU and linear pass through (already clamped) | TFLite's conventions where it has the op; SELU is not a TFLite op |
| GPNAE per-layer parameters | `M_x, sh_x` (input rescale) and SELU's `M_out, sh_out, z_out`, carried with the set's configuration | fixed per layer |
| Max pooling | Maxpool_2D's existing integer compare, pad -128 | exact: max commutes with monotonic requantize and activation |
| Dropout | inference: bypass; training: kept values unchanged, dropped values become the zero point, the 1/keep factor folded into the output scale (the next requantize absorbs it) | Soham 2026-09-29: a literal x2 shift saturates half the int8 range |
| Throughput | one MAC per PE per cycle, as today; int8 alone gives area and power | MAC packing is a later architectural step |

## Verification (bottom-up, a gate per level; the order of the bf16 work)

- **G0, oracle:** TensorFlow installed (quota checked first); requantize and int8 conv / FC Python reference, bit-exact
  against the TFLite interpreter (reference kernels) on thousands of random cases; the rounding variant recorded;
  single-layer int8 TFLite models (3x3 conv, fully connected) with known quantization generated for G4.
- **G1, ArithmeticLibrary:** each new unit gets the float units' DV (DPI reference TB, Makefile).
  int8 x int8 multiplier exhaustive (65,536 pairs); int32 adder corners incl. wrap plus random; 16-bit fixed-point
  multiply / add exhaustive where feasible; requantize unit corners (INT_MIN, largest multiplier, every shift) plus
  10^6 random against the G0 reference. fp32 / bf16 units unchanged.
- **G2, GPNAE:** the fixed-point lane bit-exact against `gpnae_model.py`'s int8 extension; every int8 input (256)
  for tanh, sigmoid, SELU at several input scales; accuracy judged by GPNAE's tolerance, as for fp32 and bf16 (Soham
  2026-09-29): relative error <= max(1%, 8 * eps) = 6.25% (eps = 2^-7) or absolute error <= 1 output LSB, reported,
  never a stop (a miss is an open accuracy item, as bf16's was);
  agreement with TFLite's int8 tanh / logistic reported, not gated. fp32 / bf16 lanes unchanged.
- **G3, mesh:** int8 bit-exact against an integer mesh model (numpy int64 matmul, int32 wrap; integer addition is
  associative, so order does not matter) at N = 8..64, every tile size, both collapse modes, random power-up.
  fp32 / bf16 cycles identical.
- **G4, SIENNA:** the regression in int8 with a bit-exact golden (mesh, requantize, GPNAE, pooling, dropout); the
  single-layer TFLite int8 models through the RTL equal the TFLite interpreter's outputs bit for bit; N / T
  performance sweep; the report's section 4 int8 columns (TOPS = 2 x MACs per second at the assumed clock).
  fp32 / bf16 unchanged.

## Working setup

An `int8` branch off `bf16` in all four repos, in a separate checkout at `/proj/work/spramanik/SIENNA_int8`, so fp32
and bf16 reruns keep snapshotting a clean tree (`snap_launch_tree.sh` with `TREE`). Push innermost first, as always.

## As built (departures from the design above)

- Requantize parameters of an accumulate group come from its activated pass, the last, like `activation_function_i`;
  the bias comes with the first pass (the mesh's rule). Partial passes may carry anything: the regression gives them decoys.
- The requantize stage is `src/lanes/requant_lanes.sv` (one `tfliteRequant` per lane, channel `(k * PER_LANE + b) % N`), 4 cycles
  (`req_lat()`; 3 before the split below) at the lane feed; `sienna_top` holds each set's parameters by set id and copies the per-channel words at `g_accept`.
  It rounds with `sienna_fmt_pkg::REQ_ROUNDING`, G0's variant (Task 3); `model_runner._check_rounding()` checks that the
  package, `ipu.REQ_ROUNDING` and `rounding.txt` agree.
- `sienna_layer` in int8 always takes a bias beat per column block; its int32 bias, multipliers and shifts come on
  `w_bias_i`, `w_req_mult_i`, `w_req_shift_i` beside it. A residual pass adds raw int8 codes (no rescale: 2b); in
  simulation an int8 layer configured with `cfg_residual_i` fails the assertion `a_int_no_residual` (final fix).
- Dropout in training drops to the output zero point of the set's activation (D-5 as corrected: `req_zp_i` after ReLU
  or linear, 0 after tanh, -128 after sigmoid, `gp_zout_i` after SELU).
- Test stimulus is quantized per accumulate group as TFLite PTQ would (zero points by `rint`, not the converter's nudging);
  SELU's output scale is calibrated from each set's data.
- Task 2: DOUBLE is what TensorFlow 2.18.1's reference kernels (`BUILTIN_REF`) do; the default optimized resolver
  matches SINGLE instead, so the pin is tied to that TensorFlow build.
- Task 10: the int8 degrees are `SETS_INT8 = {1: (0, 2), 2: (9, 3), 3: (16, 3)}` (SELU 2, sigmoid 3, tanh 3), from the
  fit on the dense sweep; Task 12's refit over the full Q4.11 range left the table byte-identical.
- Task 10: `gpnae_model`'s SELU rounding reads `REQ_ROUNDING` from GPNAE's own `sienna_fmt_pkg.sv`, not SIENNA's
  `rounding.txt`, so the GPNAE checkout stands alone.
- Task 11: `gpnae_poly_int8`'s G_RUN leaves on barrel_mac's `done_o` for a one-element group (the float lane's G_RUN,
  copied, hung); the published float lanes' same latent hang is fixed the same way since (Soham 2026-09-30):
  `gpnae_poly` in GPNAE 892eb7c, the Taylor lane `gpnae` in e6014b9, each with SINGLE lines in its TB.
- Task 12: GPNAE's lane bench drove writes 1 ns after each clock edge in int8 mode (the zero-delay drive tripped the FIFO's
  full assertion at 32 writes per batch); float modes unchanged.
- Task 16: PINMISSING is fatal in this flow, so `sienna_top`'s ten new inputs were tied off (`'0`) in its four
  instantiations until Task 19 connected them.
- Task 20: the regression's `zp_random` key draws distinct per-set zero points and clamps (`req_random` draws only
  multipliers and shifts); int8 has 35 tests, the plan's 33 plus `int8_mixed_act_train` and `int8_pad_negative_tanh`.
- Task 21: the TFLite path uses only the model's own words: the multipliers and shifts from the G0 npz and the model's
  int32 bias tensor (with the -z_in * sum(w) fold), never the regression's `requant_params` or `fold_bias`.
- Task 22: the performance model counted 3 requantize cycles in an int8 ReLU / linear activation stage; since 686d21b
  (5a) it does not (`per_lane + 4` in every format, still 1 above measured), because that set leaves the stage while
  its beats drain. Its GPNAE lane model counted only the Horner rounds, 50-76 cycles per set short in every format;
  5b replaced it (see the activation-model line).
- N = 64 (Soham 2026-09-29): skipped while testing; G3 and G4 ran N = 8-32, and every N = 64 run (int8 and the fp32 /
  bf16 references, both collapse modes) is one final sweep after check-in.
- Final fix: int8 ReLU relies on the host clamp. `sienna_top` (its `!IS_INT &&` ReLU bypass) and `gpnae_poly_int8` both
  pass ReLU through unchanged, so the requantize clamp must be `[max(req_min, req_zp), req_max]`. The TFLite flow and
  `regression.py` always set it; a host that leaves `req_min = -128` with a zero point above -128 gets linear output.
- Final fix: SIENNA commits d73a6c3, c17573d, 8c132cf and 3c9f41f do not build alone (the plan's RTL-first split);
  skip them when bisecting, and GPNAE 71e9b75 and c35d24b too (SELU fix A split the same way, RTL first).
- Superseded 2026-10-12 by Task 1.16 (the block-float bullet below; this and the SELU fix A bullet are history): the int8 host lowering (`model_runner`) rejected SELU layers whose input range reaches x = 487.29, where
  lambda * x leaves int32 in 2^-22; the regression's SELU tests print "SELU saturation: k of n lane inputs at
  x >= 487.29" and check any such input bit-exact against the saturating golden. The one check is
  `model_runner.selu_saturates(mx, shx, z_in, q)` (regression.py imports it), the lane's own unsaturated rescale of code q reaching
  `gpnae_model.SELU_POS_SAT` (997960 in 2^-11), positive side only.
- Superseded 2026-10-12 by Task 1.16 (history): SELU fix A (Soham 2026-09-30): the SELU post stage worked in 2^-22: x * P and -lambda*alpha * 1.0 as they are, and
  lambda * x on the unsaturated 24-bit rescale (POSTM is `intMultiplier` W = 24), floored by 2^3 and saturated to
  int32; `(gp_mout, gp_shout)` = QuantizeMultiplier(2^-22 / s_out), not 2^-25 as D-4 says. The regression calibrates
  SELU's output scale on lane inputs clipped to [-16, 487.29], not [-16, 16]. Lane latency unchanged. The one
  dense-sweep output it changed (x = 5791, s_in = 1/32: 75 -> 76, exact 75.498) comes from DOUBLE rounding on the
  coarser 2^-22 grid, in both branches, not from the floor: the new output is 0.502 LSB from exact, against 0.498.
- Superseded 2026-10-12 (sienna-int8-residual Task 1.16, Soham's 'fix all lanes'): the int8 SELU post stage is block-float. It multiplies the unrounded r = (q - z_in) * mx (sign from r) in 2^-(shx+18) units, which fit int32 for every legal parameter, and the host sets mout = QM(s_in / (2^7 mx s_out)), saturated to (2^31 - 1, 0) where QM would left-shift. There is no 487.29 limit, no selu_saturates check and no host SELU refusal; the true-function gate (truth.py) passes every int8 set. SELU ROM rows 0-2 are 3451/1238/151. Input scales >= 16 stay refused for every activation until the restructure.
- D-8 in `gpnae_poly_int8` (2026-10-01): FSM state, counters and valid bits are reset; its data registers (buffers,
  unit operands, element tags, `final_result_o`) load in a reset-free `always_ff`.
- Requantize drain overlap (5a, 2026-10-01): the requantize pipeline carries per-beat parameters, and the next set's
  activation fill overlaps the drain. `tfliteRequant` takes mult, shift, zp, min and max at stage 1; `sienna_top`
  pipelines each beat's destination (ReLU / linear flag, activation bank, element index) beside it for `req_lat()`
  cycles. An int8 ReLU or linear set leaves the activation stage once its last wide read is in; its bank is marked
  full, once, when that beat leaves (a partial set waits out a drain). N = 32 ReLU 39 -> 36 cycles per set, as fp32 (36.5 since the split);
  GPNAE sets unchanged (the lanes, not the drain, hold the stage). `TB_sienna (pipeline)` fails if a drain held a waiting
  result and never overlapped. D-8 in `sienna_layer`: `mult_buf` / `shift_buf` load without reset.
- Drain-overlap hardening (2026-10-01): int8 has 37 tests. `int8_mixed_bypass_lane_nopool` (relu, tanh, linear, selu,
  no pooling, `zp_random` and `req_random`) drains a ReLU or linear set into a GPNAE set's fill, and
  `int8_accum2_mixed_bypass_nopool` puts a partial set behind each draining one; both are bit-exact at N = 16 and 32.
  `TB_sienna (pipeline)` fails a pass in which a draining ReLU or linear set still holds the stage while the next set could
  start (7d9d9b7's RTL at `req_lat()` 3: 3 cycles per set) or a partial set passes during a drain, and prints the
  overlap-into-lane-set and partial-set-held counts. `sienna_top`'s `a_rq_one_set` (int8, simulation only: a set's first
  beat never enters the requantize pipeline while a beat is in it) is stricter than the real bank-reuse hazard: each beat
  carries its own sideband, so two sets' beats could share the pipeline safely. It holds at `req_lat()` = 4 by
  construction with 0 margin, from the fixed 5-cycle chain (last read t, `g_done` t+1, G_IDLE t+2, G_FEED t+3, read
  enable t+4, `wide_valid` t+5); its firing at 5 marks where the invariant stops, not where the design breaks.
- Requantize overlap (2026-12-03): timing raised REQUANT_LATENCY 4 -> 11, and the grant guard that kept `a_rq_one_set`
  (`RQ_HOLD` = RQL - 2 stages empty) then held every int8 ReLU set 9 cycles: N = 32 44 cycles per set against fp32's 36.
  The guard and `a_rq_one_set` are gone; `rq_room` now waits only for add beats (`a_rq_add_alone`: a set's first beat
  never enters while an add set's beats are in requantize or `add_lanes`), so sets' beats share requantize, each with its
  own tags, at any `req_lat()`. `gpnae_busy_o` now includes `rq_drain`, so TB_sienna's overlap check sees a draining
  set as activation busy.
- Activation model (5b, 2026-10-01): `lane_stage` (regression.py's perf section, was `perf_analysis.lane_stage`) walks the lane FSMs per group of 16 (capture, load,
  barrel_mac's rounds, drain and emit, the post stage, emit, G_NEXT) and, in fp32 and bf16, gpnae_tail's op chain per
  tail element on its 4 contexts, on the bit-exact mesh model's inputs. Against the g8p and ov_5a runs (N = 8-64, every
  T and format) it is exact or 1-7 cycles (at most 0.4%) low; gpnae_tail's shared-unit grants and one result per cycle
  are left out, so it is a lower bound per set. Since the split it reads mul_lat, add_lat, fx_lat and req_lat from
  `sienna_fmt_pkg` and K and TAIL_CONTEXTS from `gpnae_poly` (it fails if they change form or sienna_top overrides
  them); at `req_lat()` 4 it equals measured on every int8 lane config at N = 8, 16 and 32.
- Requantize split (Soham 2026-10-01): `tfliteRequant` is 4 stages and `req_lat()` 4 (AriL cb46ced). A Yosys / ABC
  generic-gate depth study (`testbenches/results/int8/logic_depth.log`) found stage 3, four carry chains in series (the
  RoundingDivideByPOT compare, its +1, the + zp add, two clamps), at 69 gates in DOUBLE and 75 in SINGLE, against 25 and
  24 for the fp32 multiplier and adder; stage 3 now ends at q, the rounded shift (zp, act_min, act_max carried beside it),
  and stage 4 adds zp and clamps. Stage by stage (the probes) the stages are 8, 46, 34-35 and 40-41, so the worst is
  stage 2 at about 46 (1.8x fp32); mapped as a whole unit every variant reads 52-54 (stage 4, identical logic, is 44 in
  DOUBLE and 53 in SINGLE: ABC noise of about 20%), from 69-75. All consumers take `req_lat()`. Results unchanged bit
  for bit (G1, G2, G4 words identical); cycles +1 per single set, +1 to 17 per streamed pass, G2 STREAM +22. Cost:
  a bank is marked full one cycle later, so at N = 32 the int8 ReLU / linear stage alternates 36 and 37 cycles while it
  waits for pooling to free a bank, 36.5 per set (+1.4% at N = 32; N = 16 stays 19); a third activation bank would
  remove it, Soham's option. The split also costs every int8 GPNAE lane set (tanh, SELU) one cycle per set wherever
  activation is the bottleneck (lane stage 53 -> 54 at N = 8): G4 (19bf4a7) to final (715fe28), tanh 56 -> 57 at
  N = 8, 107 -> 108 at N = 16, 365 -> 366 at N = 32 and 64; SELU 52 -> 54 at N = 8 (+3.8%), 96 -> 97, 327 -> 328
  (perf runs g8p_* against fnp_* / fn64p_*); mesh- and host-bound points and fp32 / bf16 are unchanged. With it, `TB_sienna (pipeline)`'s drain-overlap absence check counts only
  cycles that do not accept the next set (`!g_accept`): the last beat can now leave in the accept cycle, which held
  nothing; 7d9d9b7's RTL still fails the check.
- Taylor lane capture fix (Soham 2026-10-01, GPNAE a3d580c): `gpnae`'s G_CAP read the FIFO head as soon as `empty_o`
  fell, but a word written into an empty FIFO reaches `data_o` 3 edges later, so a held `last_i`, `last_i` on or one
  cycle after the write, and G_NEXT or G_WAIT -> G_CAP after a refill of a drained FIFO captured a stale word. It now
  waits until `empty_o` was low at the last two edges; every capture that was correct keeps its cycle (fpref
  identical). `TB_gpnae`'s TIMING lines drive all five timings (old RTL fails them, new passes). A write into a partly
  drained FIFO still reorders words (InputFIFO is a slot pool), in both lanes.

## Out of scope (2a)

- 2b: the four MLPerf Tiny int8 models end to end (residual ADD rescale, average pooling, depthwise conv, softmax,
  obtaining the official int8 models).
- Packing several int8 MACs per PE per cycle.
- LUT activations (declined 2026-09-29).
- Quantization other than TFLite's standard one: per-channel symmetric weights, asymmetric int8 activations.
  No uint8, no int16 activations.

## Risks

1. The interpreter's optimized kernels can round differently from its reference kernels: the oracle forces
   `BUILTIN_REF`.
2. The per-lane 32 x 32 requantize multiplier is the largest new unit (128 at N = 64); G4 reports its area estimate
   next to fp32 / bf16. Fallback if too large: time-share it across lanes, at a known throughput cost.
3. An activation may miss the tolerance at every degree 16 bits allow (tanh most likely: its polynomial runs on
   u in [0, 16]); G2 then reports it as an open accuracy item for Soham, as bf16's accuracy was, and work continues.
4. SELU has no TFLite op: its output scale in the regression tests is calibrated from each test's data range, as
   TFLite post-training quantization would.
5. fp32 and bf16 must not move: every int8 path is under generate blocks, every gate reruns both suites.
6. `/proj/work` quota: TensorFlow (~600 MB) and a second checkout; a full quota once truncated builds.
