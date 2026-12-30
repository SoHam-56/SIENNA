#!/usr/bin/env python3
"""SIENNA's host software stack: lowers TFLite models to the RTL's layer and set protocol and runs them on a backend (--action model, the default: models end to end, every matrix product on the pipeline, with the host doing only what the hardware has no unit for: reshapes, softmax, LayerNorm, GELU, max pooling of images, the LSTM's Hadamard products; --action tflite: the int8 TFLite layers)."""

# Contents, in the order a driver / compiler is layered (sections call each other through these names; 1-4 are what a driver needs):
#   1. Numerics         op_round, fmt_bits, quant_act, quant_weights, fold_bias, requant_params, requantize, encode_scales, int8_layer_exact, add_words, qadd_codes, exact_sum, exact_layer; layer_scales, fc_acc, conv2d_acc
#   2. Frontend         load_tflite, load_npz_model, load_model, lower_op, fuse_add, im2col, job_reference; int8 TFLite layers: load_int8_graph, load_layer, job_of, add_record_of_tflite;
#                       BERT: load_safetensors, wordpiece, bert_tokens, layernorm, gelu, bert_forward (the encoder as GEMM jobs and host ops)
#                       LSTM: load_lstm_npz, lstm_forward (the cell as three lane jobs per step and host elementwise ops), ecg5000
#   3. Middle end       tile_job (sets), format_layer and layer_epilogue (a layer's streams), pack_jobs, unpack, pack_precheck, packable
#   4. Device protocol  write_layer and read_outputs (TB_sienna (layer)'s layer and result files), write_sets (TB_sienna (sets)'s set file)
#   5. Device build     write_build_pkg (test_config_pkg.sv), write_sv_package, _config_items, design_credits, COLLAPSE_K
#   6. Backends         RtlLayer (TB_sienna (layer)), RtlSets (TB_sienna (sets)), Emulator (numpy)
#   7. Runtime          run_checked, maxpool2d, execute, execute_int8 (quantize_input, avgpool_int8, softmax_int8, tflite_run), macs_of; the model gate: check_layer, judge, layer_bound, tie_within_bound, gate_verdict, the bounds (LAYER_BOUND, SCORE_BOUND, REPORTED), test-only faults
#   8. CLI              model_main (model_int8_run for FMT=int8; bert_run and lstm_run for those model names; tally_add), model_pack_run / model_pack_main (make pack's real layers), tflite_main, tflite_pack_main, main

import argparse
from dataclasses import dataclass
import glob
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
import unicodedata

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # the SIENNA repository
SIM = os.environ.get("SIENNA_SIM", "verilator")  # the simulator: make SIM=vcs exports SIENNA_SIM=vcs to every flow it starts
SIM_DIR = os.path.join(ROOT, "VCS" if SIM == "vcs" else "Verilator")  # make vcs builds <top>_sim there, as make verilator does in Verilator/
SIM_TARGET = "vcs" if SIM == "vcs" else "verilator"
# xsim's $error is "Error: <message>" with no quote; its two known false firings (sim_differences D6/D10, the bank-final assertions) are left out
XSIM_FALSE = r"SystolicArray: read or release with no final set|ProcessingElement: bank \d+ released before its set was final"
FIRED = re.compile(r'Assertion failed|%Error|%Fatal|\[FATAL\]|\[FAIL\]|^(?:Error|Fatal): "|^Error-\[|: started at .* failed at|^(?:Error|Fatal): (?!"|' + XSIM_FALSE + ')', re.M)  # Verilator's and VCS's forms
LICENSE = re.compile(r"(?i)failed to obtain license|cannot connect to the license server|license server[^\n]*(?:down|refus|unavailable)")


def sim_exit_reason(tag: str, rc: int, text: str) -> str:
    """A simulator that returned without the bench's summary line (and fired nothing): said as that, naming a license refusal when the text has one,
    so it is not mistaken for a bench check that did not run (host 2754772: 20 points refused a VCS license read as missing coefficient checks)."""
    m = LICENSE.search(text)
    return f"{tag}: the simulator exited (status {rc}) without the bench's output" + (f": license refused ({m.group(0).strip()})" if m else "")
sys.path.insert(0, ROOT)
sys.path.append(os.path.join(ROOT, "GPNAE", "scripts"))  # appended: the submodules have their own regression.py, which must not shadow ours
sys.path.append(os.path.join(ROOT, "SystolicMesh", "scripts"))
import gpnae_model  # noqa: E402
import mesh_model  # noqa: E402
from mesh_model import fpu  # noqa: E402
sys.path.append(os.path.join(ROOT, "SystolicMesh", "commonLib", "Arithmetic", "models"))
import ipu  # noqa: E402
import truth  # noqa: E402
import fmt_pkg  # noqa: E402  the one parser of fmt_pkg's define map
import fourstate  # noqa: E402  4-state safe parsing: an x or z word or count fails its test by name


# ── 1. Numerics: the reference arithmetic the host must reproduce ────────────

# Activation control words: 001/010/011 are the GPNAE polynomial modes, 100/101 bypass the polynomial.
# No entry for 0 on purpose: a code the RTL does not implement must not be reachable from a test.
ACTIVATION_CODES = {"selu": 1, "sigmoid": 2, "tanh": 3, "relu": 4, "linear": 5}
# Number formats a build may use, as (exponent bits, mantissa bits); every word of the pipeline is in the build's format.
FORMATS = {"fp32": (8, 23), "bf16": (8, 7), "int8": (0, 7)}  # int8: EXP_W = 0, 8-bit two's-complement codes


def op_round(x: np.ndarray, fmt: str) -> np.ndarray:
    """x rounded to the operand format (nearest, ties to even), as float32; subnormals flush to zero as the RTL reads them."""
    x = np.asarray(x, dtype=np.float32)
    if fmt == "fp32":
        return x
    if fmt == "int8":  # int8 codes, as float32 values holding integers
        return np.clip(np.rint(x), -128, 127).astype(np.float32)
    if fmt == "bf16":
        u = x.view(np.uint32).astype(np.uint64)
        u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
        y = u.astype(np.uint32).view(np.float32)
        return np.where((u.astype(np.uint32) & 0x7F800000) == 0, np.copysign(np.float32(0), y), y).astype(np.float32)
    h = x.astype(np.float16)
    h = np.where((h.view(np.uint16) & 0x7C00) == 0, np.copysign(np.float16(0), h), h)
    return h.astype(np.float32)


def op_hex(data, fmt: str) -> list:
    """Values as hex words of the operand format, after rounding: 8 digits for fp32, 4 for bf16 and fp16."""
    v = op_round(np.asarray(data, dtype=np.float32).flatten(), fmt)
    if fmt == "int8":
        return [f"{int(b) & 0xFF:02x}" for b in v.astype(np.int64)]
    if fmt == "fp32":
        return [f"{int(b):08x}" for b in v.view(np.uint32)]
    bits = (v.view(np.uint32) >> 16) if fmt == "bf16" else v.astype(np.float16).view(np.uint16)
    return [f"{int(b):04x}" for b in bits]


# The published Taylor lane's terms per activation; no RTL reads them (the lanes' degrees are coefficient-memory data), kept for the untracked run_real_model.py.
ACTIVATION_TERMS = {"selu": 14, "sigmoid": 15, "tanh": 30, "relu": 0, "linear": 0}


def activation_to_code(act: str) -> int:
    key = act.lower()
    if key not in ACTIVATION_CODES:
        raise ValueError(
            f"unsupported activation {act!r}: GPNAE implements only "
            f"{sorted(ACTIVATION_CODES)}. Control word 0 is not a pass-through "
            f"mode -- selecting it stalls the pipeline until timeout."
        )
    return ACTIVATION_CODES[key]


def get_polynomial_terms(act: str) -> int:
    key = act.lower()
    if key not in ACTIVATION_TERMS:
        raise ValueError(f"unsupported activation {act!r}")
    return ACTIVATION_TERMS[key]


def apply_activation(x: np.ndarray, act: str) -> np.ndarray:
    act = act.lower()
    if act == "selu":
        alpha = 1.6732632423543772848170429916717
        scale = 1.0507009873554804934193349852946
        return scale * np.where(
            x > 0, x, alpha * (np.exp(np.clip(x, -50, 50)) - 1)
        ).astype(np.float32)
    if act == "sigmoid":
        return (1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))).astype(np.float32)
    if act == "tanh":
        return np.tanh(x).astype(np.float32)
    if act == "relu":
        return np.where(x > 0, x, np.float32(0.0)).astype(np.float32)
    return x.copy()  # linear


def fmt_bits(x, fmt: str) -> np.ndarray:
    """Values already rounded to the format (op_round), as its bit patterns."""
    x = np.asarray(x, dtype=np.float32)
    return np.array([int(h, 16) for h in op_hex(x, fmt)], dtype=np.int64).reshape(x.shape)


def bits_float(b, fmt: str) -> np.ndarray:
    f = fpu.FORMATS[fmt]
    return (np.asarray(b, dtype=np.int64) << (23 - f.m)).astype(np.uint32).view(np.float32)


def wrap32(x) -> np.ndarray:
    """int64 values wrapped to int32, as the mesh's two's-complement accumulate does."""
    return ((np.asarray(x, dtype=np.int64) + (1 << 31)) % (1 << 32)) - (1 << 31)


def imatmul(a, b) -> np.ndarray:
    """Exact integer product: int8 x int8 terms and their sums stay below 2^53, so float64 holds every partial sum."""
    return np.rint(np.asarray(a, np.float64) @ np.asarray(b, np.float64)).astype(np.int64)


def quant_act(x) -> tuple:
    """(q, scale, zero point) of an activation tensor as TFLite PTQ picks them: asymmetric int8 over its range widened to hold 0."""
    x = np.asarray(x, dtype=np.float64)
    lo, hi = min(0.0, float(x.min())), max(0.0, float(x.max()))
    scale = (hi - lo) / 255.0 if hi > lo else 1.0
    zp = int(np.clip(np.rint(-128.0 - lo / scale), -128, 127))
    return np.clip(np.rint(x / scale) + zp, -128, 127).astype(np.int64), scale, zp


def quant_weights(w) -> tuple:
    """(q, per-column scales) of a weight matrix as TFLite quantizes weights: symmetric per output channel, zero point 0, codes -127..127."""
    w = np.asarray(w, dtype=np.float64)
    s = np.max(np.abs(w), axis=0) / 127.0
    s = np.where(s > 0, s, 1.0)
    return np.clip(np.rint(w / s[None, :]), -127, 127).astype(np.int64), s


def fold_bias(bias, s_a: float, s_w, z_a: int, B_q) -> np.ndarray:
    """The mesh's int32 bias: TFLite's bias minus z_a * sum_k B_q[k, c], so the mesh's sum of a * w is TFLite's sum of (a - z_a) * w."""
    B_q = np.asarray(B_q, np.int64)
    b_q = np.zeros(B_q.shape[1], np.int64) if bias is None else \
        np.rint(np.asarray(bias, np.float64) / (s_a * np.asarray(s_w, np.float64))).astype(np.int64)
    return wrap32(b_q - z_a * B_q.sum(axis=0))


def requantize(acc, rq: dict) -> np.ndarray:
    """ipu.requantize (int8Requantizer, bit-exact) of int32 sums (rows x channels) with channel c's mantissa and shift on column c."""
    acc = np.asarray(acc, np.int64)
    m = np.broadcast_to(np.asarray(rq["mult"], np.int64)[None, :acc.shape[1]], acc.shape)
    s = np.broadcast_to(np.asarray(rq["shift"], np.int64)[None, :acc.shape[1]], acc.shape)
    return np.asarray(ipu.requantize(acc, m, s, rq["zp"], rq["amin"], rq["amax"]), np.int64)


def encode_scales(scales):
    """(mult, shift) arrays of ipu.encode_scale per real scale."""
    pairs = [ipu.encode_scale(float(x)) for x in np.atleast_1d(scales)]
    return np.array([m for m, _ in pairs], np.int64), np.array([e for _, e in pairs], np.int64)


def code_scales(mult, shift) -> np.ndarray:
    """The real scales mult 2^-shift that requantize words hold exactly."""
    return np.ldexp(np.asarray(mult, np.float64), -np.asarray(shift, np.int64))


def requant_params(acc, s_a: float, s_w, act: str, rng=None, zq=None) -> dict:
    """Requantize and GPNAE parameters for int32 sums acc (rows x channels), asymmetric min/max calibration; with rng, random words per channel."""
    acc = np.asarray(acc, np.int64)
    s_w = np.asarray(s_w, np.float64)
    real = acc * (s_a * s_w)[None, :]
    if act == "relu":
        real = np.maximum(real, 0.0)
    _, s_out, z_out = quant_act(real)
    ratio = np.array([s_a * float(s) / s_out for s in s_w], np.float64)  # each channel's real scale s_a s_w / s_out
    mult, shift = encode_scales(ratio)
    if rng is not None:  # random words: every normalized mantissa, shifts 24..36 (scales in [2^-13, 1)), each its own exact scale
        mult = rng.randint(1 << 23, 1 << 24, s_w.size).astype(np.int64)
        shift = rng.randint(24, 37, s_w.size).astype(np.int64)
        ratio = code_scales(mult, shift)
    mx, shx = gpnae_model.rescale_params(s_out)
    rq = dict(mult=mult, shift=shift, zp=z_out, amin=max(-128, z_out) if act == "relu" else -128, amax=127,
              mx=mx, shx=shx, s_out=s_out, ratio=[float(x) for x in ratio])  # the real scales the requantize gate judges against
    if zq is not None:  # zp_random: the given (zero point, min, max) in place of the calibrated ones
        rq.update(zp=zq[0], amin=zq[1], amax=zq[2])
    x = (requantize(acc, rq) - rq["zp"]) * s_out  # the lane's real inputs
    _, s_selu, z_selu = quant_act(apply_activation(np.maximum(x, -16.0).astype(np.float32), "selu"))  # Q4.11's floor; SELU is flat there
    mout, shout = gpnae_model.selu_out_params(s_out, mx, s_selu)  # the lane's SELU accumulator, 2^-(shx + 18), to its int8 code (D-4)
    rq.update(mout=int(mout), shout=int(shout), zout=z_selu, s_selu=s_selu)
    return rq


_INT8_LANES = {}


def int8_lane(mem=None):
    """gpnae_model's int8 lane on the coefficient memory mem (default: the lanes' reset image)."""
    if mem is not None:
        return gpnae_model.Lane(gpnae_model.FORMATS["int8"], mem)
    if "int8" not in _INT8_LANES:
        _INT8_LANES["int8"] = gpnae_model.Lane(gpnae_model.FORMATS["int8"])
    return _INT8_LANES["int8"]


def activate_int8(R, act: str, rq: dict, tier: int = 0, mem=None) -> np.ndarray:
    """The int8 lane stage: ReLU and linear pass the requantized value, the others run the fixed-point lane with the set's parameters,
    at a tier of a coefficient memory (default the reset image)."""
    code = activation_to_code(act)
    R = np.asarray(R, np.int64)
    if code in (4, 5):
        return R.copy()
    par = gpnae_model.Int8Params(mx=rq["mx"], shx=rq["shx"], zin=rq["zp"], mout=rq["mout"], shout=rq["shout"], zout=rq["zout"])
    return np.asarray(int8_lane(mem).run(R, code, par, tier), np.int64)


# ── the lanes' coefficient memory: the host's loader and its tier choice ──

def coef_writes(mem) -> list:
    """The load-path writes (address, data) that put a coefficient memory image (gpnae_model.Mem) into every lane."""
    return mem.writes()


def write_coef(path: str, mem) -> int:
    """A +coef= load file ("aaa dddddddd" per write) and beside it <path>.img, the image the bench checks the lanes against; returns the count."""
    w = coef_writes(mem)
    with open(path, "w") as fh:
        fh.write("".join(f"{a:03x} {d & 0xFFFFFFFF:08x}\n" for a, d in w))
    mem.write_contents(path + ".img")
    return len(w)


COEF_IMAGE = re.compile(r"COEF IMAGE : checks (\d+)\s+differ (\d+)")  # TB_sienna's coefficient-image check line, every mode


def coef_image_ran(text: str, tag: str, loads: int) -> None:
    """The bench's coefficient-image check ran, after reset and each of loads loads at least, and found no difference; else RuntimeError."""
    m = COEF_IMAGE.search(text)
    if not m or int(m.group(1)) < 1 + loads or int(m.group(2)) != 0:
        raise RuntimeError(f"{tag}: the coefficient-image check " + (f"ran {m.group(1)} times, {m.group(2)} differing" if m else "did not report") +
                           f" (at least {1 + loads} checks, none differing, expected)")


def busy_writes(mem, act: str, tier: int = 0) -> list:
    """Four load-path writes that would change act's own words at tier if one landed: its descriptor's first two coefficient words
    inverted, its piece set pointed at another activation's words, and its first bound inverted (+coef_busy's corrupting writes)."""
    g = gpnae_model
    d = {"selu": g.D_SELU, "sigmoid": g.D_SIGP, "tanh": g.D_TANH}[act]
    ds, other = mem.desc[tier][d], mem.desc[tier][g.D_TANH if d != g.D_TANH else g.D_SELU]
    m = (1 << mem.act_w) - 1
    b = g.A_DESC + g.DESC_STRIDE * (tier * g.NUM_DESC + d)
    moved = g.Desc(**{k: v for k, v in vars(ds).items()})
    moved.base = other.base if other.base != ds.base else (ds.base + 1) % g.COEF_WORDS
    return [(ds.base, ~mem.words[ds.base] & m), (ds.base + 1, ~mem.words[ds.base + 1] & m), (b + g.F_SET, moved.set_word()),
            (b, ~ds.bounds[0] & m)]


def write_writes(path: str, w) -> int:
    """(address, data) writes as a +coef= or +coef_busy= file; returns the count."""
    with open(path, "w") as fh:
        fh.write("".join(f"{a:03x} {d & 0xFFFFFFFF:08x}\n" for a, d in w))
    return len(w)


def pick_tier(tol: float) -> int:
    """The cheapest tier whose tolerance is within tol: a layer that tolerates 10% runs tier 2, 5% tier 1, anything tighter tier 0."""
    ok = [t for t, v in enumerate(gpnae_model.TIER_TOL) if v <= tol + 1e-12]
    return max(ok) if ok else 0


def drop_zp(act: str, rq: dict) -> int:
    """D-5: dropout's drop value, the output zero point of the set's activation (SELU gp_zout, sigmoid -128, ReLU / linear zp, else 0)."""
    return {1: rq["zout"], 2: -128, 4: rq["zp"], 5: rq["zp"]}.get(activation_to_code(act), 0)


ADD_FIELDS = ("zp1", "zp2", "m1", "m2", "shift", "zpo", "amin", "amax")  # a layer's ADD words, add_words_t's order (add_<k>.mem)


def add_words(s1, z1, s2, z2, s_out, z_out, act: str, name: str = "") -> dict:
    """A layer's ADD words from its inputs' and output's real scales and zero points and the fused activation's clamp: the AddRecord of
    the generator's numbers through add_record_words."""
    lo, hi = ipu.activation_clamp(act if act in ("relu", "relu6") else "none", s_out, int(z_out))
    return add_record_words(AddRecord(float(s1), int(z1), float(s2), int(z2), float(s_out), int(z_out), int(lo), int(hi), name))


def add_record_words(rec: "AddRecord") -> dict:
    """int8QuantizedAdder's words for an ADD record (ipu.encode_add over s1 / s_out and s2 / s_out); ratios keeps those two for the
    true-function gate. A ratio outside the adder's domain raises ValueError naming the layer."""
    r1, r2 = rec.s1 / rec.s_out, rec.s2 / rec.s_out
    try:
        m1, m2, e = ipu.encode_add(r1, r2)
    except ValueError as x:
        raise ValueError(f"ADD layer {rec.name or '(unnamed)'}: {x}") from x
    return dict(zp1=rec.z1, zp2=rec.z2, m1=int(m1), m2=int(m2), shift=int(e), zpo=rec.z_out, amin=rec.lo, amax=rec.hi, ratios=(r1, r2))


def qadd_codes(q1, q2, add: dict) -> np.ndarray:
    """ipu.qadd (int8QuantizedAdder, bit-exact) of two int8 code arrays with a layer's ADD words."""
    return np.asarray(ipu.qadd(q1, q2, *[add[k] for k in ADD_FIELDS]), np.int64)


def add_lane_params(add: dict, s_out: float, y) -> dict:
    """The lane's words after an ADD: input zero point the ADD's zp_o, the rescale of s_out, SELU's output calibrated on the ADD's outputs y."""
    mx, shx = gpnae_model.rescale_params(s_out)
    x = (np.asarray(y, np.int64) - add["zpo"]) * s_out  # the lane's real inputs
    _, s_selu, z_selu = quant_act(apply_activation(np.maximum(x, -16.0).astype(np.float32), "selu"))  # as requant_params calibrates SELU
    mout, shout = gpnae_model.selu_out_params(s_out, mx, s_selu)
    return dict(zp=add["zpo"], amin=add["amin"], amax=add["amax"], mx=mx, shx=shx, mout=int(mout), shout=int(shout), zout=z_selu,
                s_out=s_out, s_selu=s_selu)


def int8_residual_exact(A_q, B_q, hw_bias, rq: dict, R_q, add: dict, ra: dict, act: str, tier: int = 0, mem=None) -> np.ndarray:
    """the layer contract's int8 residual output for one product, bit-exact: the conv's requantize (q1), the ADD with the residual codes R_q, the lane."""
    acc = wrap32(imatmul(A_q, B_q) + np.asarray(hw_bias, np.int64)[None, :])
    return activate_int8(qadd_codes(requantize(acc, rq), R_q, add), act, ra, tier, mem)


def int8_layer_exact(A_q, B_q, hw_bias, rq: dict, act: str, tier: int = 0, mem=None) -> np.ndarray:
    """the layer contract's int8 output for one product: int32 sums, per-column requantize, the lane; the layer engine neither pools nor drops out."""
    assert all(np.asarray(m).dtype == np.int64 and np.asarray(m).min() >= -128 and np.asarray(m).max() <= 127
               for m in (A_q, B_q)), "int8_layer_exact: operands must be int64 arrays of int8 values"  # as _golden_int8
    acc = wrap32(imatmul(A_q, B_q) + np.asarray(hw_bias, np.int64)[None, :])
    return activate_int8(requantize(acc, rq), act, rq, tier, mem)


def word_bits(x, fmt: str) -> np.ndarray:
    """Float32 values holding a float format's words (as read_outputs widens them) back to the words, unrounded."""
    return np.asarray(x, np.float32).view(np.uint32).astype(np.int64) >> (23 - FORMATS[fmt][1])


_LANES = {}


def exact_sum(passes, bias, act: str, N: int, fmt: str, T: int, collapse_k=None, tier: int = 0, mem=None) -> np.ndarray:
    """Bit-exact N x N result of one sum in a float format: mesh_model over its passes (A, B words) in order, the bias words in the reducer, then the
    GPNAE lane at tier of the coefficient memory mem (default the reset image)."""
    f = fpu.FORMATS[fmt]
    if mem is not None:
        lane = gpnae_model.Lane(f, mem)
    else:
        if fmt not in _LANES:
            _LANES[fmt] = gpnae_model.Lane(f)
        lane = _LANES[fmt]
    C = mesh_model.matmul(f, passes, N, T, COLLAPSE_K if collapse_k is None else collapse_k, bias)
    return lane.run(C, activation_to_code(act), tier)


def exact_layer(A, B, bias, act, N, fmt, T=4):
    """Bit-exact output of the layer contract for one product in a float format: per output tile, the depth blocks as passes in
    order (format_layer's order), the bias with the first, then the lane; T is the build's tile size."""
    M, K = A.shape
    C = B.shape[1]
    rt, ct, dt = -(-M // N), -(-C // N), -(-K // N)
    Ap = np.zeros((rt * N, dt * N), np.float32)
    Ap[:M, :K] = A
    Bp = np.zeros((dt * N, ct * N), np.float32)
    Bp[:K, :C] = B
    bp = np.zeros(ct * N, np.float32)
    if bias is not None:
        bp[: bias.size] = bias
    Y = np.zeros((rt * N, ct * N), np.int64)
    for c in range(ct):
        for r in range(rt):
            passes = [(fmt_bits(Ap[r * N:(r + 1) * N, t * N:(t + 1) * N], fmt), fmt_bits(Bp[t * N:(t + 1) * N, c * N:(c + 1) * N], fmt))
                      for t in range(dt)]
            b = fmt_bits(bp[c * N:(c + 1) * N], fmt) if bias is not None else None
            Y[r * N:(r + 1) * N, c * N:(c + 1) * N] = exact_sum(passes, b, act, N, fmt, T)
    return Y[:M, :C]


def layer_scales(w_scales, in_scale, out_scale, cout) -> np.ndarray:
    """Per output channel the real requantize scale s_in s_w[c] / s_out in float64 from the tensors' stored scales; one weight scale is per tensor."""
    ws = np.atleast_1d(np.asarray(w_scales, dtype=np.float64))
    return np.array([float(in_scale) * float(ws[c if ws.size > 1 else 0]) / float(out_scale) for c in range(cout)], np.float64)


def fold_input_zp(b_q, w_q, in_zp):
    """SIENNA's bias: b - in_zp * sum(w) per output channel, wrapped to int32, so the mesh sees no zero point."""
    w = np.asarray(w_q, dtype=np.int64).reshape(np.shape(w_q)[0], -1)
    return ipu.sx(np.asarray(b_q, dtype=np.int64) - int(in_zp) * w.sum(axis=1), 32)


def im2col_same(x_q, kh, kw, pad_value):
    """NHWC patches of a stride-1 SAME convolution padded with pad_value; rows (b, y, x), columns (kh, kw, cin)."""
    x = np.asarray(x_q, dtype=np.int64)
    b, h, w, c = x.shape
    ph, pw = (kh - 1) // 2, (kw - 1) // 2
    xp = np.pad(x, ((0, 0), (ph, kh - 1 - ph), (pw, kw - 1 - pw), (0, 0)), constant_values=pad_value)
    cols = [xp[:, dy:dy + h, dx:dx + w, :] for dy in range(kh) for dx in range(kw)]
    return np.stack(cols, axis=3).reshape(b * h * w, kh * kw * c)


def fc_acc(x_q, w_q, b_q, in_zp, folded=False) -> np.ndarray:
    """A fully connected layer's int32 sums sum_k (x - in_zp) w + b; folded=True is SIENNA's algebra (fold_input_zp bias), equal exactly."""
    x = np.asarray(x_q, dtype=np.int64)
    w = np.asarray(w_q, dtype=np.int64)
    b = np.zeros(w.shape[0], dtype=np.int64) if b_q is None else np.asarray(b_q, dtype=np.int64)
    return ipu.sx(x @ w.T + fold_input_zp(b, w, in_zp) if folded else (x - int(in_zp)) @ w.T + b, 32)


def conv2d_acc(x_q, w_q, b_q, in_zp, folded=False) -> np.ndarray:
    """A stride-1 SAME convolution's int32 sums (outside taps add nothing); folded=True pads with in_zp and folds the bias, equal exactly."""
    x = np.asarray(x_q, dtype=np.int64)
    w = np.asarray(w_q, dtype=np.int64)
    bsz, h, wd, _ = x.shape
    cout, kh, kw, _ = w.shape
    b = np.zeros(cout, dtype=np.int64) if b_q is None else np.asarray(b_q, dtype=np.int64)
    wm = w.reshape(cout, -1)
    if folded:
        acc = im2col_same(x, kh, kw, int(in_zp)) @ wm.T + fold_input_zp(b, w, in_zp)
    else:
        acc = im2col_same(x - int(in_zp), kh, kw, 0) @ wm.T + b
    return ipu.sx(acc, 32).reshape(bsz, h, wd, cout)


# ── 2. Frontend: each op becomes Y = sum_i X_i @ W_i + b, then an activation ─

@dataclass
class LayerRecord:
    """The neutral int8 conv / fully connected layer every importer produces: symmetric int8 weights, an int32 bias in units of
    s_in s_w[c], each output channel's real scale S[c] = s_in s_w[c] / s_out, the zero points and the fused activation's clamp."""
    kind: str  # "conv", "dw" (depthwise) or "fc"
    w_q: np.ndarray  # int8 codes: conv (cout, kh, kw, cin), dw (c, kh, kw, 1), fc (cout, cin)
    b_q: np.ndarray  # int32 bias per output channel, zeros where the layer has none
    scale: np.ndarray  # S[c], float64
    zp_in: int
    zp_out: int
    lo: int
    hi: int
    stride: tuple = (1, 1)
    pads: tuple = (0, 0, 0, 0)  # zero-point padding (top, bottom, left, right), explicit: each importer resolves its framework's rule
    name: str = ""
    s_out: float = None  # the output's real scale, for a layer whose output feeds an ADD
    clamp: tuple = (None, None)  # the fused activation's real range (None: unbounded), for the true-function gate


@dataclass
class AddRecord:
    """The neutral int8 ADD: y = (s1 (q1 - z1) + s2 (q2 - z2)) / s_out + z_out, clamped to [lo, hi]."""
    s1: float
    z1: int
    s2: float
    z2: int
    s_out: float
    z_out: int
    lo: int
    hi: int
    name: str = ""
    clamp: tuple = (None, None)  # the fused activation's real range (None: unbounded), for the true-function gate


FUSED_RANGE = {"none": (None, None), "relu": (0.0, None), "relu6": (0.0, 6.0), "relu_n1_to_1": (-1.0, 1.0)}  # a fused kind's real range


def real_range(relu=False, clip=None) -> tuple:
    """A following Relu and / or Clip(min, max) as a real range (None: unbounded)."""
    lo, hi = (None, None) if clip is None else (float(clip[0]), float(clip[1]))
    return (0.0 if lo is None else max(0.0, lo), hi) if relu else (lo, hi)


def clamp_codes(lo_real, hi_real, s_out: float, zp: int) -> tuple:
    """A real-valued clamp (None: unbounded) as int8 codes on an output of scale s_out and zero point zp, ties rounded up."""
    code = lambda v: zp + math.floor(v / s_out + 0.5)
    lo = -128 if lo_real is None else max(-128, code(lo_real))
    hi = 127 if hi_real is None else min(127, code(hi_real))
    return int(lo), int(hi)


def as_int8(codes, zps=None, unsigned=False):
    """Codes and zero points of an int8 or uint8 tensor as int8 ones: uint8 subtracts 128 from both (exact)."""
    shift = 128 if unsigned else 0
    c = np.asarray(codes, np.int64) - shift
    return c if zps is None else (c, np.asarray(zps, np.int64) - shift)


def _symmetric(w_zp, name):
    if np.any(np.asarray(w_zp) != 0):
        raise ValueError(f"layer {name or '(unnamed)'}: a non-zero weight zero point is not supported (SIENNA folds only the input zero point)")


def record_of_tflite(layer: dict, name: str = "") -> LayerRecord:
    """The TFLite importer's record: load_layer's tensors, scales from the stored float32 scales in float64 (layer_scales)."""
    inp, flt, b, out = layer["input"], layer["filter"], layer["bias"], layer["output"]
    _symmetric(flt["zp"], name)
    w = flt["data"].astype(np.int64)
    kind = {"CONV_2D": "conv", "FULLY_CONNECTED": "fc", "DEPTHWISE_CONV_2D": "dw"}[layer["kind"]]
    if kind == "dw":  # TFLite's 1 x kh x kw x C filter as (C, kh, kw, 1): one tap set per channel
        w = w.reshape(w.shape[1], w.shape[2], w.shape[3]).transpose(2, 0, 1)[:, :, :, None]
    cout = w.shape[0]
    bq = np.zeros(cout, np.int64) if b is None or b["data"] is None else b["data"].astype(np.int64)
    lo, hi = layer["act_range"]
    stride, pads = (1, 1), (0, 0, 0, 0)
    if kind in ("conv", "dw"):
        if layer.get("stride") is None or layer.get("same") is None:
            raise ValueError(f"layer {name or '(unnamed)'}: stride and padding are missing from the conv layer")
        stride = tuple(int(v) for v in layer["stride"])
        if layer["same"]:  # TFLite SAME: out = ceil(n / s), the odd pad at the end
            _, pt, pb = _same_pad(int(inp["shape"][1]), w.shape[1], stride[0])
            _, pl, pr = _same_pad(int(inp["shape"][2]), w.shape[2], stride[1])
            pads = (pt, pb, pl, pr)
    return LayerRecord(kind, w, bq, layer_scales(flt["scale"], inp["scale"][0], out["scale"][0], cout), int(inp["zp"][0]),
                       int(out["zp"][0]), int(lo), int(hi), stride, pads, name, float(out["scale"][0]), FUSED_RANGE[layer.get("fused", "none")])


def record_of_onnx(op: str, x_scale, x_zp, w, w_scale, w_zp, y_scale, y_zp, bias=None, strides=(1, 1), pads=None, relu=False,
                   clip=None, x_unsigned=False, y_unsigned=False, w_unsigned=False, group=1, dilations=(1, 1), auto_pad="NOTSET",
                   name: str = "") -> LayerRecord:
    """The ONNX importer's record for QLinearConv (w OIHW) or QLinearMatMul (w (K, N)), or their QDQ folding, from the initializers as
    numpy arrays: uint8 tensors become int8 by subtracting 128; a following Relu or Clip(min, max) is the clamp; pads [top, left, bottom,
    right] pass through as given; group, dilation and auto_pad SAME_* (resolve them to pads first) are refused."""
    w, w_zp = as_int8(w, w_zp, w_unsigned)
    _symmetric(w_zp, name)
    _, zin = as_int8(0, x_zp, x_unsigned)
    _, zout = as_int8(0, y_zp, y_unsigned)
    zin, zout = int(np.ravel(zin)[0]), int(np.ravel(zout)[0])
    if op == "QLinearConv":
        w = np.transpose(w, (0, 2, 3, 1))  # OIHW to OHWI
        if group != 1 or tuple(dilations) != (1, 1) or auto_pad not in ("NOTSET", "VALID"):
            raise ValueError(f"layer {name or '(unnamed)'}: group {group}, dilations {tuple(dilations)}, auto_pad {auto_pad}: only group 1, "
                             "dilation 1 and explicit pads are supported")
        p = [0, 0, 0, 0] if pads is None or auto_pad == "VALID" else [int(v) for v in pads]
        if len(p) != 4 or min(p) < 0:
            raise ValueError(f"layer {name or '(unnamed)'}: pads {list(pads)} are not four non-negative values")
        pads, kind = (p[0], p[2], p[1], p[3]), "conv"  # ONNX [top, left, bottom, right] to (top, bottom, left, right)
    elif op == "QLinearMatMul":
        w, kind, pads = w.T, "fc", (0, 0, 0, 0)
    else:
        raise ValueError(f"layer {name or '(unnamed)'}: {op} is not QLinearConv or QLinearMatMul")
    cout = w.shape[0]
    s_out = float(np.ravel(y_scale)[0])
    scale = np.asarray(layer_scales(np.atleast_1d(w_scale), float(np.ravel(x_scale)[0]), s_out, cout), np.float64)
    lo, hi = clamp_codes(0.0 if relu else (None if clip is None else clip[0]), None if clip is None else clip[1], s_out, zout)
    if relu and clip is not None:
        lo = max(lo, zout)
    bq = np.zeros(cout, np.int64) if bias is None else np.asarray(bias, np.int64)
    return LayerRecord(kind, w, bq, scale, zin, zout, lo, hi, tuple(int(v) for v in strides), pads, name, s_out, real_range(relu, clip))


def record_of_torch(kind: str, in_scale, in_zp, w_int, w_scales, w_zps, bias, out_scale, out_zp, relu=False, stride=(1, 1),
                    padding=(0, 0), unsigned=True, groups=1, dilation=(1, 1), padding_mode="zeros", name: str = "") -> LayerRecord:
    """The PyTorch importer's record for a quantized Conv2d / Linear (torch.ao, FX or PT2E): input q_scale and q_zero_point, the
    weight's int_repr (conv OIHW, linear (out, in)) with q_per_channel_scales of a symmetric qint8 weight, the float bias quantized to
    int32 at s_in s_w[c], the module's output scale and zero point; ConvReLU2d / LinearReLU clamp at the zero point; quint8 is shifted;
    padding (ph, pw) pads both sides of each axis; groups, dilation, padding_mode other than zeros and string padding are refused."""
    _symmetric(w_zps, name)
    w = np.asarray(w_int, np.int64)
    if kind == "conv":
        w = np.transpose(w, (0, 2, 3, 1))
        if groups != 1 or tuple(np.broadcast_to(dilation, 2)) != (1, 1) or padding_mode != "zeros" or isinstance(padding, str):
            raise ValueError(f"layer {name or '(unnamed)'}: groups {groups}, dilation {dilation}, padding {padding!r} ({padding_mode}): "
                             "only groups 1, dilation 1 and numeric zero padding are supported")
        ph, pw = (int(v) for v in np.broadcast_to(padding, 2))
        if min(ph, pw) < 0:
            raise ValueError(f"layer {name or '(unnamed)'}: padding {padding} is negative")
        pads = (ph, ph, pw, pw)
    elif kind == "linear":
        pads, kind = (0, 0, 0, 0), "fc"
    else:
        raise ValueError(f"layer {name or '(unnamed)'}: kind {kind} is not conv or linear")
    cout = w.shape[0]
    ws = np.broadcast_to(np.asarray(w_scales, np.float64), (cout,))
    zin = int(np.asarray(in_zp)) - (128 if unsigned else 0)
    zout = int(np.asarray(out_zp)) - (128 if unsigned else 0)
    bq = np.zeros(cout, np.int64) if bias is None else np.floor(np.asarray(bias, np.float64) / (float(in_scale) * ws) + 0.5).astype(np.int64)
    lo, hi = (zout, 127) if relu else (-128, 127)
    return LayerRecord(kind, w, bq, layer_scales(ws, float(in_scale), float(out_scale), cout), zin, zout, max(-128, lo), hi,
                       tuple(int(v) for v in np.broadcast_to(stride, 2)), pads, name, float(out_scale), real_range(relu))


def add_record_of_onnx(a_scale, a_zp, b_scale, b_zp, c_scale, c_zp, relu=False, clip=None, unsigned=False, name: str = "") -> AddRecord:
    """The ONNX importer's ADD record: QLinearAdd (com.microsoft) or the QDQ Add pattern, a following Relu or Clip as the clamp."""
    sh = 128 if unsigned else 0
    z1, z2, zo = (int(np.ravel(z)[0]) - sh for z in (a_zp, b_zp, c_zp))
    so = float(np.ravel(c_scale)[0])
    lo, hi = clamp_codes(0.0 if relu else (None if clip is None else clip[0]), None if clip is None else clip[1], so, zo)
    return AddRecord(float(np.ravel(a_scale)[0]), z1, float(np.ravel(b_scale)[0]), z2, so, zo, lo, hi, name, real_range(relu, clip))


def add_record_of_torch(a_scale, a_zp, b_scale, b_zp, out_scale, out_zp, relu=False, unsigned=True, name: str = "") -> AddRecord:
    """The PyTorch importer's ADD record: QFunctional.add / add_relu with the inputs' and the module's scale and zero point."""
    sh = 128 if unsigned else 0
    zo = int(out_zp) - sh
    return AddRecord(float(a_scale), int(a_zp) - sh, float(b_scale), int(b_zp) - sh, float(out_scale), zo, zo if relu else -128, 127, name,
                     real_range(relu))


def job_of_record(rec: LayerRecord, x) -> tuple:
    """(int8 job for RtlLayer, output shape) of a layer record on input codes x (images NHWC for conv, rows for fc); req holds each
    channel's real scale ('ratio') for the true-function gate."""
    w = np.asarray(rec.w_q, np.int64)
    cout = w.shape[0]
    mult, shift = encode_scales(rec.scale)
    if rec.kind == "conv":
        cols = [im2col(np.asarray(xi, np.float32), w.shape[1], w.shape[2], rec.stride, rec.pads,
                       pad_value=float(rec.zp_in)) for xi in x]  # every input image; rows in (image, y, x) order
        X, (oh, ow) = np.vstack([c for c, _ in cols]), cols[0][1]
        W = w.reshape(cout, -1).T  # OHWI filters: depth in (ky, kx, c) order, as im2col lays it out
        shape = (len(x), oh, ow, cout)
    elif rec.kind == "dw":  # depthwise: depth in (c, ky, kx) order, a block-diagonal weight (channel c's taps feed only output c), the layer engine's kk form
        kk = w.shape[1] * w.shape[2]
        cols = [im2col(np.asarray(xi, np.float32), w.shape[1], w.shape[2], rec.stride, rec.pads, channel_major=True, pad_value=float(rec.zp_in)) for xi in x]
        X, (oh, ow) = np.vstack([c for c, _ in cols]), cols[0][1]
        W = np.zeros((cout * kk, cout), np.int64)
        for c in range(cout):
            W[c * kk : (c + 1) * kk, c] = w[c].reshape(kk)
        shape = (len(x), oh, ow, cout)
    else:
        W = w.T
        X = np.asarray(x, np.float32).reshape(-1, W.shape[0])
        shape = (X.shape[0], cout)
    hw_bias = wrap32(np.asarray(rec.b_q, np.int64) - rec.zp_in * W.sum(axis=0))
    req = dict(mult=mult, shift=shift, zp=rec.zp_out, amin=rec.lo, amax=rec.hi, mx=0, shx=0, mout=0, shout=0, zout=0,
               ratio=[float(v) for v in rec.scale])
    job = {"terms": [(X.astype(np.float32), W.astype(np.float32))], "bias": hw_bias, "act": "linear", "shape": shape, "req": req}
    if rec.kind == "dw":
        job["kk"] = w.shape[1] * w.shape[2]
    return job, shape



def job_of_add_record(conv: LayerRecord, add: AddRecord, x, R) -> tuple:
    """(int8 residual job for RtlLayer, output shape): conv on input codes x, then add's ADD of the residual codes R (input 1 is conv's output)."""
    if conv.s_out is None:
        raise ValueError(f"layer {conv.name or '(unnamed)'}: a conv feeding an ADD needs its output scale (s_out) on the record")
    if add.z1 != conv.zp_out or not math.isclose(add.s1, conv.s_out, rel_tol=1e-9):
        raise ValueError(f"ADD layer {add.name or '(unnamed)'}: input 1 ({add.s1:.9g}, zp {add.z1}) is not layer {conv.name or '(unnamed)'}'s "
                         f"output ({conv.s_out:.9g}, zp {conv.zp_out})")
    job, shape = job_of_record(conv, x)
    (X, W), = job["terms"]
    C = W.shape[1]
    R = np.asarray(R, np.int64).reshape(X.shape[0], C)
    words = add_record_words(add)
    req = dict(job["req"], s_out=float(conv.s_out))
    acc = wrap32(imatmul(X.astype(np.int64), W.astype(np.int64)) + np.asarray(job["bias"], np.int64)[None, :])
    ra = add_lane_params(words, add.s_out, qadd_codes(requantize(acc, req), R, words))
    req.update(mx=ra["mx"], shx=ra["shx"], mout=ra["mout"], shout=ra["shout"], zout=ra["zout"])  # the lane after the ADD
    job.update(terms=[(X, W), (R.astype(np.float32), np.eye(C, dtype=np.float32))], act="relu" if tuple(add.clamp) == (0.0, None) else "linear",
               shape=(X.shape[0], C), req=req, add=words, lane=ra, clamps=(tuple(conv.clamp), tuple(add.clamp)))
    return job, shape

def load_tflite(path: str) -> dict:
    import tflite
    from tflite.ActivationFunctionType import ActivationFunctionType as AF
    from tflite.BuiltinOperator import BuiltinOperator as BO

    names = {v: k for k, v in BO.__dict__.items() if not k.startswith("_")}
    acts = {AF.NONE: "linear", AF.RELU: "relu"}
    m = tflite.Model.GetRootAsModel(open(path, "rb").read(), 0)
    g = m.Subgraphs(0)
    consts = {}
    for i in range(g.TensorsLength()):
        t = g.Tensors(i)
        buf = m.Buffers(t.Buffer()).DataAsNumpy()
        if isinstance(buf, int) or buf is None or len(buf) == 0:
            continue
        shape = tuple(t.ShapeAsNumpy()) if t.ShapeLength() else ()
        if t.Type() == 0:  # FLOAT32
            consts[i] = np.frombuffer(buf.tobytes(), dtype=np.float32).reshape(shape)
        elif t.Type() == 9:  # INT8 weights of a hybrid model, dequantized here once
            q = t.Quantization()
            scale = q.ScaleAsNumpy().astype(np.float32)
            zp = q.ZeroPointAsNumpy() if q.ZeroPointLength() else np.zeros(1)
            w = np.frombuffer(buf.tobytes(), dtype=np.int8).reshape(shape).astype(np.float32)
            ax = q.QuantizedDimension()
            bshape = [1] * len(shape)
            if scale.size > 1:
                bshape[ax] = scale.size
            consts[i] = ((w - zp.reshape(bshape).astype(np.float32)) * scale.reshape(bshape)).astype(np.float32)
        elif t.Type() == 2:  # INT32, reshape targets
            consts[i] = np.frombuffer(buf.tobytes(), dtype=np.int32).reshape(shape)
    opts = {
        "CONV_2D": tflite.Conv2DOptions,
        "DEPTHWISE_CONV_2D": tflite.DepthwiseConv2DOptions,
        "ADD": tflite.AddOptions,
        "FULLY_CONNECTED": tflite.FullyConnectedOptions,
        "AVERAGE_POOL_2D": tflite.Pool2DOptions,
    }
    ops = []
    for i in range(g.OperatorsLength()):
        op = g.Operators(i)
        c = m.OperatorCodes(op.OpcodeIndex())
        kind = names[max(c.BuiltinCode(), c.DeprecatedBuiltinCode())]
        d = {
            "kind": kind,
            "inputs": [op.Inputs(j) for j in range(op.InputsLength())],
            "outputs": [op.Outputs(j) for j in range(op.OutputsLength())],
            "act": "linear",
        }
        if kind in opts:
            o = opts[kind]()
            t = op.BuiltinOptions()
            o.Init(t.Bytes, t.Pos)
            fa = o.FusedActivationFunction()
            if fa not in acts:
                raise ValueError(f"op {i} {kind}: fused activation {fa} is not supported")
            d["act"] = acts[fa]
            if hasattr(o, "Padding"):
                d["same"] = o.Padding() == 0
                d["stride"] = (o.StrideH(), o.StrideW())
            if kind == "AVERAGE_POOL_2D":
                d["filter"] = (o.FilterHeight(), o.FilterWidth())
        ops.append(d)
    shapes = {i: tuple(g.Tensors(i).ShapeAsNumpy()) for i in range(g.TensorsLength()) if g.Tensors(i).ShapeLength()}
    return {"ops": ops, "consts": consts, "shapes": shapes, "input": g.Inputs(0), "output": g.Outputs(0)}


def load_npz_model(path: str) -> dict:
    """A small convolutional classifier saved as .npz by regression.py --action selu-model (or sienna_h5_to_npz.py from a Keras .h5), in
    load_tflite's graph form: its `layers` field names the ops in order (conv: SAME, the kernel from its weights, stride <name>_stride or 1;
    pool: 2 x 2 max, stride 2, VALID, or "pool:same" for Keras's padding='same'; fc; softmax), each conv or fc with its weights (HWIO or
    in x out), bias and activation; the selu model's input is raw 0..255 NHWC like resnet8's (the 1/255 is folded into the first weights)."""
    z = np.load(path, allow_pickle=False)
    layers = [str(x) for x in z["layers"]]
    shape = tuple(int(v) for v in z["input_shape"])
    ops, consts, shapes, t = [], {}, {0: shape}, 0  # tensor 0 is the input; each op makes tensor t + 1
    for i, spec in enumerate(layers):
        kind, _, name = spec.partition(":")
        o = {"inputs": [t], "outputs": [t + 1], "act": "linear"}
        if kind in ("conv", "fc"):
            w, b = z[name + "_w"].astype(np.float32), z[name + "_b"].astype(np.float32)
            o["act"] = str(z[name + "_act"])
            if kind == "conv":
                consts[100 + 2 * i] = w.transpose(3, 0, 1, 2).copy()  # HWIO -> TFLite's Cout x kh x kw x Cin
                st = int(z[name + "_stride"]) if name + "_stride" in z.files else 1
                o.update(kind="CONV_2D", same=True, stride=(st, st))
                shape = (1, -(-shape[1] // st), -(-shape[2] // st), w.shape[3])
            else:
                consts[100 + 2 * i] = w.T.copy()  # in x out -> TFLite's Dout x Din
                o["kind"] = "FULLY_CONNECTED"
                shape = (1, w.shape[1])
            consts[101 + 2 * i] = b
            o["inputs"] += [100 + 2 * i, 101 + 2 * i]
        elif kind == "pool":
            same = name == "same"
            o.update(kind="MAX_POOL_2D", filter=(2, 2), stride=(2, 2), same=same)
            shape = (1, -(-shape[1] // 2), -(-shape[2] // 2), shape[3]) if same else (1, shape[1] // 2, shape[2] // 2, shape[3])
        elif kind == "softmax":
            o["kind"] = "SOFTMAX"
        else:
            raise ValueError(f"{path}: layer {spec!r}")
        if kind == "fc" and len(shapes[t]) == 4:  # flatten before the first fc, as Keras's Flatten on NHWC
            flat = (1, int(np.prod(shapes[t][1:])))
            ops.append({"kind": "RESHAPE", "inputs": [t], "outputs": [t + 1], "act": "linear"})
            shapes[t + 1] = flat
            t += 1
            o["inputs"][0], o["outputs"][0] = t, t + 1
        ops.append(o)
        shapes[t + 1] = shape
        t += 1
    return {"ops": ops, "consts": consts, "shapes": shapes, "input": 0, "output": t, "meta": {k: z[k] for k in z.files if k.startswith("meta_")}}


def load_model(path: str) -> dict:
    """A model file in load_tflite's graph form: .tflite through load_tflite, .npz through load_npz_model."""
    return load_npz_model(path) if path.endswith(".npz") else load_tflite(path)


def _same_pad(n, k, s):
    out = -(-n // s)
    total = max((out - 1) * s + k - n, 0)
    return out, total // 2, total - total // 2


def im2col(x, kh, kw, stride, same, channel_major=False, pad_value=0.0):
    """x is H x W x C; rows are output pixels, depth is (ky, kx, c), or (c, ky, kx) when channel_major; same is True (TFLite SAME),
    False (no padding) or explicit pads (top, bottom, left, right), filled with pad_value."""
    H, W, C = x.shape
    sh, sw = stride
    flag = isinstance(same, (bool, np.bool_))
    if flag and same:
        oh, pt, pb = _same_pad(H, kh, sh)
        ow, pl, pr = _same_pad(W, kw, sw)
    else:
        pt, pb, pl, pr = (0, 0, 0, 0) if flag else (int(v) for v in same)
        oh, ow = (H + pt + pb - kh) // sh + 1, (W + pl + pr - kw) // sw + 1
    xp = np.pad(x, ((pt, pb), (pl, pr), (0, 0)), constant_values=pad_value)
    cols = np.empty((oh, ow, kh, kw, C), dtype=np.float32)
    for ky in range(kh):
        for kx in range(kw):
            cols[:, :, ky, kx, :] = xp[ky : ky + sh * oh : sh, kx : kx + sw * ow : sw, :]
    if channel_major:
        cols = cols.transpose(0, 1, 4, 2, 3)
    return cols.reshape(oh * ow, -1), (oh, ow)


def lower_op(op, t, consts):
    """Returns a job {terms: [(X, W)], bias, act, shape} for a compute op, given its input tensors t."""
    kind = op["kind"]
    x = t[op["inputs"][0]]
    if kind == "CONV_2D":
        w = consts[op["inputs"][1]]  # Cout x kh x kw x Cin
        b = consts[op["inputs"][2]]
        X, (oh, ow) = im2col(x[0], w.shape[1], w.shape[2], op["stride"], op["same"])
        return {"terms": [(X, w.reshape(w.shape[0], -1).T.copy())], "bias": b, "act": op["act"], "shape": (1, oh, ow, w.shape[0])}
    if kind == "DEPTHWISE_CONV_2D":
        w = consts[op["inputs"][1]]  # 1 x kh x kw x C
        b = consts[op["inputs"][2]]
        C, kk = w.shape[3], w.shape[1] * w.shape[2]
        if x.shape[3] != C:
            raise ValueError("depth multiplier other than 1 is not supported")
        X, (oh, ow) = im2col(x[0], w.shape[1], w.shape[2], op["stride"], op["same"], channel_major=True)
        Wd = np.zeros((C * kk, C), dtype=np.float32)  # block diagonal: channel c's taps feed only output c
        taps = w.reshape(kk, C)
        for c in range(C):
            Wd[c * kk : (c + 1) * kk, c] = taps[:, c]
        return {"terms": [(X, Wd)], "bias": b, "act": op["act"], "shape": (1, oh, ow, C), "kk": kk}
    if kind == "FULLY_CONNECTED":
        w = consts[op["inputs"][1]]  # Dout x Din
        b = consts[op["inputs"][2]] if len(op["inputs"]) > 2 and op["inputs"][2] >= 0 else np.zeros(w.shape[0], np.float32)
        X = x.reshape(-1, w.shape[1])
        return {"terms": [(X, w.T.copy())], "bias": b, "act": op["act"], "shape": (X.shape[0], w.shape[0])}
    if kind == "AVERAGE_POOL_2D":
        _, H, W, C = x.shape
        if op["filter"] != (H, W):
            raise ValueError("only global average pooling is supported")
        ones = np.full((1, H * W), 1.0 / (H * W), dtype=np.float32)  # the mean as a matmul: (1 x P) @ (P x C)
        return {"terms": [(ones, x[0].reshape(H * W, C))], "bias": None, "act": op["act"], "shape": (1, 1, 1, C), "pool": True}
    raise ValueError(kind)


def fuse_add(add_op, producers, t, consts, consumers):
    """An ADD of conv outputs and tensors becomes one accumulate group: conv terms, identity terms for plain tensors, one activation."""
    terms, bias, shape = [], None, None
    for ti in add_op["inputs"]:
        p = producers.get(ti)
        if p is not None and p["kind"] in ("CONV_2D", "DEPTHWISE_CONV_2D") and p["act"] == "linear" and consumers[ti] == 1:
            job = lower_op(p, t, consts)
            terms += job["terms"]
            bias = job["bias"] if bias is None else bias + job["bias"]
            shape = job["shape"]
        else:
            v = t[ti]
            C = v.shape[-1]
            terms.append((v.reshape(-1, C), np.eye(C, dtype=np.float32)))
            shape = v.shape
    return {"terms": terms, "bias": bias, "act": add_op["act"], "shape": shape}


def job_reference(job):
    """Float64 value of a job before its activation is applied, and after."""
    y = sum(X.astype(np.float64) @ W.astype(np.float64) for X, W in job["terms"])
    if job["bias"] is not None:
        y = y + job["bias"].astype(np.float64)
    return y, (np.maximum(y, 0) if job["act"] == "relu" else y)


def check_int8_add(op: dict, where: str) -> None:
    """Refuses an ADD the residual path cannot run: not int8, broadcast, a constant input, or per-axis scales or zero points."""
    a, b, out = op["a"], op["b"], op["output"]
    if any(v["type"] != 9 for v in (a, b, out)):  # 9 is INT8
        raise ValueError(f"{where}: inputs and output must be int8")
    if tuple(a["shape"]) != tuple(out["shape"]) or tuple(b["shape"]) != tuple(out["shape"]):
        raise ValueError(f"{where}: input shapes {tuple(a['shape'])} and {tuple(b['shape'])} differ from the output's {tuple(out['shape'])}; "
                         "a broadcast ADD is not supported")
    if a["data"] is not None or b["data"] is not None:
        raise ValueError(f"{where}: a constant input is not supported; both inputs must be activations")
    if any(np.size(v["scale"]) != 1 or np.size(v["zp"]) != 1 for v in (a, b, out)):
        raise ValueError(f"{where}: per-axis scales or zero points are not supported; the ADD takes one per tensor")


def load_int8_graph(path: str, whole: bool = False) -> dict:
    """An int8 .tflite's CONV_2D, FULLY_CONNECTED and ADD ops in order with their tensors (and indices), fused kinds and clamps. With whole, the
    other ops of a whole classifier too (DEPTHWISE_CONV_2D, AVERAGE_POOL_2D, RESHAPE, SOFTMAX, each with its tensors) and the graph's input and
    output tensors, for execute_int8."""
    import tflite
    from tflite.ActivationFunctionType import ActivationFunctionType as AF
    from tflite.BuiltinOperator import BuiltinOperator as BO

    names = {v: k for k, v in BO.__dict__.items() if not k.startswith("_")}
    acts = {AF.NONE: "none", AF.RELU: "relu", AF.RELU6: "relu6", AF.RELU_N1_TO_1: "relu_n1_to_1"}  # ipu.activation_clamp's kinds
    opts = {"CONV_2D": tflite.Conv2DOptions, "FULLY_CONNECTED": tflite.FullyConnectedOptions, "ADD": tflite.AddOptions}
    if whole:
        opts.update({"DEPTHWISE_CONV_2D": tflite.DepthwiseConv2DOptions, "AVERAGE_POOL_2D": tflite.Pool2DOptions, "RESHAPE": None, "SOFTMAX": None})
    m = tflite.Model.GetRootAsModel(open(path, "rb").read(), 0)
    g = m.Subgraphs(0)

    def tensor(i):
        if i < 0:
            return None
        t = g.Tensors(i)
        q = t.Quantization()
        buf = m.Buffers(t.Buffer()).DataAsNumpy()
        data = None
        if not isinstance(buf, int) and buf is not None and len(buf):
            data = np.frombuffer(buf.tobytes(), dtype={9: np.int8, 2: np.int32}[t.Type()]).reshape(tuple(t.ShapeAsNumpy()))
        return dict(index=i, type=t.Type(), shape=tuple(t.ShapeAsNumpy()), data=data,
                    scale=np.atleast_1d(q.ScaleAsNumpy()).astype(np.float32),
                    zp=np.atleast_1d(q.ZeroPointAsNumpy()).astype(np.int64))

    ops = []
    for k in range(g.OperatorsLength()):
        op = g.Operators(k)
        c = m.OperatorCodes(op.OpcodeIndex())
        kind = names[max(c.BuiltinCode(), c.DeprecatedBuiltinCode())]
        if kind not in opts:
            raise ValueError(f"{path}: operator {k} is {kind}; the int8 importer takes CONV_2D, FULLY_CONNECTED and ADD" + (", DEPTHWISE_CONV_2D, AVERAGE_POOL_2D, RESHAPE and SOFTMAX" if whole else ""))
        ins = [op.Inputs(j) for j in range(op.InputsLength())]
        out = tensor(op.Outputs(0))
        if kind in ("RESHAPE", "SOFTMAX"):
            ops.append(dict(kind=kind, inputs=ins[:1], input=tensor(ins[0]), output=out, fused="none"))
            continue
        if kind == "AVERAGE_POOL_2D":
            opt = opts[kind]()
            t = op.BuiltinOptions()
            opt.Init(t.Bytes, t.Pos)
            fa = opt.FusedActivationFunction()
            d = dict(kind=kind, inputs=ins[:1], input=tensor(ins[0]), output=out, filter=(opt.FilterHeight(), opt.FilterWidth()), stride=(opt.StrideH(), opt.StrideW()),
                     same=opt.Padding() == 0, fused=acts[fa], act_range=ipu.activation_clamp(acts[fa], float(out["scale"][0]), int(out["zp"][0])))
            ops.append(d)
            continue
        if kind == "ADD":
            d = dict(kind=kind, inputs=ins[:2], a=tensor(ins[0]), b=tensor(ins[1]), output=out)
            check_int8_add(d, f"{path}: operator {k} ADD")
        else:
            inp, flt = tensor(ins[0]), tensor(ins[1])
            bias = tensor(ins[2]) if len(ins) > 2 else None
            if inp["type"] != 9 or flt["type"] != 9 or out["type"] != 9:
                raise ValueError(f"{path}: input, filter and output must be int8")
            if np.any(flt["zp"] != 0):
                raise ValueError(f"{path}: TFLite's int8 filters are symmetric; a non-zero filter zero point is not supported")
            d = dict(kind=kind, input=inp, filter=flt, bias=bias, output=out)
        opt = opts[kind]()
        t = op.BuiltinOptions()
        opt.Init(t.Bytes, t.Pos)
        if kind in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            if opt.DilationHFactor() != 1 or opt.DilationWFactor() != 1:
                raise ValueError(f"{path}: dilation is not supported")
            d.update(same=opt.Padding() == 0, stride=(opt.StrideH(), opt.StrideW()))
            if kind == "DEPTHWISE_CONV_2D" and opt.DepthMultiplier() != 1:
                raise ValueError(f"{path}: depth multiplier {opt.DepthMultiplier()} is not supported")
        if kind != "ADD":
            d["inputs"] = ins
        fa = opt.FusedActivationFunction()
        if fa not in acts:
            raise ValueError(f"{path}: fused activation {fa} is not supported")
        d["fused"] = acts[fa]
        d["act_range"] = ipu.activation_clamp(acts[fa], float(out["scale"][0]), int(out["zp"][0]))
        ops.append(d)
    return {"ops": ops, "input": g.Inputs(0), "output": g.Outputs(0), "in_tensor": tensor(g.Inputs(0)), "out_tensor": tensor(g.Outputs(0))}


def load_layer(path: str) -> dict:
    """The one CONV_2D or FULLY_CONNECTED operator of an int8 .tflite, with its tensors' codes and quantization."""
    ops = load_int8_graph(path)["ops"]  # refuses any other operator
    kinds = [o["kind"] for o in ops]
    if kinds not in (["CONV_2D"], ["FULLY_CONNECTED"]):
        raise ValueError(f"{path}: operators {kinds}; expected one CONV_2D or FULLY_CONNECTED with int8 input and output")
    return ops[0]


def add_record_of_tflite(op: dict, first: int = None, name: str = "") -> AddRecord:
    """The TFLite importer's ADD record from load_int8_graph's op, tensor first (default its first input) as input 1."""
    first = op["inputs"][0] if first is None else first
    if first not in op["inputs"]:
        raise ValueError(f"ADD layer {name or '(unnamed)'}: tensor {first} is not one of its inputs {op['inputs']}")
    one, two = (op["a"], op["b"]) if first == op["inputs"][0] else (op["b"], op["a"])
    out = op["output"]
    lo, hi = op["act_range"]
    return AddRecord(float(one["scale"][0]), int(one["zp"][0]), float(two["scale"][0]), int(two["zp"][0]), float(out["scale"][0]),
                     int(out["zp"][0]), int(lo), int(hi), name, FUSED_RANGE[op["fused"]])


def job_of(layer: dict, x: np.ndarray, saved, name: str = "") -> tuple:
    """(int8 job for RtlLayer, output shape) of one TFLite layer on the saved input codes x, through its neutral record named name."""
    rec = record_of_tflite(layer, name)
    if max(abs(a - int(saved[k])) for a, k in zip((rec.lo, rec.hi), ("act_min", "act_max"))) > 1:  # rounding may move a bound one code
        raise ValueError(f"clamp ({rec.lo}, {rec.hi}) is not the npz's ({int(saved['act_min'])}, {int(saved['act_max'])}): the model and the npz do not belong together")
    return job_of_record(rec, x)


# ── BERT (encoder-only Transformer): weights, tokens, and the encoder as GEMM jobs ─

def load_safetensors(path: str) -> dict:
    """Every F32 tensor of a .safetensors file by name (8-byte little-endian header length, JSON header, raw little-endian data)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for name, t in header.items():
        if name == "__metadata__":
            continue
        if t["dtype"] != "F32":
            raise ValueError(f"{path}: {name} is {t['dtype']}; only F32 tensors are read")
        a, b = t["data_offsets"]
        out[name] = np.frombuffer(data[a:b], dtype="<f4").reshape(t["shape"]).astype(np.float32)
    return out


def _basic(w: str, words: list) -> None:
    """BERT's basic tokenizer on one whitespace-delimited word: lower case, accents stripped, each punctuation character its own word."""
    w = "".join(c for c in unicodedata.normalize("NFD", w.lower()) if unicodedata.category(c) != "Mn")
    cur = ""
    for c in w:
        if unicodedata.category(c).startswith("P") or (33 <= ord(c) <= 47) or (58 <= ord(c) <= 64) or (91 <= ord(c) <= 96) or (123 <= ord(c) <= 126):
            words += [cur] if cur else []
            words.append(c)
            cur = ""
        else:
            cur += c
    words += [cur] if cur else []


def wordpiece(text: str, vocab: dict, unk: str = "[UNK]", max_chars: int = 100) -> list:
    """BERT's uncased basic tokenizer (lower case, accents stripped, punctuation split off, [MASK]-like special tokens whole wherever they stand)
    then greedy longest-match WordPiece ('##' continuations; a word with no piece is unk)."""
    specials = sorted((t for t in vocab if re.fullmatch(r"\[[A-Z]+\]", t)), key=len, reverse=True)
    words = []
    for seg in re.split("(" + "|".join(map(re.escape, specials)) + ")", text) if specials else [text]:
        if seg in vocab:
            words.append(seg)
            continue
        for w in seg.split():
            _basic(w, words)
    toks = []
    for w in words:
        if w in vocab:
            toks.append(w)
            continue
        if len(w) > max_chars:
            toks.append(unk)
            continue
        i, pieces = 0, []
        while i < len(w):
            j = len(w)
            while j > i and ("##" if i else "") + w[i:j] not in vocab:
                j -= 1
            if j == i:
                pieces = [unk]
                break
            pieces.append(("##" if i else "") + w[i:j])
            i = j
        toks += pieces
    return toks


def bert_tokens(text: str, vocab: dict, seq: int) -> tuple:
    """(ids, mask) of one sentence as BERT takes it: [CLS] pieces [SEP], zero-padded to seq; refuses a sentence longer than seq."""
    toks = ["[CLS]"] + wordpiece(text, vocab) + ["[SEP]"]
    if len(toks) > seq:
        raise ValueError(f"{len(toks)} tokens; --seq {seq} holds fewer")
    ids = np.zeros(seq, np.int64)
    ids[: len(toks)] = [vocab[t] for t in toks]
    mask = np.zeros(seq, np.int64)
    mask[: len(toks)] = 1
    return ids, mask


def layernorm(x, g, b, eps=1e-12):
    """BERT's LayerNorm over the last axis, in float64."""
    x = np.asarray(x, np.float64)
    m = x.mean(axis=-1, keepdims=True)
    v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * g.astype(np.float64) + b.astype(np.float64)


def gelu(x):
    """BERT's exact GELU, x Phi(x), in float64 (no erf in numpy: Abramowitz-Stegun 7.1.26 is 1.5e-7 off; math.erf is exact, applied elementwise)."""
    x = np.asarray(x, np.float64)
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def bert_forward(w: dict, ids, mask, run, heads: int, mask_id: int = None, tier: int = 0, seq_prefix: str = "") -> dict:
    """BERT's encoder (Google's bert_uncased checkpoints) on token ids: every matrix product through run(job, tag) -> float32 outputs, the host does
    the embedding lookup, softmax, LayerNorm, GELU and the residual adds in float64. Returns the hidden states, the pooler's tanh output (a GPNAE
    tanh job at tier) and the masked-language-model logits of the [MASK] positions (the vocabulary projection on those rows only)."""
    E = w["bert.embeddings.word_embeddings.weight"]
    d = E.shape[1]
    L = len(ids)
    hd = d // heads

    def lin(X, name, act="linear", tag="", t=0):  # torch Linear y = x W^T + b as a job with W^T, the lane at tier t
        W = w[name + ".weight"].T.copy()
        return run({"terms": [(np.asarray(X, np.float32), W)], "bias": w[name + ".bias"], "act": act, "shape": (X.shape[0], W.shape[1]), "tier": t}, tag)

    H = E[ids] + w["bert.embeddings.position_embeddings.weight"][:L] + w["bert.embeddings.token_type_embeddings.weight"][0]
    H = layernorm(H, w["bert.embeddings.LayerNorm.weight"], w["bert.embeddings.LayerNorm.bias"]).astype(np.float32)
    neg = np.where(mask > 0, 0.0, -1e4)[None, :]  # padding never attended to
    n = 0
    while f"bert.encoder.layer.{n}.attention.self.query.weight" in w:
        n += 1
    for l in range(n):
        p = f"bert.encoder.layer.{l}."
        Wqkv = np.hstack([w[p + f"attention.self.{x}.weight"].T for x in ("query", "key", "value")]).copy()  # one 3d-wide product
        bqkv = np.concatenate([w[p + f"attention.self.{x}.bias"] for x in ("query", "key", "value")])
        QKV = run({"terms": [(H, Wqkv)], "bias": bqkv, "act": "linear", "shape": (L, 3 * d), "tier": 0}, f"{seq_prefix}L{l}.qkv")
        ctx = []
        for h in range(heads):
            Q, K, V = (QKV[:, i * d + h * hd : i * d + (h + 1) * hd] for i in range(3))
            S = run({"terms": [(Q, (K.T / math.sqrt(hd)).astype(np.float32))], "bias": None, "act": "linear", "shape": (L, L), "tier": 0}, f"{seq_prefix}L{l}.h{h}.qk")
            S = S.astype(np.float64) + neg
            P = np.exp(S - S.max(axis=-1, keepdims=True))
            P = (P / P.sum(axis=-1, keepdims=True)).astype(np.float32)
            ctx.append(run({"terms": [(P, V.copy())], "bias": None, "act": "linear", "shape": (L, hd), "tier": 0}, f"{seq_prefix}L{l}.h{h}.pv"))
        A = lin(np.hstack(ctx), p + "attention.output.dense", tag=f"{seq_prefix}L{l}.out")
        H = layernorm(A.astype(np.float64) + H, w[p + "attention.output.LayerNorm.weight"], w[p + "attention.output.LayerNorm.bias"]).astype(np.float32)
        F = gelu(lin(H, p + "intermediate.dense", tag=f"{seq_prefix}L{l}.ffn1")).astype(np.float32)
        O = lin(F, p + "output.dense", tag=f"{seq_prefix}L{l}.ffn2")
        H = layernorm(O.astype(np.float64) + H, w[p + "output.LayerNorm.weight"], w[p + "output.LayerNorm.bias"]).astype(np.float32)
    out = {"hidden": H, "layers": n, "heads": heads}
    if "bert.pooler.dense.weight" in w:
        out["pooled"] = lin(H[:1], "bert.pooler.dense", act="tanh", tag=f"{seq_prefix}pool", t=tier)
    rows = np.flatnonzero(ids == mask_id) if mask_id is not None else np.zeros(0, np.int64)
    if rows.size and "cls.predictions.transform.dense.weight" in w:
        T = gelu(lin(H[rows], "cls.predictions.transform.dense", tag=f"{seq_prefix}mlm.xf"))
        T = layernorm(T, w["cls.predictions.transform.LayerNorm.weight"], w["cls.predictions.transform.LayerNorm.bias"]).astype(np.float32)
        out["logits"] = run({"terms": [(T, E.T.copy())], "bias": w["cls.predictions.bias"], "act": "linear", "shape": (rows.size, E.shape[0]), "tier": 0},
                            f"{seq_prefix}mlm.dec")
        out["mask_rows"] = rows
    return out


# ── LSTM (recurrent): weights, and the cell as GEMM jobs per time step ─────────

LSTM_GATES = ("i", "f", "c", "o")  # Keras's column order in the kernel, recurrent kernel and bias: input, forget, candidate, output, units wide each


def load_lstm_npz(path: str) -> dict:
    """The arrays regression.py --action lstm-model saves: lstm_W (features x 4u), lstm_U (u x 4u), lstm_b (4u), fc_w (u x classes), fc_b, meta_*."""
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def lstm_forward(w: dict, X, run, tier: int = 0, hidden=None) -> dict:
    """A Keras LSTM layer (tanh candidate and output, sigmoid gates) then a dense classifier on a batch X (B x T x F), every matrix product through
    run(job, tag) -> float32: per step one sigmoid job for the i, f, o gates and one tanh job for the candidate, both on [x_t, h_{t-1}] against the
    stacked kernel and recurrent kernel, then the cell state's tanh as a product with a scaled identity (c / 2 times 2 I, exact in float) through a tanh
    job, since the lanes sit behind the mesh; the Hadamard products and the cell update run on the host in float64. hidden, a list, collects h_t."""
    W, U, b = w["lstm_W"].astype(np.float32), w["lstm_U"].astype(np.float32), w["lstm_b"].astype(np.float32)
    u = U.shape[0]
    B, T, F = X.shape
    col = {g: slice(k * u, (k + 1) * u) for k, g in enumerate(LSTM_GATES)}
    ifo = np.concatenate([np.arange(u) + col[g].start for g in ("i", "f", "o")])
    WU = np.vstack([W, U])  # [x_t, h_{t-1}] against [W; U]
    W_ifo, b_ifo, W_c, b_c = WU[:, ifo].copy(), b[ifo].copy(), WU[:, col["c"]].copy(), b[col["c"]].copy()
    eye2 = (2.0 * np.eye(u, dtype=np.float32))
    h = np.zeros((B, u), np.float64)
    c = np.zeros((B, u), np.float64)
    for t in range(T):
        inp = np.hstack([X[:, t, :], h]).astype(np.float32)
        g = run({"terms": [(inp, W_ifo)], "bias": b_ifo, "act": "sigmoid", "shape": (B, 3 * u), "tier": tier}, f"t{t:03d}.gates").astype(np.float64)
        cand = run({"terms": [(inp, W_c)], "bias": b_c, "act": "tanh", "shape": (B, u), "tier": tier}, f"t{t:03d}.cand").astype(np.float64)
        i, f, o = g[:, :u], g[:, u : 2 * u], g[:, 2 * u :]
        c = f * c + i * cand
        tc = run({"terms": [((c / 2.0).astype(np.float32), eye2)], "bias": None, "act": "tanh", "shape": (B, u), "tier": tier}, f"t{t:03d}.cell").astype(np.float64)
        h = o * tc
        if hidden is not None:
            hidden.append(h.copy())
    logits = run({"terms": [(h.astype(np.float32), w["fc_w"].astype(np.float32))], "bias": w["fc_b"].astype(np.float32), "act": "linear",
                  "shape": (B, w["fc_w"].shape[1]), "tier": 0}, "fc")
    return {"logits": logits, "h": h, "c": c}


def ecg5000(path: str) -> tuple:
    """(X as B x 140 x 1 float32, labels 0..4) of a UCR ECG5000 text file (label then 140 samples per line)."""
    d = np.loadtxt(path)
    return d[:, 1:, None].astype(np.float32), d[:, 0].astype(np.int64) - 1


# ── 3. Middle end: jobs become N x N sets or a layer's streams; packing ───────

HW_BIAS = True  # the mesh adds the bias; False lowers it as a ones column and an extra depth row


def tile_job(job, N):
    """Accumulate groups, one per N x N output tile, in order: (tile, passes, bias); all-zero weight tiles are skipped."""
    terms = [(X.astype(np.float32), W.astype(np.float32)) for X, W in job["terms"]]
    has_bias = job["bias"] is not None and np.any(job["bias"])
    if has_bias and not HW_BIAS:
        X0, W0 = terms[0]
        terms[0] = (np.hstack([X0, np.ones((X0.shape[0], 1), np.float32)]), np.vstack([W0, job["bias"][None, :]]))
    P, C = terms[0][0].shape[0], terms[0][1].shape[1]
    rt, ct = -(-P // N), -(-C // N)
    padded = []
    for X, W in terms:
        D = X.shape[1]
        dt = -(-D // N)
        Xp = np.zeros((rt * N, dt * N), np.float32)
        Xp[:P, :D] = X
        Wp = np.zeros((dt * N, ct * N), np.float32)
        Wp[:D, :C] = W
        padded.append((Xp, Wp, dt))
    groups = []
    for r in range(rt):
        for c in range(ct):
            passes = []
            for Xp, Wp, dt in padded:
                for d in range(dt):
                    B = Wp[d * N : (d + 1) * N, c * N : (c + 1) * N]
                    if not B.any():
                        continue
                    passes.append((Xp[r * N : (r + 1) * N, d * N : (d + 1) * N], B))
            if not passes:
                passes.append((np.zeros((N, N), np.float32), np.zeros((N, N), np.float32)))
            bias = None
            if has_bias and HW_BIAS:
                bias = np.zeros(N, np.float32)
                cols = job["bias"][c * N : (c + 1) * N]
                bias[: cols.size] = cols
            groups.append(((r, c), passes, bias))
    return groups, (P, C, rt, ct)


WC_TILES = 128  # the weight cache (sienna_top's WC_TILES); a column block with more than half of it is streamed with its sets


def format_layer(job, N):
    """The configuration and the two input streams sienna_top's layer contract (sienna_sched) expects for a job, in its fixed order.

    Terms whose weight is an identity become the residual input; the rest are one product with their depths side by side.
    A depthwise layer gives each column block only its own channels' depth.
    A job with "req" is int8: every column block gets its bias beat, whose side words layer_epilogue gives; the beat's weight row is zeros."""
    res = [X for X, W in job["terms"] if W.shape[0] == W.shape[1] and np.array_equal(W, np.eye(W.shape[0], dtype=W.dtype))]
    dense = [(X, W) for X, W in job["terms"] if not any(X is r for r in res)]
    if len(res) > 1 or not dense:
        raise ValueError("a layer takes one product and at most one residual input")
    X = np.hstack([x for x, _ in dense]).astype(np.float32)
    W = np.vstack([w for _, w in dense]).astype(np.float32)
    M, C = X.shape[0], W.shape[1]
    kk = job.get("kk")
    kb = kk * min(N, C) if kk else X.shape[1]  # depthwise: the taps of one block's channels, fewer when C < N
    rt, ct, dt = -(-M // N), -(-C // N), -(-kb // N)
    int8 = job.get("req") is not None  # int8: every block has its bias beat, and the int32 bias rides beside it
    bias = job["bias"] if job["bias"] is not None and (int8 or np.any(job["bias"])) else None
    cached = rt > 1 and dt <= WC_TILES // 2

    def pad(a, rows, cols):
        out = np.zeros((rows, cols), np.float32)
        out[: a.shape[0], : a.shape[1]] = a
        return out

    Xp = pad(X, rt * N, max(X.shape[1], ct * N * (kk or 0)) if kk else dt * N)
    Wp = pad(W, max(W.shape[0], ct * N * (kk or 0)) if kk else dt * N, ct * N)
    Rp = pad(res[0], rt * N, ct * N) if res else None
    bp = np.zeros(ct * N, np.float32)
    if bias is not None and not int8:
        bp[: bias.size] = bias
    a_rows, w_rows = [], []
    for c in range(ct):
        k0 = c * N * kk if kk else 0  # depthwise: this block's channels only
        A_c = pad(Xp[:, k0 : k0 + kb], rt * N, dt * N)
        W_c = pad(Wp[k0 : k0 + kb, c * N : (c + 1) * N], dt * N, N)
        if bias is not None:
            w_rows.append(np.zeros((1, N), np.float32) if int8 else bp[c * N : (c + 1) * N][None, :])
        w_rows += [W_c] * (1 if cached else rt)
        for r in range(rt):
            for t in range(dt):  # the depth tiles of this row tile, N rows of N words each
                a_rows.append(A_c[r * N : (r + 1) * N, t * N : (t + 1) * N])
            if Rp is not None:
                a_rows.append(Rp[r * N : (r + 1) * N, c * N : (c + 1) * N])
    cfg = dict(m=M, kb=kb, n=C, residual=int(Rp is not None), bias=int(bias is not None), act=ACT_CODES[job["act"]])
    return cfg, np.vstack(a_rows), np.vstack(w_rows), (M, C, rt, ct)


def layer_epilogue(job, N):
    """int8: the words beside each column block's bias beat (N biases, N multipliers, N shifts, zero-padded), shape (blocks, 3, N)."""
    q, b = job["req"], np.asarray(job["bias"], np.int64)
    C = b.size
    ct = -(-C // N)
    pad = lambda v: np.concatenate([np.asarray(v, np.int64), np.zeros(ct * N - C, np.int64)])
    bb, mm, ss = pad(b), pad(q["mult"]), pad(q["shift"])
    return np.stack([np.stack([v[c * N:(c + 1) * N] for v in (bb, mm, ss)]) for c in range(ct)])


PACK_ENTRIES = 8  # sienna_top's parameter table


def pack_jobs(models: list, N: int, int8: bool) -> tuple:
    """Packs models into one layer (block c per model, an entry per distinct act / int8 output) -> (job, recipe); a set runs at its slowest act."""
    if not models:
        raise ValueError("nothing to pack")
    K = max(m["W"].shape[0] for m in models)
    C = max(m["W"].shape[1] for m in models)
    b = 2
    while b < max(K, C):
        b *= 2
    if b > N // 2:
        raise ValueError(f"a job of depth {K} and width {C} needs blocks of {b}; packing needs at most N/2 = {N // 2}")
    if len(models) > N // b:
        raise ValueError(f"{len(models)} models need {len(models)} blocks of {b}; N = {N} holds {N // b}")
    sh = (N // b).bit_length() - 1
    rows = max(sum(x.shape[0] for x in m["inputs"]) for m in models)
    M = -(-rows // N) * N
    A, B = np.zeros((M, N), np.float32), np.zeros((N, N), np.float32)
    bias = np.zeros(N, np.int64 if int8 else np.float32)
    mult, shift = np.zeros(N, np.int64), np.zeros(N, np.int64)
    keys, ents, mp, recipe = [], [], [0] * (N // 2), []
    for c, m in enumerate(models):
        k, cc = m["W"].shape
        X = np.vstack(m["inputs"]).astype(np.float32)
        A[:X.shape[0], c * b:c * b + k] = X
        B[c * b:c * b + k, c * b:c * b + cc] = m["W"]
        if m["bias"] is not None:
            bias[c * b:c * b + cc] = m["bias"]
        q = m.get("req")
        if int8:
            mult[c * b:c * b + cc], shift[c * b:c * b + cc] = q["mult"], q["shift"]
        key = (m["act"],) + (tuple(int(q[x]) for x in ("zp", "amin", "amax", "mx", "shx", "mout", "shout", "zout")) if int8 else ())
        if key not in keys:
            keys.append(key)
            ents.append((m["act"], {x: v for x, v in q.items() if x not in ("mult", "shift")} if int8 else None))
        mp[c] = keys.index(key)
        r0, spans = 0, []
        for x in m["inputs"]:
            spans.append((r0, x.shape[0]))
            r0 += x.shape[0]
        recipe.append((c * b, cc, spans))
    if len(ents) > PACK_ENTRIES:
        raise ValueError(f"{len(ents)} distinct activation / output settings; a packed set holds {PACK_ENTRIES}")
    ents += [("linear", None)] * (PACK_ENTRIES - len(ents))
    job = {"terms": [(A, B)], "bias": bias, "act": ents[0][0], "shape": (M, N), "pack": {"shift": sh, "map": mp, "ents": ents}}
    if int8:
        job["req"] = dict(ents[0][1], mult=mult, shift=shift)
    return job, recipe


def unpack(Y: np.ndarray, recipe: list) -> list:
    """Each model's outputs, one array per input, from a packed layer's result."""
    return [[Y[r0:r0 + m, c0:c0 + cc] for r0, m in spans] for c0, cc, spans in recipe]


def packable(job, N) -> int:
    """The block width a job needs in a packed set (the smallest power of two >= max(K, C, 2)), or 0 when it cannot pack: more than one product term,
    a residual or pooling job, or deeper or wider than N / 2 (a packed job is one block of one pass: sienna-packing, decision 4)."""
    if len(job["terms"]) != 1 or job.get("pool") or job["act"] not in ACT_CODES:
        return 0
    K, C = job["terms"][0][1].shape
    b = 2
    while b < max(K, C):
        b *= 2
    return b if b <= N // 2 else 0


def pack_precheck(pk, cfg, shape, N, lanes, tag="layer"):
    """Refuses a packed layer the layer contract cannot run: in silicon (no assertions) it would compute it silently wrong."""
    M, C, rt = shape
    if C != N or cfg["kb"] != N or rt * N != M:
        raise ValueError(f"{tag}: a packed layer is a whole number of row tiles, N columns and N deep")
    if cfg["residual"]:
        raise ValueError(f"{tag}: a packed layer takes no residual input")
    if lanes % N:
        raise ValueError(f"{tag}: packing needs NUM_LANES ({lanes}) to be N ({N}) or a multiple of it")
    if COLLAPSE_K == 0:
        raise ValueError(f"{tag}: the collapse-k 0 mesh refuses packed sets")
    if not 1 <= pk["shift"] < N.bit_length() - 1:
        raise ValueError(f"{tag}: pack shift {pk['shift']} is outside 1 .. log2(N) - 1 = {N.bit_length() - 2}")
    if len(pk["map"]) != N // 2 or not all(0 <= int(e) < PACK_ENTRIES for e in pk["map"]):
        raise ValueError(f"{tag}: the block map needs N/2 = {N // 2} entries in 0 .. {PACK_ENTRIES - 1}")
    if len(pk["ents"]) != PACK_ENTRIES:
        raise ValueError(f"{tag}: a packed layer needs all {PACK_ENTRIES} table entries, not {len(pk['ents'])}")


# ── 4. Device protocol: host to hardware; a silicon driver replaces 5-6 ──────

ACT_CODE = {"relu": 4, "linear": 5}  # the bypass modes of gpnae
ACT_CODES = {"linear": 5, "relu": 4, "selu": 1, "sigmoid": 2, "tanh": 3}


def bias_word_index(cfg, a, w) -> list:
    """TEST ONLY: the layer file word of each bias column; format_layer starts every column block's W rows with its bias row."""
    N = w.shape[1]
    ct = -(-cfg["n"] // N)
    if not cfg["bias"] or w.shape[0] % ct:
        raise ValueError(f"bias words: the layer has no bias row per column block ({w.shape[0]} W rows, {ct} blocks)")
    per = w.shape[0] // ct
    return [a.size + (c // N) * per * N + c % N for c in range(cfg["n"])]


def write_layer(path, cfg, a, w, fmt, req=None, pack=None, epilogue=None, bias_words=None, add=None):
    """TB_sienna (layer)'s layer file: L (configuration), int8's Q (requantize), an int8 residual layer's A (the ADD's words but zp1), a packed
    layer's P (shift, block map) and E (entries 1-7), rows of N words, int8's epilogue words."""
    if fmt == "int8" and cfg["residual"] and (add is None or int(add["zp1"]) != int(req["zp"])):  # zp1 is Q's zp, the conv output's
        raise ValueError("an int8 residual layer needs its ADD words (job['add']) with zp1 equal to the requantize zp")
    words = op_hex(np.concatenate([a.ravel(), w.ravel()]), fmt)
    if bias_words is not None:  # TEST ONLY: raw bias words, such as bf16 subnormals, which op_hex flushes to a signed zero
        for i, b in zip(bias_word_index(cfg, a, w), bias_words):
            if words[i] != op_hex(bits_float([b], fmt), fmt)[0]:  # the job's bias values must already be at these words
                raise ValueError(f"bias words: layer word {i} is {words[i]}, not the bias column's {int(b):x} flushed")
            words[i] = f"{int(b):0{len(words[i])}x}"
    with open(path, "w") as f:
        f.write(f"L {cfg['m']} {cfg['kb']} {cfg['n']} {cfg['residual']} {cfg['bias']} {cfg['act']} 0 0 {len(a)} {len(w)} {int(bool(pack))}\n")
        if fmt == "int8":
            f.write(f"Q {req['zp']} {req['amin']} {req['amax']} {req['mx']} {req['shx']} {req['mout']} {req['shout']} {req['zout']}\n")
            if cfg["residual"]:
                f.write("A " + " ".join(str(int(add[k])) for k in ADD_FIELDS[1:]) + "\n")
        if pack:
            f.write("P " + " ".join(str(int(v)) for v in [pack["shift"]] + list(pack["map"])) + "\n")
            for act, rq_e in pack["ents"][1:]:
                q = rq_e or {}
                f.write(f"E {ACT_CODES[act]} " + " ".join(str(int(q.get(x, 0))) for x in
                                                        ("zp", "amin", "amax", "mx", "shx", "mout", "shout", "zout")) + "\n")
        f.write("\n".join(words))
        f.write("\n")
        if fmt == "int8":
            f.write("".join(f"{int(v) & 0xFFFFFFFF:08x}\n" for v in epilogue.ravel()))


def read_outputs(path, fmt="fp32", test=None):
    """The result file (an "S" line per output set, then its words) as float32 sets; words are in the build's format, a narrow one widened exactly; int8 as signed integer codes.
    An x or z word raises fourstate.Unknown (a ValueError) naming the word and test."""
    test, k = test or os.path.basename(path), 0
    word = lambda line: fourstate.word(line, test, k)
    if fmt == "int8":  # two's-complement codes
        sets, cur = [], None
        for line in open(path):
            if line.startswith("S "):
                cur = []
                sets.append(cur)
            else:
                cur.append(word(line))
                k += 1
        return [((np.array(s, np.int64) + 128) % 256) - 128 for s in sets]
    sh = 23 - FORMATS[fmt][1]
    sets = []
    cur = None
    for line in open(path):
        if line.startswith("S "):
            cur = []
            sets.append(cur)
        else:
            cur.append(word(line) << sh)
            k += 1
    return [np.array(s, dtype=np.uint32).view(np.float32) for s in sets]


def write_sets(path, groups, act):
    """TB_sienna (sets)'s set file: the set count, then per set "partial code bias" and its A, B (and bias) words as fp32 hex; returns the count."""
    code = ACT_CODES[act]  # every activation: the set engine runs the lanes too
    lines = []
    n = 0
    for _, passes, bias in groups:
        for k, (A, B) in enumerate(passes):
            partial = int(k < len(passes) - 1)
            with_bias = int(bias is not None and k == 0)  # the first pass carries the group's bias
            lines.append(f"{partial} {code} {with_bias}")
            parts = [A.ravel(), B.ravel()] + ([bias] if with_bias else [])
            words = np.concatenate(parts).astype(np.float32).view(np.uint32)
            lines.append("\n".join(f"{v:08x}" for v in words.tolist()))
            n += 1
    with open(path, "w") as f:
        f.write(f"{n}\n" + "\n".join(lines) + "\n")
    return n


# ── 5. Device build: the package the simulators compile against ──────────────

ACC_BANKS = RESULT_BANKS = 4  # sienna_top's defaults


def lane_lat(f: str) -> dict:
    """The gpnae lane's latencies in a format, from the package: the Horner step (LOOP), the input stage (ACT_IN), the post multiply and add."""
    return {"LOOP": fmt_pkg.get(f, "HORNER_STEP_LATENCY"), "ACT_IN": fmt_pkg.get(f, "ACT_IN_LATENCY"), "ML": fmt_pkg.get(f, "LANE_MUL_LATENCY"),
            "AL": fmt_pkg.get(f, "LANE_ADD_LATENCY"), "RQ": fmt_pkg.get(f, "REQUANT_LATENCY")}


def lane_latency(f: str) -> int:
    """gpnae_pkg::LANE_LAT: an element's pop to its result's put in the pipelined lane, from the packages."""
    L = lane_lat(f)
    steps = {"int8": 3, "bf16": 2, "fp32": 6}[f]
    return 3 + L["ACT_IN"] + 2 + steps * L["LOOP"] + ((2 + fmt_pkg.get(f, "POST_MUL_LATENCY") + L["RQ"]) if f == "int8" else 4 + L["AL"] + L["ML"])


def act_banks(n: int, lanes: int, host_words: int, rq_lat: int, loop: int = None, fmt: str = None) -> tuple:
    """sienna_top's ACT_BANKS default and the cycles a bank is held: the larger of max(2, ceil(H / I)), H = 2 N^2/lanes + rq_lat + 5, I =
    max(N^2/host_words, N^2/lanes) + 3, and for the lanes ceil((3 N^2/lanes + rq_lat + the ADD's latency + LANE_LAT + 13) / I) + 1."""
    per_lane = n * n // lanes
    hold = 2 * per_lane + rq_lat + 5
    interval = max(n * n // host_words, per_lane) + 3
    b = max(2, -(-hold // interval))
    if loop is None:
        return b, hold
    f = fmt
    lh = 3 * per_lane + fmt_pkg.get(f, "REQUANT_LATENCY") + fmt_pkg.get(f, "QUANT_ADD_LATENCY") + lane_latency(f) + 13
    return max(b, -(-lh // interval) + 1), hold


def design_credits(n: int, lanes: int, fmt: str, host_words: int = None) -> int:
    """sienna_top's SETS_IN_FLIGHT default: 2 + 2 + ACC_BANKS + RESULT_BANKS + ACT_BANKS + 1, for this geometry and format (a row of N words per host
    write unless host_words says otherwise). Every build uses it but the tests that name their own credits."""
    rq = fmt_pkg.get(fmt, "REQUANT_LATENCY") if fmt == "int8" else 0
    return 2 + 2 + ACC_BANKS + RESULT_BANKS + act_banks(n, lanes, host_words or n, rq, lane_lat(fmt)["LOOP"], fmt)[0] + 1


COLLAPSE_K = 1  # the mesh's COLLAPSE_K the build uses; --collapse-k sets it for the bit-exact golden
TB_DIR = os.path.join(ROOT, "testbenches")


TB_KNOBS = ("ACTIVATION_CODE", "NUM_SETS", "HAS_BIAS", "WEIGHT_CACHE", "ACCUM_PASSES", "MIXED_LEN", "MIXED_ACTS", "PACKED", "TRAINING_MODE",
            "DROPOUT_SEED", "RESIDUAL")  # TB_sienna (pipeline) reads these at run time (test_knobs.mem), so one build runs every test that agrees on the rest


def write_test_config(path: str, items: list) -> None:
    """test_config_pkg.sv with every item, and beside it test_knobs.mem: the TB_KNOBS items, lowercase name and value, one per line."""
    write_sv_package(path, items)
    with open(os.path.join(os.path.dirname(path), "test_knobs.mem"), "w") as f:
        f.writelines(f"{k.lower()} {v}\n" for k, v, _ in items if k in TB_KNOBS)


def write_sv_package(path: str, items: list) -> None:
    with open(path, "w") as f:
        f.write("// Auto-Generated Configuration Package\npackage test_config_pkg;\n\n")
        for name, val, vtype in items:
            kw = "shortreal" if vtype == "float" else "int"
            f.write(f"  localparam {kw} {name} = {val};\n")
        f.write("\nendpackage\n")


def _config_items(cfg: dict, fmt: str, act_type: str, num_sets: int, credits: int, passes: int, mixed: list,
                  use_bias: bool, drop_seed: int) -> list:
    """test_config_pkg's items: geometry, activation, pooling, dropout and the streamed sets; the format and its widths are the build's define's."""
    N = cfg.get("n", 16)
    sram_depth = N * N
    return [
        ("N", N, "int"),
        ("TILE_SIZE", cfg.get("tile_size", 4), "int"),
        ("NUM_LANES", cfg.get("lanes", 32), "int"),
        ("HOST_WORDS", cfg.get("host_words", N), "int"),
        ("EXACT_GOLDEN", int(fmt != "fp32"), "int"),  # the bench's golden: bit-exact in narrow formats; widths and the format are the define's
        ("SRAM_DEPTH", sram_depth, "int"),
        ("FIFO_DEPTH", cfg.get("fifo_depth", sram_depth), "int"),
        ("ACTIVATION_CODE", activation_to_code(act_type), "int"),
        ("IN_ROWS", N, "int"),
        ("IN_COLS", N, "int"),
        ("POOL_H", cfg.get("pool_h", 2), "int"),
        ("POOL_W", cfg.get("pool_w", 2), "int"),
        ("STRIDE_ROWS", cfg.get("pool_h", 2), "int"),
        ("STRIDE_COLS", cfg.get("pool_w", 2), "int"),
        ("PADDING", cfg.get("padding", 1), "int"),
        ("DROPOUT_P_PERCENT", int(round(cfg.get("dropout_p", 0.5) * 100)), "int"),
        ("LFSR_WIDTH", 32, "int"),
        ("CONTROL_WIDTH", 3, "int"),
        ("NUM_SETS", num_sets, "int"),
        ("SETS_IN_FLIGHT", credits, "int"),
        ("HAS_BIAS", int(use_bias), "int"),
        ("WEIGHT_CACHE", int(bool(cfg.get("cached", False))), "int"),
        ("ACCUM_PASSES", passes, "int"),
        ("MIXED_LEN", len(mixed), "int"),
        ("MIXED_ACTS", sum(activation_to_code(a) << (4 * i) for i, a in enumerate(mixed)), "int"),
        ("PACKED", int(bool(cfg.get("packed", False))), "int"),
        ("TRAINING_MODE", int(bool(cfg.get("training", False))), "int"),
        ("DROPOUT_SEED", drop_seed, "int"),
        ("RESIDUAL", int(bool(cfg.get("residual") or cfg.get("residual_every"))), "int"),  # int8 residual: add_<k>.mem gives each set's flags
        ("ADDR_LINES", max(1, math.ceil(math.log2(sram_depth))), "int"),
        ("COLLAPSE_K", COLLAPSE_K, "int"),  # TB_sienna (pipeline) sets sienna_top's mesh mode from it: a build item, not a run-time knob
    ]


def write_build_pkg(N: int, T: int, lanes: int, fmt: str) -> None:
    """test_config_pkg.sv of the model simulators' build (RtlSets, RtlLayer): matmul_relu_nopool's configuration in fmt, no stimulus."""
    os.makedirs(TB_DIR, exist_ok=True)
    cfg = {"n": N, "tile_size": T, "lanes": lanes, "host_words": N, "pool_h": 1, "pool_w": 1, "padding": 0}
    credits = design_credits(N, lanes, fmt)
    drop_seed = 0x2ACE0000 + 42 + int(os.environ.get("SIENNA_SEED", "0"))  # the generators' seed, so the package matches theirs
    write_test_config(os.path.join(TB_DIR, "test_config_pkg.sv"),
                      _config_items(cfg, fmt, "relu", credits + 2, credits, 1, [], fmt == "int8", drop_seed))


# ── 6. Backends: build(), run_job(job, tag) -> (outputs, sets, cycles) ───────

def check_layer_mode(text, tag):
    """Raises unless TB_sienna (layer)'s [LAYER] line gives the elaborated mesh's collapse_k and it is COLLAPSE_K."""
    m = re.search(r"\[LAYER\] sets=.*\bcollapse_k=(\d+)", text)
    if not m:
        raise RuntimeError(f"{tag}: the [LAYER] line has no collapse_k: the mesh's mode is unknown")
    if int(m.group(1)) != COLLAPSE_K:
        raise RuntimeError(f"{tag}: the build's mesh runs collapse-k {m.group(1)}, the run asked for {COLLAPSE_K}")


def read_stage_dump(path, N, rt, ct, np_):
    """TB_sienna (layer)'s int8 stage dump (the lines after the last H) as tile grids (rt N x ct N) per pass p of each output tile: {"X": {p: grid},
    "R": {p: grid}, "Q": {p: (q1, q2, y)}, "np": np_}; set k is tile (c, r)'s pass k % np_ with k // np_ = c rt + r. Raises on a duplicate or missing element."""
    lines = open(path).read().splitlines()
    last = max((i for i, l in enumerate(lines) if l.startswith("H ")), default=-1)
    got = {}
    for l in lines[last + 1:]:
        f = l.split()
        k, e = int(f[1]), int(f[2])
        t, p = divmod(k, np_)
        c, r = divmod(t, rt)
        key = (f[0], p)
        if key not in got:
            got[key] = np.full((rt * N, ct * N, 3 if f[0] == "Q" else 1), np.iinfo(np.int64).min, np.int64)
        g = got[key][r * N + e // N, c * N + e % N]
        if g[0] != np.iinfo(np.int64).min:
            raise RuntimeError(f"stage dump: set {k} element {e} has two {f[0]} lines")
        g[:] = [int(v) for v in f[3:]]
    out = {"np": np_}
    for (kind, p), g in got.items():
        if (g == np.iinfo(np.int64).min).any():
            raise RuntimeError(f"stage dump: pass {p}'s {kind} lines miss {int((g[..., 0] == np.iinfo(np.int64).min).sum())} of {g.shape[0] * g.shape[1]} elements")
        out.setdefault(kind, {})[p] = tuple(g[..., i] for i in range(3)) if kind == "Q" else g[..., 0]
    return out


INT8_FIXED_OUT = {"sigmoid": (1 / 256, -128), "tanh": (1 / 128, 0)}  # the converters' fixed output quantization (a convention)


def lane_quant(act, s_in, z_in, rq) -> tuple:
    """(s_in, z_in, s_out, z_out) the int8 lane's true function is judged on: SELU's calibrated output, tanh's and sigmoid's fixed one, ReLU and
    linear the input's own (their gate is the identity, so s_in may be None there)."""
    if s_in is None and act not in ("relu", "linear"):
        raise ValueError(f"the {act} lane's gate needs the requantize output scale (s_out)")
    s_in = 1.0 if s_in is None else s_in
    if act == "selu":
        return s_in, z_in, rq["s_selu"], rq["zout"]
    return (s_in, z_in) + INT8_FIXED_OUT.get(act, (s_in, z_in))


def _columns(job, C):
    """Per output column: its activation, requantize words (ratio, zp, amin, amax) and lane scales, from job['req'] or a packed layer's entries."""
    req, pk = job["req"], job.get("pack")
    ratio = req.get("ratio")
    ratio = code_scales(req["mult"], req["shift"]) if ratio is None else np.asarray(ratio, np.float64)
    if ratio.size < C:
        raise ValueError(f"the requantize gate needs a real scale per column: {ratio.size} for {C} columns")
    cols = []
    for c in range(C):
        act, q = job["act"], req
        if pk:
            act, q = pk["ents"][int(pk["map"][c // (C >> pk["shift"])])]
            q = q or req
        cols.append((act, float(ratio[c]), q))
    return cols


def true_clamp(kind, s_out, zp) -> tuple:
    """(lo, hi) in output codes, unrounded, of a fused kind's or a (lo, hi) real range on an output of scale s_out and zero point zp."""
    lo, hi = tuple(kind) if isinstance(kind, (tuple, list)) else FUSED_RANGE[kind]
    code = lambda v, d: d if v is None else min(127.0, max(-128.0, zp + v / s_out))
    return code(lo, -128.0), code(hi, 127.0)


def _stage(stages, kind, p):
    """One pass's grid of one kind from read_stage_dump; a missing one is a RuntimeError, as a missing element is."""
    if p not in stages.get(kind, {}):
        raise RuntimeError(f"stage dump: no {kind} lines for pass {p}")
    return stages[kind][p]


def gate_transfer(name, want, got) -> "truth.Result":
    """An exact stage (a buffer or a mux): every code must arrive unchanged."""
    want, got = (np.asarray(v, np.int64).ravel() for v in (want, got))
    bad = np.flatnonzero(want != got)
    return truth.Result(bad.size == 0 and want.size > 0, "int8", name, int(want.size), float(bad.size), 0.0, int(bad[0]) if bad.size else 0,
                        int(bad.size), int(bad.size), 0, 0, 0, [(int(i), int(got[i]), int(want[i])) for i in bad[:truth.FIRST]])


def layer_stage_gates(job, Y, stages, N) -> list:
    """[(stage, truth.Result)] of an int8 layer from TB_sienna (layer)'s stage dump: the conv's requantize on each exact int32 sum and its column's real
    scale; for a residual layer (job['add']) the identity requantize of the residual codes, hold_mem's transfer and the ADD on its real ratios, with
    the true clamps of job['clamps'] when given; the lane from the activation stage's input X to the output Y (ReLU and linear at truth.TARGET, the
    others at job['tol'], default their tier's tolerance, gpnae_model.TIER_TOL)."""
    eye = lambda W: W.shape[0] == W.shape[1] and np.array_equal(W, np.eye(W.shape[0], dtype=W.dtype))
    res = [X for X, W in job["terms"] if eye(W)] if job.get("add") is not None else []  # the residual term only in a layer with an ADD
    if job.get("add") is not None and len(res) != 1:
        raise ValueError(f"a residual layer needs one identity term, not {len(res)}")
    dense = [(X, W) for X, W in job["terms"] if not any(X is r for r in res)]
    A_q = np.hstack([np.asarray(x, np.int64) for x, _ in dense])
    W_q = np.vstack([np.asarray(w, np.int64) for _, w in dense])
    acc = wrap32(imatmul(A_q, W_q) + np.asarray(job["bias"], np.int64)[None, :])
    M, C = acc.shape
    cols = _columns(job, C)
    S = np.array([s for _, s, _ in cols])[None, :]
    zp, lo, hi = (np.array([q[k] for _, _, q in cols])[None, :] for k in ("zp", "amin", "amax"))
    relu = np.array([a == "relu" for a, _, _ in cols])[None, :]
    if not res:
        lo = np.where(relu, np.maximum(lo, zp), lo)  # ReLU's true clamp starts at its zero point
    np_ = stages["np"]
    crop = lambda g: g[:M, :C]
    out, Y = [], np.asarray(Y, np.int64)
    if res:  # the hold set (pass np_ - 2) and the add set (pass np_ - 1)
        add, R_q = job["add"], np.asarray(res[0], np.int64)[:M, :C]
        Rh = crop(_stage(stages, "R", np_ - 2))
        q1, q2, y = (crop(g) for g in _stage(stages, "Q", np_ - 1))
        lane = job["lane"]
        if job.get("clamps"):  # the conv's and the ADD's true clamps from their kinds, scales and zero points
            lo, hi = true_clamp(job["clamps"][0], job["req"]["s_out"], job["req"]["zp"])
            a_lo, a_hi = true_clamp(job["clamps"][1], lane["s_out"], add["zpo"])
        else:
            a_lo, a_hi = add["amin"], add["amax"]
        out.append(("requant", truth.gate_requantize(acc, S, zp, lo, hi, Rh)))
        out.append(("requant identity", truth.gate_requantize(R_q, 1.0, 0, -128, 127, q2)))
        out.append(("hold_mem", gate_transfer("hold_mem", Rh, q1)))  # each element its own hold beat
        r1, r2 = add["ratios"]
        a_lo = np.where(relu, np.maximum(a_lo, add["zpo"]), a_lo)  # a ReLU after the ADD is its clamp
        out.append(("add", truth.gate_quantized_add(q1, q2, r1, add["zp1"], r2, add["zp2"], 1.0, add["zpo"], a_lo, a_hi, y)))
        X = crop(_stage(stages, "X", np_ - 1))  # the ADD's output as the activation stage takes it (fill_d, the Q line's y too)
        quants = [lane_quant(a, lane["s_out"], add["zpo"], lane) for a, _, _ in cols]
    else:
        X = crop(_stage(stages, "X", np_ - 1))
        out.append(("requant", truth.gate_requantize(acc, S, zp, lo, hi, X)))
        quants = [lane_quant(a, q.get("s_out"), q["zp"], q) for a, _, q in cols]
    acts = np.array([a for a, _, _ in cols])
    for a in sorted(set(acts.tolist())):
        m = np.broadcast_to(acts[None, :] == a, X.shape)
        qa = np.array([quants[c] for c in range(C)], np.float64)[None, :, :].repeat(M, 0)[m]
        quant = tuple(qa[:, i] for i in range(4))
        bound = truth.TARGET if a in ("relu", "linear") else job.get("tol", gpnae_model.TIER_TOL[int(job.get("tier", 0))])
        r = truth.gate("int8", "linear" if a == "relu" else a, X[m], Y[m], quant=quant, bound=bound)
        out.append((f"activation {a}", r._replace(func=a)))
    return out


BUILD_ERR = re.compile(r"%Error|\berror\b|\*\*\*|Killed|terminated|relocation truncated|No space left|Disk quota", re.I)  # Verilator, g++, ld, make, the OOM killer, a full disk


def build_failed(r, name, binary):
    """A failed make: writes its whole output beside the binary, prints its error lines (wherever they fall), its last lines and that path, and raises."""
    log = binary + "_build.log"
    out = r.stdout + r.stderr
    try:
        os.makedirs(os.path.dirname(log), exist_ok=True)
        with open(log, "w") as fh:
            fh.write(r.stdout + r.stderr)
    except OSError as e:  # a full disk is itself a cause: say so, and still print the lines
        log = f"{log} (not written: {e})"
    lines = [x.rstrip() for x in out.splitlines() if x.strip()]
    hits = [x for x in lines if BUILD_ERR.search(x)]
    hits = hits if len(hits) <= 16 else hits[:8] + [f"... {len(hits) - 16} more error lines ..."] + hits[-8:]
    sys.stdout.write("\n".join([f"-- {name} build failed (make exited {r.returncode}); error lines:", *(x[:300] for x in hits),
                                 "-- its last lines:", *(x[:300] for x in lines[-12:]), f"-- whole build output: {log}"]) + "\n")
    raise RuntimeError(f"{name} build failed (whole output: {log})")


class RtlLayer:
    """TB_sienna (layer): one layer per run; software writes the configuration and the streams, then reads the results."""

    def __init__(self, N, lanes, work, fmt_name="fp32", tile_size=4):
        self.N, self.lanes, self.work, self.fmt_name, self.T = N, lanes, work, fmt_name, tile_size
        self.bin = os.path.join(SIM_DIR, "TB_sienna_layer_sim")
        self.cycles = self.sets = self.words = 0
        self.first_hold = self.first_free = self.last_log = self.last_stages = None
        self.retries = 0  # Verilator internal-error rebuilds

    def build(self):
        write_build_pkg(self.N, self.T, self.lanes, self.fmt_name)
        cmd = ["make", SIM_TARGET, "TB_MODE=layer", "TRACE=0", f"FMT={self.fmt_name}", f"N={self.N}",
               f"TILE={self.T}", f"LANES={self.lanes}", f"COLLAPSE_K={COLLAPSE_K}",
               "GEN_PKG=0"]  # the package write_build_pkg just wrote; the guard checks its COLLAPSE_K against this one
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0 and "Internal Error" in r.stdout + r.stderr:  # Verilator's intermittent V3TSP error: one rebuild, never more
            self.retries += 1
            print(f"[RETRY] Verilator internal error, rebuilding TB_sienna (layer) (retry {self.retries}): "
                  f"{next((l for l in (r.stdout + r.stderr).splitlines() if 'Internal Error' in l), '').strip()}", flush=True)
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(self.bin):
            build_failed(r, "TB_sienna (layer)", self.bin)

    def run_job(self, job, tag, plusargs=()):
        """One job as one layer -> (outputs, sets, cycles): refuses what the RTL cannot run, writes the layer file, runs TB_sienna (layer) (with plusargs
        and $SIM_ARGS), reads the results; int8 keeps the per-stage dump in last_stages, and every run its log, first hold_done cycle and the cycle its hold window closed."""
        N = self.N
        int8 = self.fmt_name == "int8"
        if int8 and job.get("req") is None:
            raise ValueError(f"{tag}: an int8 job needs its requantize parameters (job['req'])")
        rq = job.get("req")
        cfg, a, w, (M, C, rt, ct) = format_layer(job, N)
        pk = job.get("pack")
        if pk:
            pack_precheck(pk, cfg, (M, C, rt), N, self.lanes, tag)
        lf = os.path.join(self.work, f"{tag}.layer")
        of = os.path.join(self.work, f"{tag}.out")
        df = os.path.join(self.work, f"{tag}.stages")
        write_layer(lf, cfg, a, w, self.fmt_name, rq, pk, layer_epilogue(job, N) if int8 else None, job.get("bias_words"), add=job.get("add"))
        dump = [f"+dump={df}"] if int8 else []
        lanes = [f"+tier={int(job.get('tier', 0))}"]  # the layer's lane tier (pick_tier), and a coefficient image loaded after reset
        cf = os.path.join(self.work, f"{tag}.coef")
        if job.get("coef") is not None:
            write_coef(cf, job["coef"])
            lanes.append(f"+coef={cf}")
        bf, ff = os.path.join(self.work, f"{tag}.between"), os.path.join(self.work, f"{tag}.first")
        if job.get("between") is not None:  # the layer runs at the first image, then again after this image's load with no reset
            write_coef(bf, job["between"])
            lanes += [f"+between={bf}", f"+out_first={ff}"]
        if job.get("coef_busy"):  # writes to the running activation's own words while the layer streams, which the interlock must refuse
            kf = os.path.join(self.work, f"{tag}.busy")
            write_writes(kf, busy_writes(job.get("coef") or gpnae_model.default_mem(self.fmt_name), job["act"], int(job.get("tier", 0))))
            lanes.append(f"+coef_busy={kf}")
        r = subprocess.run([self.bin, f"+layer={lf}", f"+out={of}", *dump, *lanes, *plusargs, *os.environ.get("SIM_ARGS", "").split()],
                           cwd=os.path.dirname(self.bin), capture_output=True, text=True)
        if job.get("coef") is not None:
            os.remove(cf)
            os.remove(cf + ".img")
        self.first_Y = None
        if FIRED.search(r.stdout + r.stderr) is None and not re.search(r"\[LAYER\] sets=", r.stdout):
            raise RuntimeError(sim_exit_reason(tag, r.returncode, r.stdout + r.stderr))
        if FIRED.search(r.stdout + r.stderr) is None:  # a count with an x or z fails the layer by name (a ValueError its callers report)
            for pat, what in ((rf"\[LAYER\] sets=\S+ outputs=\S+ cycles=({fourstate.DEC})", "cycle count"), (rf"\[LAYER\] sets=({fourstate.DEC})", "set count")):
                try:
                    fourstate.field(pat, r.stdout, tag, what)
                except fourstate.Unknown as e:
                    raise RuntimeError(f"{tag}: {fourstate.fail_line(e)}")
        b = re.search(r"\[LAYER\] coef busy: (\d+) writes while the layer streamed, (\d+) refused", r.stdout)
        self.busy_refused = (int(b.group(1)), int(b.group(2))) if b else None
        g = re.search(r"\[Between\] loaded .* its first write (\d+) cycles after done_o", r.stdout)
        self.between_gap = int(g.group(1)) if g else None  # +between: how soon after the layer's done_o the load began
        self.last_log, self.last_stages = r.stdout, None
        h = re.search(r"\[RES\] first hold_done (\d+) cycles into the layer", r.stdout)
        self.first_hold = int(h.group(1)) if h else None
        f = re.search(r"\[RES\] first hold window closed (\d+) cycles into the layer", r.stdout)
        self.first_free = int(f.group(1)) if f else None
        if FIRED.search(r.stdout + r.stderr):  # neither assertions nor the TB's own checks change the exit code
            # every line that fired and the bench's [FAULT n] notes first: xsim runs on past an error, so the tail alone can be all
            # known-false lines (D6/D10) with the real message long before it
            hits = [x for x in (r.stdout + r.stderr).splitlines() if FIRED.search(x) or x.startswith("[FAULT ")]
            sys.stdout.write("\n".join(hits[:40]) + "\n" + (r.stdout + r.stderr)[-3000:])
            raise RuntimeError(f"{tag}: an assertion or a testbench check failed in the layer simulation")
        coef_image_ran(r.stdout, tag, int(job.get("coef") is not None) + int(job.get("between") is not None))
        m = re.search(r"\[LAYER\] sets=(\d+) outputs=(\d+) cycles=(\d+) a_rows=(\d+)/(\d+) w_rows=(\d+)/(\d+)", r.stdout)
        e = re.search(r"epilogues=(\d+)/(\d+)", r.stdout)
        if not m or m.group(4) != m.group(5) or m.group(6) != m.group(7) or (int8 and (not e or e.group(1) != e.group(2))):
            sys.stdout.write(r.stdout[-3000:])
            raise RuntimeError(f"{tag}: layer simulation failed")
        check_layer_mode(r.stdout, tag)
        outs = read_outputs(of, self.fmt_name, tag)
        if job.get("between") is not None:
            self.first_Y = self._tiles(read_outputs(ff, self.fmt_name), rt, ct, int8, tag)[:M, :C]
            os.remove(bf)
            os.remove(bf + ".img")
            os.remove(ff)
        if int8:
            self.last_stages = read_stage_dump(df, N, rt, ct, -(-cfg["kb"] // N) + cfg["residual"])
            os.remove(df)
        os.remove(lf)
        os.remove(of)
        Y = self._tiles(outs, rt, ct, int8, tag)
        n, cyc = int(m.group(1)), int(m.group(3))
        self.sets += n
        self.cycles += cyc
        self.words += (len(a) + len(w)) * N
        return Y[:M, :C], n, cyc

    def _tiles(self, outs, rt, ct, int8, tag):
        """The output tiles in the spec's order (column blocks outer, row tiles inner) as one matrix."""
        N = self.N
        if len(outs) != rt * ct:
            raise RuntimeError(f"{tag}: {len(outs)} output tiles, expected {rt * ct}")
        Y = np.zeros((rt * N, ct * N), np.int64 if int8 else np.float32)
        k = 0
        for c in range(ct):
            for r_ in range(rt):
                Y[r_ * N : (r_ + 1) * N, c * N : (c + 1) * N] = outs[k].reshape(N, N)
                k += 1
        return Y

    def exact(self, job):
        """Bit-exact words run_job must return for a float job, from the streams format_layer sends: per tile its depth passes, the residual's identity pass, the bias."""
        N, fmt = self.N, self.fmt_name
        cfg, a, w, (M, C, rt, ct) = format_layer(job, N)
        dt = -(-cfg["kb"] // N)
        cached = rt > 1 and dt <= WC_TILES // 2  # sienna_sched's rule: a cached block's weight tiles are sent once
        ab, wb = fmt_bits(a, fmt), fmt_bits(w, fmt)
        eye = fmt_bits(np.eye(N, dtype=np.float32), fmt)  # the residual pass's B, sienna_sched's ONE_VALUE on the diagonal
        Y = np.zeros((rt * N, ct * N), np.int64)
        ai = wi = 0
        for c in range(ct):
            b = None
            if cfg["bias"]:
                b, wi = wb[wi], wi + 1
                if job.get("bias_words") is not None:  # TEST ONLY: the raw words write_layer sent
                    seg = np.asarray(job["bias_words"], np.int64)[c * N:(c + 1) * N]
                    b = np.concatenate([seg, b[seg.size:]])
            for r in range(rt):
                if r == 0 or not cached:
                    Wt, wi = [wb[wi + t * N:wi + (t + 1) * N] for t in range(dt)], wi + dt * N
                passes, ai = [(ab[ai + t * N:ai + (t + 1) * N], Wt[t]) for t in range(dt)], ai + dt * N
                if cfg["residual"]:
                    passes, ai = passes + [(ab[ai:ai + N], eye)], ai + N
                Y[r * N:(r + 1) * N, c * N:(c + 1) * N] = exact_sum(passes, b, job["act"], N, fmt, self.T, tier=int(job.get("tier", 0)),
                                                                     mem=job.get("coef"))
        if ai != len(ab) or wi != len(wb):
            raise RuntimeError(f"exact: decoded {ai}/{len(ab)} A rows and {wi}/{len(wb)} W rows of format_layer's streams")
        return Y[:M, :C]


class RtlSets:
    """The TB_sienna (sets) binary, built once per configuration and run once per layer."""

    def __init__(self, N, lanes, work, host_gaps=False, tile_size=4):
        self.N, self.lanes, self.work, self.T = N, lanes, work, tile_size
        self.host_gaps = host_gaps  # TB_sienna (pipeline)'s handshake instead of a streaming host
        self.bin = os.path.join(SIM_DIR, "TB_sienna_sets_sim")
        self.cycles = 0
        self.sets = 0

    def build(self):
        if COLLAPSE_K == 0:
            raise ValueError("TB_sienna (sets) builds collapse-k 1")
        write_build_pkg(self.N, self.T, self.lanes, "fp32")
        r = subprocess.run(["make", SIM_TARGET, "TB_MODE=sets", "TRACE=0",
                            "FMT=fp32", f"N={self.N}", f"TILE={self.T}", f"LANES={self.lanes}",
                            "GEN_PKG=0"],  # the package write_build_pkg just wrote, which is fp32
                           cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(self.bin):
            build_failed(r, "TB_sienna (sets)", self.bin)

    def run(self, groups, act, tag, tier=0, coef=None, busy=False):
        """groups' sets through TB_sienna (sets) at the lanes' tier, after loading the coefficient image coef (a gpnae_model.Mem) when given;
        busy: busy_writes to act's words while the sets stream, which the interlock must refuse (counted in busy_refused)."""
        sets_f = os.path.join(self.work, f"{tag}.sets")
        out_f = os.path.join(self.work, f"{tag}.out")
        n = write_sets(sets_f, groups, act)
        lanes = [f"+tier={int(tier)}"]
        if coef is not None:
            write_coef(os.path.join(self.work, f"{tag}.coef"), coef)
            lanes.append(f"+coef={os.path.join(self.work, f'{tag}.coef')}")
        if busy:
            kf = os.path.join(self.work, f"{tag}.busy")
            write_writes(kf, busy_writes(coef or gpnae_model.default_mem("fp32"), act, int(tier)))
            lanes.append(f"+coef_busy={kf}")
        r = subprocess.run([self.bin, f"+sets={sets_f}", f"+out={out_f}"] + lanes + (["+host_gaps"] if self.host_gaps else []),
                           cwd=os.path.dirname(self.bin),
                           capture_output=True, text=True)
        if FIRED.search(r.stdout + r.stderr):  # neither assertions nor the TB's own checks change the exit code
            # every line that fired and the bench's [FAULT n] notes first: xsim runs on past an error, so the tail alone can be all
            # known-false lines (D6/D10) with the real message long before it
            hits = [x for x in (r.stdout + r.stderr).splitlines() if FIRED.search(x) or x.startswith("[FAULT ")]
            sys.stdout.write("\n".join(hits[:40]) + "\n" + (r.stdout + r.stderr)[-3000:])
            raise RuntimeError(f"{tag}: an assertion or a testbench check failed in the model simulation")
        coef_image_ran(r.stdout, tag, int(coef is not None))
        try:  # a count with an x or z fails the model run by name
            fourstate.field(rf"\[MODEL\] sets=\S+ outputs=\S+ cycles=({fourstate.DEC})", r.stdout, tag, "cycle count")
        except fourstate.Unknown as e:
            raise RuntimeError(f"{tag}: {fourstate.fail_line(e)}")
        b = re.search(r"\[MODEL\] coef busy: (\d+) writes while sets streamed, (\d+) refused", r.stdout)
        self.busy_refused = (int(b.group(1)), int(b.group(2))) if b else None
        m = re.search(r"\[MODEL\] sets=(\d+) outputs=(\d+) cycles=(\d+) mesh_busy=(\d+) act_busy=(\d+) order_errors=(\d+)", r.stdout)
        if not m or int(m.group(6)) != 0:
            sys.stdout.write(r.stdout[-3000:])
            raise RuntimeError(f"{tag}: simulation failed")
        outs = read_outputs(out_f, "fp32", tag)
        os.remove(sets_f)
        os.remove(out_f)
        cyc = int(m.group(3))
        self.cycles += cyc
        self.sets += n
        return outs, n, cyc

    def run_job(self, job, tag):
        """One job as N x N sets in tile order -> (outputs, sets, cycles); a tile's result is its last set's, partial sets return none."""
        N = self.N
        groups, (P, C, rt, ct) = tile_job(job, N)
        outs, n, cyc = self.run(groups, job["act"], tag, int(job.get("tier", 0)), job.get("coef"), bool(job.get("coef_busy")))
        Y = np.zeros((rt * N, ct * N), np.float32)
        k = 0
        for (r, c), passes, _ in groups:
            k += len(passes) - 1  # partial sets complete with no output
            o = outs[k]
            k += 1
            if o.size != N * N:
                raise RuntimeError(f"{tag}: tile {r},{c} returned {o.size} words")
            Y[r * N : (r + 1) * N, c * N : (c + 1) * N] = o.reshape(N, N)
        return Y[:P, :C], n, cyc

    def exact(self, job):
        """Bit-exact fp32 words run_job must return: per group its passes (zero weight tiles skipped, as tile_job sends them) and its bias, then the lane."""
        N = self.N
        groups, (P, C, rt, ct) = tile_job(job, N)
        Y = np.zeros((rt * N, ct * N), np.int64)
        for (r, c), passes, bias in groups:
            pb = [(word_bits(A, "fp32"), word_bits(B, "fp32")) for A, B in passes]  # write_sets sends the float32 words as they are
            Y[r * N:(r + 1) * N, c * N:(c + 1) * N] = exact_sum(pb, None if bias is None else word_bits(bias, "fp32"), job["act"], N, "fp32", self.T,
                                                                 tier=int(job.get("tier", 0)), mem=job.get("coef"))
        return Y[:P, :C]


class Emulator(RtlSets):
    """Numpy stand-in for the RTL with the same set stream: checks tiling and reassembly, not the hardware."""

    exact = None  # not the hardware: no bit-exact model, only the fp32 bound

    def build(self):
        pass

    def run(self, groups, act, tag, tier=0, coef=None, busy=False):  # ReLU and linear only: the lanes' tier, memory and load path do not apply
        outs, n = [], 0
        for _, passes, bias in groups:
            acc = None
            for k, (A, B) in enumerate(passes):
                p = A.astype(np.float32) @ B.astype(np.float32)
                if bias is not None and k == 0:
                    p = (p + bias[None, :]).astype(np.float32)
                acc = p if acc is None else (acc + p).astype(np.float32)
                n += 1
                outs.append(np.zeros(0, np.float32))
            outs[-1] = (np.maximum(acc, 0) if act == "relu" else acc).ravel()
        self.sets += n
        return outs, n, 0


# ── 7. Runtime: a model graph through a backend ──────────────────────────────

def macs_of(job):
    """Multiply-accumulates the model defines: structural zeros and identity (residual) passes not counted."""
    if job.get("pool"):
        return int(job["terms"][0][1].size)  # one add per input element
    n = 0
    for X, W in job["terms"]:
        if W.shape[0] == W.shape[1] and np.array_equal(W, np.eye(W.shape[0], dtype=W.dtype)):
            continue
        if job.get("req") is not None:  # int8: a zero weight code is data (a small weight quantized away), not structure
            n += X.shape[0] * (W.shape[0] if job.get("kk") else W.size)
        else:
            n += X.shape[0] * np.count_nonzero(W)
    return int(n)


# The model gate's bounds, one place; the hardware itself is judged bit for bit against the backend's exact model in every float format.
LAYER_BOUND = {  # max|hw-ref|/max|ref| per layer against float64 on the same operands: the check a bug shared by the RTL and its exact model must pass
    "fp32": 1e-4,  # also regression.py's gemm bound; measured worst 3.29e-05 over 187 layers (mg_fp32c), 3x margin
    "bf16": 0.02,  # fp32 sums: measured worst 3.77e-03 (vww L04, ba3_models_N16_bf16), about half a bf16 ulp of the largest output (2^-8 = 3.9e-03 is the RNE limit), 5x margin; bf16 sums were 3.35e-02 to 1.83 in every model, so they fail it
}
CLASSIFIERS = ("resnet8", "kws", "vww", "selu", "sienna")  # top-1 must equal the float reference's in every format
CIFAR_MODELS = ("resnet8", "selu")  # take CIFAR-10 test images (--ref-accuracy, perf-sample indices)


def tie_within_bound(ref_logits, fmt: str) -> np.ndarray:
    """Per row, whether the golden's top two scores lie within the format's bound of each other (LAYER_BOUND x max |golden|): a decision the format's
    own precision cannot resolve, so a differing top-1 there is reported, not gated."""
    r = np.asarray(ref_logits, np.float64).reshape(len(ref_logits), -1)
    top = np.sort(r, axis=1)
    return (top[:, -1] - top[:, -2]) <= LAYER_BOUND[fmt] * (float(np.max(np.abs(r))) or 1.0)


def layer_bound(fmt: str, act: str, tier: int = 0) -> float:
    """A layer's bound against float64: the format's, or for a lane activation (SELU, sigmoid, tanh) its tier's tolerance if that is looser."""
    return LAYER_BOUND[fmt] if act in ("relu", "linear") else max(LAYER_BOUND[fmt], gpnae_model.TIER_TOL[tier])
SCORE_BOUND = {"fp32": 1e-3, "bf16": 1e-2,  # ad01 score |hw-ref|/ref vs the float model: fp32 measured 1.85e-05 (54x margin); bf16 with fp32 sums measured 2.24e-03 (ba3_models_N16_bf16, 4.5x margin)
               "int8": 5e-2}  # against the TFLite interpreter's score: its requantize double-rounds where int8Requantizer rounds half up, so about 40% of the output codes differ by one step after ten layers; measured 1.65e-2 on two slices (2026-11-04)
REPORTED = set()  # (model, format) known limits: float checks shown as FAIL, not counted; bit-exact still gates; ad01 bf16 left it once bf16 summed in fp32


def parse_fault(spec):
    """TEST ONLY: word|shared:MODEL:LAYER:INDEX[:BIT] flips one output word's bit after the simulation (shared: in the exact model too); top1:MODEL swaps the top two outputs."""
    if not spec:
        return None
    p = spec.split(":")
    if p[0] == "top1" and len(p) == 2:
        return {"kind": "top1", "model": p[1], "spec": spec, "applied": False}
    if p[0] in ("word", "shared") and len(p) in (4, 5):
        return {"kind": p[0], "model": p[1], "layer": p[2], "index": int(p[3]), "bit": int(p[4]) if len(p) == 5 else 0, "spec": spec, "applied": False}
    raise ValueError(f"--fault {spec}: expected word:MODEL:LAYER:INDEX[:BIT], shared:MODEL:LAYER:INDEX[:BIT] or top1:MODEL")


def flip_bit(y, fmt, index, bit):
    """TEST ONLY: a layer's float32 outputs with bit `bit` of word `index` (in the build's format) flipped."""
    if not 0 <= bit < 1 + sum(FORMATS[fmt]):
        raise ValueError(f"--fault: bit {bit} is outside a {fmt} word")
    y = np.array(y, np.float32)
    y.view(np.uint32).flat[index] ^= np.uint32(1 << (bit + 23 - FORMATS[fmt][1]))
    return y


def check_layer(sim, job, y, fmt, fault=None):
    """Hardware correctness of one layer -> (y as the next layer takes it, record): every word against the backend's bit-exact model; a test-only fault flips one first."""
    if fault and 0 <= fault["index"] < np.size(y):  # an index outside the layer leaves the fault unapplied, which gate_verdict fails
        y = flip_bit(y, fmt, fault["index"], fault["bit"])
        fault["applied"] = True
    else:
        fault = None
    exact = getattr(sim, "exact", None)
    if exact is None:
        if isinstance(sim, Emulator):
            return y, None  # the numpy stand-in is not hardware; only its float bound applies
        raise RuntimeError(f"{type(sim).__name__} has no bit-exact model (exact): the model gate cannot judge it")
    want = exact(job)
    if fault and fault["kind"] == "shared":  # a bug the RTL and its model share: only the float bound can see it
        want = want.copy()
        want.flat[fault["index"]] ^= 1 << fault["bit"]
    got = word_bits(y, fmt)
    bad = np.flatnonzero(got != want)
    rec = {"differ": int(bad.size), "words": int(got.size)}
    if bad.size:
        i, w = int(bad[0]), (1 + sum(FORMATS[fmt])) // 4
        rec.update(index=i, row=i // got.shape[1], col=i % got.shape[1], expected=f"{int(want.flat[i]):0{w}x}", got=f"{int(got.flat[i]):0{w}x}")
    return y, rec


def judge(name, desc, fmt, stats, r):
    """The gate on one inference: hardware (each layer bit-exact, and within its bound of float64: layer_bound) and task (top-1, or ad01's score) against the float model.
    A REPORTED (model, format) moves only its float checks (bound, task) to reported; a bit-exact failure always gates. With the lanes at tier 1 or 2 the task
    check is reported, not gated (the tiers trade accuracy for time), while every layer must still meet its tier's bound."""
    rep = (name, fmt) in REPORTED
    why = " (reported, not gated: a known limit in model_runner.REPORTED)"
    tier = max((s.get("tier", 0) for s in stats), default=0)
    if tier and not rep:  # the lanes' 5% and 10% tiers trade accuracy for time: a class that flips there is the measurement, not a failure
        rep, why = True, f" (reported, not gated: the lanes ran at tier {tier})"
    hw, bad, task, reported = [], set(), [], []
    for s in stats:
        L, e = f"L{s['layer']:02d}", s["exact"]
        if e and e["differ"]:
            hw.append(f"FAIL hardware {name} [{desc}] {L}: {e['differ']} of {e['words']} words differ from the bit-exact model; "
                      f"first at index {e['index']} (row {e['row']}, col {e['col']}): expected {e['expected']} got {e['got']}")
            bad.add(L)
        b = layer_bound(fmt, s.get("act", "linear"), s.get("tier", 0))
        if not s["err"] <= b:  # NaN fails too
            m = f"FAIL hardware {name} [{desc}] {L}: max|hw-ref|/max|ref| {s['err']:.2e} above the {fmt} bound {b:g}"
            if rep and not tier:  # a layer outside its tier's own bound is a hardware failure at every tier
                reported.append(m + why)
            else:
                hw.append(m)
                bad.add(L)
    if name in CLASSIFIERS:
        line = f"top-1 hw {r['hw_top']} ref {r['ref_top']}"
        if r["hw_top"] != r["ref_top"]:
            m = f"FAIL task {name} [{desc}]: top-1 {r['hw_top']} differs from the float reference's {r['ref_top']}"
            if not rep and r.get("ref_out") is not None and bool(tie_within_bound(np.asarray(r["ref_out"])[None, :], fmt)[0]):
                reported.append(m + f" (reported, not gated: the reference's top two outputs lie within the {fmt} bound of each other)")
            else:
                (reported if rep else task).append(m + why if rep else m)
    else:  # ad01: the mean reconstruction error over the inference's slices
        sh, sr, bound = float(np.mean(r["score_hw"])), float(np.mean(r["score_ref"])), SCORE_BOUND[fmt]
        rel = abs(sh - sr) / sr
        line = f"anomaly score hw {sh:.6f} ref {sr:.6f}, |hw-ref|/ref {rel:.2e}, bound {bound:g}"
        if not rel <= bound:
            m = f"FAIL task {name} [{desc}]: anomaly score {sh:.6f} against the float reference's {sr:.6f}, |hw-ref|/ref {rel:.2e} above {bound:g}"
            (reported if rep else task).append(m + why if rep else m)
    return {"hw": hw, "bad_layers": sorted(bad), "task": task, "reported": reported, "task_line": line, "rep_key": (name, fmt) if rep else None}


def verdict_word(g, kind: str) -> str:
    """judge's word for one part ('hw' or 'task') of an inference: a reported failure reads FAIL (reported, not gated), never PASS."""
    if g[kind]:
        return "FAIL"
    tag = "FAIL hardware" if kind == "hw" else "FAIL task"
    return "FAIL (reported, not gated)" if any(m.startswith(tag) for m in g["reported"]) else "PASS"


def gate_verdict(tally, models, fault=None) -> tuple:
    """(ok, extra failures, notes) of a whole run: no hardware or task failure, every requested model ran, a test-only fault was applied."""
    extra = [f"FAIL coverage: {m} ran no inference" for m in models if not tally["runs"].get(m)]
    if not tally["layers"]:
        extra.append("FAIL coverage: no layer was checked")
    if fault and not fault.get("applied"):
        extra.append(f"FAIL fault: --fault {fault['spec']} was never applied (no such model, layer or index in its first inference, or a conv fused into its ADD)")
    notes = [f"NOTE: REPORTED entry {k} passed every check it covers; it can be dropped from REPORTED"
             for k in sorted(tally["rep_seen"]) if k not in tally["rep_failed"]]
    return not tally["hw"] and not tally["task"] and not extra, extra, notes


def run_checked(job, sim, tag, fault=None):
    """One job on sim (None: the float64 reference), judged as the model gate judges a layer -> (float32 outputs, stat): the hardware's words against
    the backend's bit-exact model (check_layer), its error against float64 on the operands it took (a narrow format's operands are rounded first), and
    apart, against the unrounded float64 (err_vs_float)."""
    _, ref_float = job_reference(job)
    fmt = getattr(sim, "fmt_name", "fp32")
    if fmt != "fp32":  # the hardware takes rounded operands; judge it on those, and report the format's own cost apart
        job = dict(job, terms=[(op_round(X, fmt), op_round(W, fmt)) for X, W in job["terms"]],
                   bias=None if job["bias"] is None else op_round(job["bias"], fmt))
    _, ref = job_reference(job)
    if job["act"] not in ("relu", "linear"):  # job_reference knows the bypass activations; the lanes' functions in float64 here
        ref = _true_act(ref, job["act"])
        ref_float = _true_act(ref_float, job["act"])
    if sim is None:
        y, n, cyc = ref.astype(np.float32), 0, 0
    else:
        y, n, cyc = sim.run_job(job, tag)
    rec = None
    if sim is not None:
        y, rec = check_layer(sim, job, y, fmt, fault)
    scale = float(np.max(np.abs(ref))) or 1.0
    err = float(np.max(np.abs(y.astype(np.float64) - ref))) / scale
    err_fmt = float(np.max(np.abs(y.astype(np.float64) - ref_float))) / (float(np.max(np.abs(ref_float))) or 1.0)
    return y, {"tag": tag, "sets": n, "cycles": cyc, "macs": macs_of(job), "passes": len(job["terms"]), "shape": list(job["shape"]),
               "err": err, "err_vs_float": err_fmt, "exact": rec}


def _true_act(y, act):
    """A lane function on float64 values (the true function, not the lane's polynomial): SELU, sigmoid, tanh."""
    y = np.asarray(y, np.float64)
    if act == "tanh":
        return np.tanh(y)
    if act == "sigmoid":
        return 1.0 / (1.0 + np.exp(-y))
    if act == "selu":
        return 1.0507009873554805 * np.where(y > 0, y, 1.6732632423543772 * (np.exp(np.minimum(y, 0)) - 1.0))
    raise ValueError(act)


def maxpool2d(x, f, st, same=False):
    """Max pooling of an NHWC tensor in float64: VALID (Keras's MaxPooling2D default), or same: TensorFlow's SAME, padded with -inf (the
    extra row and column at the bottom and right)."""
    if same:
        _, oh, pt, pb = (None,) + _same_pad(x.shape[1], f[0], st[0])
        _, ow, pl, pr = (None,) + _same_pad(x.shape[2], f[1], st[1])
        x = np.pad(x.astype(np.float64), ((0, 0), (pt, pb), (pl, pr), (0, 0)), constant_values=-np.inf)
    _, H, W, C = x.shape
    oh, ow = (H - f[0]) // st[0] + 1, (W - f[1]) // st[1] + 1
    out = np.full((1, oh, ow, C), -np.inf)
    for i in range(f[0]):
        for j in range(f[1]):
            out = np.maximum(out, x[:, i : i + st[0] * oh : st[0], j : j + st[1] * ow : st[1], :].astype(np.float64))
    return out


def execute(model, x, sim=None, log=None, fault=None, jobs=None, tier=0):
    """Runs the graph. With sim, compute ops run on the RTL, each checked bit for bit (check_layer), and outputs feed the next layer; otherwise float64 reference.
    jobs, a list, collects (layer index, kind, job) for every compute op as lowered on this input; tier is the lanes' accuracy tier for SELU, sigmoid and tanh layers."""
    ops, consts = model["ops"], model["consts"]
    t = dict(consts)
    t[model["input"]] = x.astype(np.float32)
    producers = {o: op for op in ops for o in op["outputs"]}
    consumers = {}
    for op in ops:
        for i in op["inputs"]:
            consumers[i] = consumers.get(i, 0) + 1
    fused = set()
    for op in ops:
        if op["kind"] == "ADD":
            for ti in op["inputs"]:
                p = producers.get(ti)
                if p is not None and p["kind"] in ("CONV_2D", "DEPTHWISE_CONV_2D") and p["act"] == "linear" and consumers[ti] == 1:
                    fused.add(id(p))
    stats = []
    for li, op in enumerate(ops):
        kind = op["kind"]
        out = op["outputs"][0]
        if id(op) in fused:
            continue  # computed inside the ADD that consumes it
        if kind == "RESHAPE":
            t[out] = t[op["inputs"][0]].reshape(model["shapes"][out])
            continue
        if kind == "SOFTMAX":
            v = t[op["inputs"][0]].astype(np.float64)
            e = np.exp(v - v.max(axis=-1, keepdims=True))
            t[out] = (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)  # host
            continue
        if kind == "MAX_POOL_2D":
            t[out] = maxpool2d(t[op["inputs"][0]], op["filter"], op["stride"], op.get("same", False)).astype(np.float32)  # host: a conv output's spatial pool is not a set's 2D pool
            continue
        job = fuse_add(op, producers, t, consts, consumers) if kind == "ADD" else lower_op(op, t, consts)
        if job["act"] not in ("relu", "linear"):
            job["tier"] = tier
        if jobs is not None:
            jobs.append((li, kind, job))
        y, st = run_checked(job, sim, f"L{li:02d}", fault if fault and fault.get("layer") == f"L{li:02d}" else None)
        stats.append(dict(st, layer=li, kind=kind, act=job["act"], tier=tier))
        if log:
            rec = st["exact"]
            ex = "" if rec is None else f"  bit-exact {rec['differ']}/{rec['words']} differ"
            log(f"    L{li:02d} {kind:<18} {str(job['shape']):<18} sets {st['sets']:6d}  cycles {st['cycles']:8d}  MACs {st['macs']:9d}  max err/max|ref| {st['err']:.2e}{ex}")
        t[out] = y.reshape(job["shape"]).astype(np.float32)
    return t[model["output"]], stats


def quantize_input(x, t: dict) -> np.ndarray:
    """Float input x as the int8 model's input tensor t takes it: round(x / scale) + zero point, clamped to int8."""
    return np.clip(np.rint(np.asarray(x, np.float64) / float(t["scale"][0])) + int(t["zp"][0]), -128, 127).astype(np.int64)


def avgpool_int8(x, f, st, same, lo, hi) -> np.ndarray:
    """TFLite's int8 AVERAGE_POOL_2D on NHWC codes: the window sum divided by its count, rounded half away from zero, clamped (input and output share
    scale and zero point, which TFLite requires)."""
    _, H, W, C = x.shape
    if same:
        raise ValueError("SAME-padded average pooling is not supported (the MLPerf Tiny models pool VALID)")
    oh, ow = (H - f[0]) // st[0] + 1, (W - f[1]) // st[1] + 1
    out = np.zeros((1, oh, ow, C), np.int64)
    n = f[0] * f[1]
    for i in range(oh):
        for j in range(ow):
            acc = x[0, i * st[0] : i * st[0] + f[0], j * st[1] : j * st[1] + f[1], :].astype(np.int64).sum(axis=(0, 1))
            out[0, i, j] = np.where(acc >= 0, (acc + n // 2) // n, -((-acc + n // 2) // n))
    return np.clip(out, lo, hi)


def softmax_int8(q, t_in: dict, t_out: dict) -> np.ndarray:
    """Softmax of dequantized int8 codes, requantized to the output tensor (TFLite: scale 1/256, zero point -128), in float64 on the host."""
    v = (np.asarray(q, np.float64) - int(t_in["zp"][0])) * float(t_in["scale"][0])
    e = np.exp(v - v.max(axis=-1, keepdims=True))
    p = e / e.sum(axis=-1, keepdims=True)
    return np.clip(np.rint(p / float(t_out["scale"][0])) + int(t_out["zp"][0]), -128, 127).astype(np.int64)


def execute_int8(model: dict, q, sim=None, log=None, tier: int = 0) -> tuple:
    """Runs an int8 classifier (load_int8_graph(whole=True)) on input codes q: every CONV_2D and FULLY_CONNECTED is an int8 layer job on sim (None: the
    bit-exact model), a conv that feeds only an ADD runs as that ADD's residual job (job_of_add_record), average pooling, reshape and softmax run on
    the host in the int8 domain. Returns (output codes, stats): per job its sets, cycles, MACs and every stage gate on the true function."""
    ops = model["ops"]
    t = {model["input"]: np.asarray(q, np.int64)}
    consumers = {}
    for op in ops:
        for i in op["inputs"]:
            consumers[i] = consumers.get(i, 0) + 1
    producer = {op["output"]["index"]: op for op in ops}
    deferred = set()  # convs that feed only an ADD, with no fused activation: computed inside the ADD's residual job
    for op in ops:
        if op["kind"] == "ADD":
            for i in op["inputs"]:
                p = producer.get(i)
                if p is not None and p["kind"] in ("CONV_2D", "FULLY_CONNECTED") and p["fused"] == "none" and consumers[i] == 1 and i not in deferred:
                    deferred.add(i)
                    break
    stats = []

    def run(job, tag, shape):
        if sim is None:
            Y = int8_residual_exact(*_residual_args(job)) if job.get("add") is not None else layer_truth(job, np.zeros(job["shape"], np.int64))[1]
            n = cyc = 0
            gates = []
        else:
            Y, n, cyc = sim.run_job(job, tag)
            gates = layer_stage_gates(job, Y, sim.last_stages, sim.N)
        st = {"tag": tag, "sets": n, "cycles": cyc, "macs": macs_of(job), "shape": list(shape), "gates": gates, "bad": [g for g, r in gates if not r.ok]}
        stats.append(st)
        if log:
            line = "; ".join(f"{g} {'PASS' if r.ok else 'FAIL'}" for g, r in gates) or "golden"
            log(f"    {tag:<6} {job.get('add') is not None and 'CONV+ADD' or 'LAYER':<9} {str(tuple(shape)):<18} sets {n:6d}  cycles {cyc:8d}  MACs {st['macs']:9d}  {line}")
        return np.asarray(Y, np.int64).reshape(shape)

    for li, op in enumerate(ops):
        kind, out = op["kind"], op["output"]["index"]
        tag = f"L{li:02d}"
        if kind == "RESHAPE":
            t[out] = t[op["inputs"][0]].reshape(op["output"]["shape"])
        elif kind == "SOFTMAX":
            t[out] = softmax_int8(t[op["inputs"][0]], op["input"], op["output"])
        elif kind == "AVERAGE_POOL_2D":
            if not math.isclose(float(op["input"]["scale"][0]), float(op["output"]["scale"][0])) or int(op["input"]["zp"][0]) != int(op["output"]["zp"][0]):
                raise ValueError(f"{tag}: average pooling with a changed quantization is not supported")
            t[out] = avgpool_int8(t[op["inputs"][0]], op["filter"], op["stride"], op["same"], *op["act_range"])
        elif kind in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
            if out in deferred:
                continue
            rec = record_of_tflite(op, tag)
            x = t[op["inputs"][0]]
            job, shape = job_of_record(rec, [x[0]] if rec.kind != "fc" else x.reshape(-1, rec.w_q.shape[1]))
            t[out] = run(job, tag, shape)
        elif kind == "ADD":
            conv_t = next(i for i in op["inputs"] if i in deferred)
            other = next(i for i in op["inputs"] if i != conv_t)
            p = producer[conv_t]
            rec = record_of_tflite(p, f"L{ops.index(p):02d}")
            x = t[p["inputs"][0]]
            job, shape = job_of_add_record(rec, add_record_of_tflite(op, conv_t, tag), [x[0]] if rec.kind == "conv" else x.reshape(-1, rec.w_q.shape[1]), t[other])
            t[out] = run(job, f"{tag}+L{ops.index(p):02d}", shape)
        else:
            raise ValueError(f"{tag}: {kind}")
    return t[model["output"]], stats


def _residual_args(job) -> tuple:
    """int8_residual_exact's arguments from a residual job (job_of_add_record): the conv's codes and words, the residual codes, the ADD and lane words."""
    (X, W), (R, _) = job["terms"]
    return (np.asarray(X, np.int64), np.asarray(W, np.int64), np.asarray(job["bias"], np.int64), job["req"], np.asarray(R, np.int64), job["add"], job["lane"], job["act"])


def tflite_run(path: str, q) -> np.ndarray:
    """The TFLite interpreter (reference kernels) on int8 input codes q, one row at a time: the CPU golden of an int8 model."""
    import tensorflow as tf  # lazily: model_runner imports without TensorFlow
    it = tf.lite.Interpreter(model_path=path, experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    q = np.asarray(q, np.int8)
    rows = q.reshape((-1,) + tuple(i["shape"][1:]))
    outs = []
    for r in rows:
        it.set_tensor(i["index"], r[None])
        it.invoke()
        outs.append(it.get_tensor(o["index"]).astype(np.int64))
    return np.concatenate(outs)


# ── 8. CLI: --action model (default), --action tflite [--pack] ───────────────

def cifar_test(data_dir):
    import pickle
    d = pickle.load(open(os.path.join(data_dir, "cifar-10-batches-py", "test_batch"), "rb"), encoding="bytes")
    x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32)  # raw 0..255, as train.py feeds it
    return x, np.array(d[b"labels"])


def kws_mfcc(wav_path):
    """49 x 10 MFCCs as the MLPerf Tiny KWS get_dataset.py computes them with tf.signal, redone in numpy."""
    import wave
    w = wave.open(wav_path)
    a = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, w.getnchannels())[:, 0].astype(np.float32)
    a = np.pad(a / a.max(), (0, max(0, 16000 - a.size)))[:16000]  # scaled by the max, as reduce_max does
    frame, step, nfft = 480, 320, 512  # 30 ms window, 20 ms stride, next power of two
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frame) / frame)  # periodic Hann
    frames = np.stack([a[i : i + frame] * win for i in range(0, a.size - frame + 1, step)])
    spec = np.abs(np.fft.rfft(frames, nfft))
    mel = lambda f: 1127.0 * np.log1p(f / 700.0)
    bins = mel(np.linspace(0, 8000, nfft // 2 + 1)[1:])[:, None]
    edges = np.linspace(mel(20.0), mel(4000.0), 42)
    lo, ce, hi = edges[:-2], edges[1:-1], edges[2:]
    wts = np.maximum(0, np.minimum((bins - lo) / (ce - lo), (hi - bins) / (hi - ce)))
    wts = np.vstack([np.zeros((1, 40)), wts])  # the DC bin carries no weight
    logmel = np.log(spec @ wts + 1e-6)
    n = np.arange(40)
    dct = 2 * np.cos(np.pi * np.outer(2 * n + 1, np.arange(40)) / 80)  # unnormalized DCT-II
    mfcc = (logmel @ dct) / np.sqrt(80.0)
    return mfcc[:, :10].reshape(1, 49, 10, 1).astype(np.float32)


def model_inputs(name, mdir, count, seed):
    """Real inputs where MLPerf Tiny ships them; otherwise seeded synthetic inputs, flagged as such."""
    rng = np.random.RandomState(seed)
    if name in CIFAR_MODELS:
        x, y = cifar_test(os.path.join(mdir, "data"))
        idx = np.load(os.path.join(mdir, "perf_samples_idxs.npy"))[:count]
        return [(x[i : i + 1], int(y[i]), f"cifar10_test[{i}]") for i in idx], "CIFAR-10 test images (MLPerf Tiny perf-sample indices)"
    if name == "ad01":
        v = np.fromfile(os.path.join(mdir, "normal_id_01_00000000_hist_librosa.bin"), dtype="<f4").reshape(-1, 640)
        runs = [(v[i : i + 1], None, f"dcase01 slice {i}") for i in range(min(count, len(v)))]
        runs.append((v, None, f"dcase01 all {len(v)} slices as one batch"))  # rows fill the mesh tiles
        return runs, "ToyCar normal_id_01 spectrogram slices shipped with MLPerf Tiny"
    if name == "kws":
        runs = [(kws_mfcc(os.path.join(mdir, "marvin_617de221_0.wav")), 11, "MLPerf runner clip 'marvin' (not a keyword: label Unknown)")]
        runs += [(rng.normal(0, 10, (1, 49, 10, 1)).astype(np.float32), None, f"synthetic seed {seed} #{i}") for i in range(count - 1)]
        return runs, "one real speech clip with numpy MFCCs, the rest synthetic (no Speech Commands set here)"
    if name == "vww":
        return [(rng.uniform(0, 1, (1, 96, 96, 3)).astype(np.float32), None, f"synthetic seed {seed} #{i}") for i in range(count)], \
            "synthetic images in [0, 1] (no COCO person set available here)"
    if name == "sienna":
        z = np.load(os.path.join(mdir, "sienna_mri_slices.npz"), allow_pickle=False)
        x, y, ids = z["x_test"], z["y_test"], z["meta_ids"]
        pick = rng.permutation(len(y))[:count]
        return [(x[i : i + 1], int(y[i]), f"MOTUM {ids[i]}") for i in pick], \
            "MOTUM FLAIR slices through a PREMO re-implementation (0 Non-Tumor, 1 GBM, 2 MET; the clinical set is not public)"
    raise ValueError(name)


MODELS_INT8 = {  # MLCommons Tiny's int8 models (models/NOTICE), run by make model FMT=int8
    "resnet8": "pretrainedResnet_quant.tflite",
    "ad01": "ad01_int8.tflite",
    "kws": "kws_ref_model.tflite",
    "vww": "vww_96_int8.tflite",
}
MODELS = {  # make model's names; bert and lstm are not TFLite models: model_main runs them through bert_run and lstm_run
    "resnet8": "pretrainedResnet.tflite",
    "ad01": "ad01_fp32.tflite",
    "kws": "kws_ref_model_float32.tflite",
    "vww": "vww_96_float.tflite",
    "selu": "selu_cifar10.npz",  # the SELU convnet regression.py --action selu-model trains
    "bert": "bert_tiny/model.safetensors",  # BERT-Tiny (models/fetch_bert_tiny.sh)
    "lstm": "lstm_ecg5000.npz",  # the ECG5000 LSTM regression.py --action lstm-model trains
    "sienna": "sienna_mri.npz",  # SIENNA's brain-MRI classifier (Keras .h5 through sienna_h5_to_npz.py)
}
MLPERF_MODELS = ("resnet8", "ad01", "kws", "vww")
MODEL_DIR = os.path.join(ROOT, "testbenches", "tflite_int8")
ACTIONS = ("model", "tflite")
BERT_DIR = os.path.join(ROOT, "models", "bert_tiny")  # models/fetch_bert_tiny.sh


MODEL_INPUTS = {  # each model's input files beside its .tflite, and how to fetch one that is missing (models/NOTICE: sources and licenses)
    "resnet8": (("data/cifar-10-batches-py/test_batch", "perf_samples_idxs.npy"), "run models/fetch_cifar10.sh"),
    "ad01": (("normal_id_01_00000000_hist_librosa.bin",), "run models/fetch_inputs.sh"),
    "kws": (("marvin_617de221_0.wav",), "run models/fetch_inputs.sh"),
    "vww": ((), ""),
    "selu": (("data/cifar-10-batches-py/test_batch", "perf_samples_idxs.npy"), "run models/fetch_cifar10.sh, and regression.py --action selu-model models/"),
    "bert": (("bert_tiny/vocab.txt", "bert_tiny/config.json"), "run models/fetch_bert_tiny.sh"),
    "lstm": (("ecg5000/ECG5000_TEST.txt",), "run models/fetch_ecg5000.sh, and regression.py --action lstm-model models/"),
    "sienna": (("sienna_mri_slices.npz",), "make the slices with sienna_jobs/followup/sienna_model/premo_slices.py"),
}


def missing_inputs(name, mdir):
    """The files model name needs under mdir that are not there (its .tflite first), and how to supply them."""
    files, how = MODEL_INPUTS[name]
    miss = [f for f in (MODELS[name],) + files if not os.path.isfile(os.path.join(mdir, f))]
    return miss, ("make regression MODEL_DIR=<directory with it>" if MODELS[name] in miss else how)


def model_main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--action", choices=ACTIONS, default="model", help="model: models end to end (this CLI; --models names them: the MLPerf Tiny four, selu, bert, lstm); tflite: the int8 TFLite layers")
    ap.add_argument("--models", default="resnet8,ad01,kws,vww")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--count", type=int, default=1, help="inferences per model on the RTL")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--format", dest="fmt_name", default="fp32", choices=sorted(FORMATS),
                    help="the layer engine's build format for inputs, weights and results (bf16 sums in fp32, each result rounded to bf16); --engine sets is fp32")
    ap.add_argument("--lanes", type=int, default=32)
    ap.add_argument("--tile-size", type=int, default=4, help="mesh tile size T the RTL is built with")
    ap.add_argument("--work", default=os.path.join(ROOT, "testbenches", "results", "models"))
    ap.add_argument("--ref-accuracy", type=int, default=0, help="CIFAR-10 test images for the float reference accuracy")
    ap.add_argument("--no-sim", action="store_true", help="float reference only")
    ap.add_argument("--emulate", action="store_true", help="numpy stand-in for the RTL, to check the lowering")
    ap.add_argument("--engine", choices=("layer", "sets"), default="layer",
                    help="layer: sienna_top's layer contract (sienna_sched) schedules everything; sets: the host drives sienna_top set by set")
    ap.add_argument("--host-gaps", action="store_true", help="host idles a cycle after each load and waits for the credit")
    ap.add_argument("--fault", default=None, help="TEST ONLY, to prove the gate fails: word:MODEL:LAYER:INDEX[:BIT] (flip a hardware output bit), "
                    "shared:... (flip it in the exact model too), top1:MODEL (swap the top two outputs); first inference of MODEL")
    ap.add_argument("--collapse-k", type=int, choices=(0, 1), default=1, help="the mesh's COLLAPSE_K the layer engine builds and the golden follows")
    ap.add_argument("--tier", type=int, choices=(0, 1, 2), default=0, help="the activation lanes' accuracy tier for SELU, sigmoid and tanh layers: 1%%, 5%%, 10%%")
    ap.add_argument("--bert-seq", type=int, default=128, help="bert: tokens per sentence after padding (--count sentences of BERT_TEXTS)")
    ap.add_argument("--lstm-batch", type=int, default=64, help="lstm: heartbeats classified together in the one inference (a seeded draw over the test file)")
    a = ap.parse_args(argv)
    if a.engine == "sets" and a.collapse_k == 0:
        ap.error("--engine sets builds collapse-k 1 (TB_sienna (sets)); use --engine layer")
    global COLLAPSE_K
    COLLAPSE_K = a.collapse_k
    if a.fmt_name == "int8" and (a.emulate or a.engine == "sets" or a.fault):
        ap.error("--format int8 runs on the layer engine without --emulate or --fault")
    if a.fmt_name != "fp32" and (a.emulate or a.engine == "sets"):
        ap.error(f"--format {a.fmt_name}: --engine sets and --emulate build and judge fp32 only; use --engine layer")
    os.makedirs(a.work, exist_ok=True)
    report = os.path.join(a.work, f"model_report_N{a.n}.log")
    js = os.path.join(a.work, f"model_results_N{a.n}.json")
    rep = open(report, "w")

    def log(s):
        print(s, flush=True)
        rep.write(s + "\n")
        rep.flush()

    sim = None
    if not a.no_sim:
        if a.emulate:
            sim = Emulator(a.n, a.lanes, a.work, a.host_gaps)
        elif a.engine == "layer":
            sim = RtlLayer(a.n, a.lanes, a.work, a.fmt_name, a.tile_size)
        else:
            sim = RtlSets(a.n, a.lanes, a.work, a.host_gaps, a.tile_size)
        t0 = time.time()
        sim.build()
        log(f"built {os.path.basename(sim.bin)[:-4] if hasattr(sim, 'bin') else 'emulator'} N={a.n} lanes={a.lanes} for collapse-k {COLLAPSE_K} (each layer checks the mesh's) in {time.time() - t0:.0f} s")
    fault = parse_fault(a.fault)
    if fault:
        log(f"TEST ONLY: --fault {a.fault} (a run without it is unchanged; a fault that is never applied fails the gate)")
    sim_fmt = getattr(sim, "fmt_name", "fp32")
    engine = "emulator" if a.emulate else f"engine {a.engine}"
    results = {}
    models, skipped = a.models.split(","), []
    if a.fmt_name == "int8":  # the int8 models: their own loader, executor and gate (model_int8_run)
        ok = model_int8_run(a, models, sim, log, results, js)
        log(f"\nreport {report}\nresults {js}")
        if not ok:
            sys.exit(1)
        return
    how = ("no bit-exact model: emulator" if isinstance(sim, Emulator) else "bit-exact") + f", {sim_fmt} bound {LAYER_BOUND[sim_fmt]:g}, lane layers tier {a.tier} ({gpnae_model.TIER_TOL[a.tier]:g})"
    tally = {"layers": 0, "bad_layers": 0, "inferences": 0, "bad_inferences": 0, "hw": [], "task": [], "reported": [],
             "runs": {}, "rep_seen": set(), "rep_failed": set()}
    results = {}
    models, skipped = a.models.split(","), []
    for name in list(models):  # a model whose input files are absent is skipped by name, not failed
        miss, supply = missing_inputs(name, a.model_dir)
        if miss:
            log(f"skipped: model {name}: {', '.join(miss)} not in {a.model_dir} ({supply})")
            models.remove(name)
            skipped.append(name)
    if not models:
        log(f"MODEL GATE: SKIPPED (no model has its files in {a.model_dir})")
        return
    for name in models:
        if name in ("bert", "lstm"):  # their own forward passes and gates; the same tally and MODEL GATE
            runs, source = (bert_run if name == "bert" else lstm_run)(a, sim, log, tally)
            results.setdefault(name, {})["runs"] = runs
            results[name]["source"] = source
            json.dump(results, open(js, "w"), indent=1, default=list)
            continue
        model = load_model(os.path.join(a.model_dir, MODELS[name]))
        if name in CIFAR_MODELS and a.ref_accuracy:
            x, y = cifar_test(os.path.join(a.model_dir, "data"))
            hits = sum(int(np.argmax(execute(model, x[i : i + 1])[0]) == y[i]) for i in range(a.ref_accuracy))
            log(f"{name}: float64 reference top-1 on the first {a.ref_accuracy} CIFAR-10 test images: {hits}/{a.ref_accuracy} = {100 * hits / a.ref_accuracy:.1f}%")
            results.setdefault(name, {})["ref_top1"] = [hits, a.ref_accuracy]
        inputs, source = model_inputs(name, a.model_dir, a.count, 7)
        log(f"\n== {name} ({MODELS[name]}), inputs: {source}")
        runs = []
        for ii, (x, label, desc) in enumerate(inputs):
            ref, _ = execute(model, x)
            if sim is None:
                runs.append({"input": desc, "label": label, "ref_top": int(np.argmax(ref))})
                continue
            c0, s0, w0, t0 = sim.cycles, sim.sets, getattr(sim, "words", 0), time.time()
            log(f"  inference on {desc}")
            f_here = fault if fault and fault["model"] == name and ii == 0 else None  # a test-only fault hits the model's first inference
            hw, stats = execute(model, x, sim, log, f_here, tier=a.tier)
            if f_here and f_here["kind"] == "top1":  # TEST ONLY: the hardware's top two outputs swapped
                hw = np.array(hw, np.float32)
                o = np.argsort(hw.ravel())[::-1][:2]
                hw.ravel()[o] = hw.ravel()[o[::-1]]
                f_here["applied"] = True
                log(f"  TEST ONLY fault: top1 swaps hw outputs {o[0]} and {o[1]}")
            cyc, sets, hwords = sim.cycles - c0, sim.sets - s0, getattr(sim, "words", 0) - w0
            macs = sum(s["macs"] for s in stats)
            diff = float(np.max(np.abs(hw.astype(np.float64) - ref)))
            r = {"input": desc, "label": label, "ref_top": int(np.argmax(ref)), "hw_top": int(np.argmax(hw)), "cycles": cyc,
                 "host_words": hwords,
                 "sets": sets, "macs": macs, "max_abs_out_diff": diff, "wall_s": time.time() - t0, "layers": stats,
                 "ref_out": ref.ravel().tolist(), "hw_out": hw.ravel().tolist()[:16]}
            if name == "ad01":  # the anomaly score is the reconstruction error of each slice
                r["score_ref"] = np.mean((x.astype(np.float64) - ref) ** 2, axis=1).tolist()
                r["score_hw"] = np.mean((x.astype(np.float64) - hw) ** 2, axis=1).tolist()
                log(f"  anomaly score (MSE) ref {np.mean(r['score_ref']):.6f} hw {np.mean(r['score_hw']):.6f}")
            r["gate"] = judge(name, desc, sim_fmt, stats, r)
            runs.append(r)
            util = macs / (sets * a.n ** 3) if sets else 0
            log(f"  result: hw top {r['hw_top']} ref top {r['ref_top']} label {label}  max |hw-ref| on outputs {diff:.2e}  "
                f"{cyc} cycles = {cyc / 950e3:.3f} ms @950 MHz (assumed)  {sets} sets  {hwords} host words  {macs} MACs  MAC-slot use {100 * util:.1f}%  wall {r['wall_s']:.0f} s")
            g = r["gate"]
            log(f"  gate: hardware {verdict_word(g, 'hw')} ({len(stats)} layers, {how})  task {verdict_word(g, 'task')} ({g['task_line']})")
            for m in g["hw"] + g["task"] + g["reported"]:
                log(f"    {m}")
            tally_add(tally, name, g, len(stats))
        results.setdefault(name, {})["runs"] = runs
        results[name]["source"] = source
        json.dump(results, open(js, "w"), indent=1, default=list)
    log(f"\nreport {report}\nresults {js}")
    if sim is None:
        log("MODEL GATE: not run (--no-sim: float reference only)")
        return
    ok, extra, notes = gate_verdict(tally, models, fault)
    log("")
    for m in tally["hw"] + tally["task"] + extra + tally["reported"] + notes:
        log(m)
    rep_names = ", ".join(f"{m} {f}" for m, f in sorted(tally["rep_failed"]))
    log(f"MODEL GATE: {'PASS' if ok else 'FAIL'}  {sim_fmt} N={a.n} T={a.tile_size} lanes={a.lanes} tier={a.tier} {engine}: {len(tally['runs'])} of {len(models)} models ran, "
        f"{tally['inferences']} inferences; hardware: {tally['bad_layers']} of {tally['layers']} layers fail ({how}); "
        f"task: {tally['bad_inferences']} of {tally['inferences']} inferences fail; other failures: {len(extra)}; "
        f"reported, not gated: {len(tally['reported'])}{' (' + rep_names + ')' if rep_names else ''}"
        + (f"; skipped (inputs absent): {', '.join(skipped)}" if skipped else ""))
    if not ok:
        sys.exit(1)


def tally_add(tally: dict, name: str, g: dict, layers: int) -> None:
    """One inference's gate into the run's tally (judge's keys: hw, task, reported, bad_layers, rep_key)."""
    tally["layers"] += layers
    tally["bad_layers"] += len(g["bad_layers"])
    tally["inferences"] += 1
    tally["bad_inferences"] += int(bool(g["task"]))
    tally["runs"][name] = tally["runs"].get(name, 0) + 1
    if g.get("rep_key"):
        tally["rep_seen"].add(g["rep_key"])
        if g["reported"]:
            tally["rep_failed"].add(g["rep_key"])
    for k in ("hw", "task", "reported"):
        tally[k] += g[k]


def model_int8_run(a, models, sim, log, results, js) -> bool:
    """The int8 MLPerf Tiny models end to end on sim (make model FMT=int8). Golden: the TFLite interpreter's reference kernels on the same input codes
    (the model on the CPU). Gate per inference: every stage of every layer on the true function (layer_stage_gates) and the end of the pipeline against
    the golden: a classifier's top-1, the autoencoder's anomaly score within SCORE_BOUND; code-level agreement with the interpreter is reported."""
    bad_hw = bad_task = n_inf = n_layers = 0
    ran = []
    for name in models:
        if name not in MODELS_INT8:
            log(f"skipped: model {name}: no int8 form (the MLCommons int8 models are {', '.join(MODELS_INT8)})")
            continue
        path = os.path.join(a.model_dir, MODELS_INT8[name])
        if not os.path.isfile(path):
            log(f"skipped: model {name}: {MODELS_INT8[name]} not in {a.model_dir} (models/NOTICE: MLCommons Tiny)")
            continue
        model = load_int8_graph(path, whole=True)
        inputs, source = model_inputs(name, a.model_dir, a.count, 7)
        log(f"\n== {name} ({MODELS_INT8[name]}, int8), inputs: {source}; input scale {float(model['in_tensor']['scale'][0]):.6g} zero point {int(model['in_tensor']['zp'][0])}")
        runs = []
        for x, label, desc in inputs:
            q = quantize_input(x, model["in_tensor"])  # the autoencoder's 40-slice batch is one inference of 40 rows, as in float; the interpreter takes them one by one
            gold = tflite_run(path, q)
            c0, s0, t0 = (sim.cycles, sim.sets, time.time()) if sim else (0, 0, time.time())
            log(f"  inference on {desc}")
            hw, stats = execute_int8(model, q, sim, log, a.tier)
            cyc, sets = (sim.cycles - c0, sim.sets - s0) if sim else (0, 0)
            bad = [f"{st['tag']} ({g})" for st in stats for g in st["bad"]]
            differ = int(np.sum(hw.ravel() != gold.ravel()))
            r = {"input": desc, "label": label, "cycles": cyc, "sets": sets, "macs": sum(st["macs"] for st in stats), "layers": len(stats), "bad_stages": bad,
                 "differ_from_interpreter": differ, "words": int(hw.size), "wall_s": time.time() - t0}
            if name == "ad01":
                deq = lambda c, tt: (np.asarray(c, np.float64) - int(tt["zp"][0])) * float(tt["scale"][0])
                xin = deq(q, model["in_tensor"])
                sh, sg = float(np.mean((xin - deq(hw, model["out_tensor"])) ** 2)), float(np.mean((xin - deq(gold, model["out_tensor"])) ** 2))
                rel = abs(sh - sg) / sg if sg else 0.0
                task_ok = rel <= SCORE_BOUND["int8"]
                r.update(score_hw=sh, score_golden=sg, score_rel=rel)
                line = f"anomaly score hw {sh:.6f} golden {sg:.6f} |d|/golden {rel:.2e}"
            else:
                ht, gt = int(np.argmax(hw.ravel())), int(np.argmax(gold.ravel()))
                task_ok = ht == gt
                r.update(hw_top=ht, golden_top=gt)
                line = f"top-1 hw {ht} golden {gt} label {label}"
            r["task_ok"], r["hw_ok"] = task_ok, not bad
            log(f"  result: {line}; {differ} of {hw.size} output codes differ from the interpreter (reported); {cyc} cycles = {cyc / 950e3:.3f} ms @950 MHz (assumed)  "
                f"{sets} sets  {r['macs']} MACs  wall {r['wall_s']:.0f} s")
            log(f"  gate: hardware {'PASS' if not bad else 'FAIL ' + ', '.join(bad)} ({len(stats)} layers, every stage on the true function)  task {'PASS' if task_ok else 'FAIL'}")
            bad_hw += int(bool(bad))
            bad_task += int(not task_ok)
            n_inf += 1
            n_layers += len(stats)
            runs.append(r)
        results.setdefault(name, {})["runs"] = runs
        results[name]["source"] = source
        ran.append(name)
        json.dump(results, open(js, "w"), indent=1, default=list)
    ok = n_inf > 0 and not bad_hw and not bad_task
    log(f"\nMODEL GATE: {'PASS' if ok else 'FAIL'}  int8 N={a.n} T={a.tile_size} lanes={a.lanes} tier={a.tier} engine layer: {len(ran)} of {len(models)} models ran ({', '.join(ran)}), "
        f"{n_inf} inferences, {n_layers} layers; hardware: {bad_hw} inferences with a failing stage; task: {bad_task} of {n_inf} fail against the interpreter")
    return ok


def tflite_main(argv=None):
    """Runs testbenches/tflite_int8/'s single-layer int8 models (TFLite importer) through sienna_top's layer contract in int8, each output gated on the true
    function of its exact int32 sum and the layer's real scales; agreement with the interpreter and the bit-exact model is reported, not gated."""
    ap = argparse.ArgumentParser(description=tflite_main.__doc__)
    ap.add_argument("--action", choices=ACTIONS, default="tflite")
    ap.add_argument("--pack", action="store_true", help="run the packed TFLite layers instead (python model_runner.py --action tflite --pack --help)")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--tile-size", type=int, default=4)
    ap.add_argument("--lanes", type=int, default=32)
    ap.add_argument("--models", default=MODEL_DIR, help="<name>.tflite files, each with <name>.npz holding x_test and y_test")
    ap.add_argument("--work", default=os.path.join(ROOT, "testbenches", "results", "int8"))
    ap.add_argument("--collapse-k", type=int, choices=(0, 1), default=1, help="the mesh's COLLAPSE_K the layer engine builds")
    a = ap.parse_args(argv)
    global COLLAPSE_K
    COLLAPSE_K = a.collapse_k
    os.makedirs(a.work, exist_ok=True)
    rep = open(os.path.join(a.work, f"tflite_int8_N{a.n}_T{a.tile_size}.log"), "w")

    def log(s):
        print(s, flush=True)
        rep.write(s + "\n")
        rep.flush()

    paths = sorted(glob.glob(os.path.join(a.models, "*.tflite")))
    if not paths:
        log(f"no .tflite models in {a.models}")
        sys.exit(1)
    sim = RtlLayer(a.n, a.lanes, a.work, "int8", a.tile_size)
    t0 = time.time()
    sim.build()
    log(f"TB_sienna (layer) built in int8, N={a.n} T={a.tile_size} lanes={a.lanes} for collapse-k {COLLAPSE_K} (each layer checks the mesh's), in {time.time() - t0:.0f} s")
    bad, covered, hw_bad, n_interp, n_exact, n_words = 0, False, 0, 0, 0, 0
    for path in paths:
        name = os.path.basename(path)[:-len(".tflite")]
        ref = np.load(path[:-len(".tflite")] + ".npz")
        x, y = ref["x_test"], ref["y_test"].astype(np.int64)
        layer = load_layer(path)
        job, shape = job_of(layer, x, ref, name)
        got, sets, cyc = sim.run_job(job, name)
        r, low, acc = layer_truth(job, got)
        got, low, want = got.reshape(shape), low.reshape(shape), y.reshape(shape)
        per_channel = layer["filter"]["scale"].size > 1
        z_in = int(layer["input"]["zp"][0])
        padded = layer["kind"] == "CONV_2D" and any(record_of_tflite(layer, name).pads)  # a SAME conv with all-zero pads is unpadded
        covered |= padded and per_channel and z_in != 0
        m_rtl, m_low, m_hw = int(np.sum(got != want)), int(np.sum(low != want)), int(np.sum(got != low))
        bad += int(not r.ok)
        hw_bad += int(not r.ok)
        n_interp, n_exact, n_words = n_interp + m_rtl, n_exact + m_hw, n_words + want.size
        log(f"MODEL {name}: {layer['kind']} out {shape} z_in {z_in} {'per-channel' if per_channel else 'per-tensor'} "
            f"{'SAME-padded' if padded else 'unpadded'} clamp {layer['act_range']}: {truth.stage_line(r)}; reported: RTL {m_rtl}/{want.size} "
            f"differ from the interpreter, {m_hw} from the bit-exact model, the bit-exact model {m_low} from the interpreter; {sets} sets, {cyc} cycles")
        for f in r.first:
            log(f"FAIL {name}: output {f[0]} (int32 sum {f[1]}) is {f[2]}, the true value {f[3]:.4f}")
    if not covered:
        log("no SAME-padded per-channel conv with a non-zero input zero point among the models")
        bad += 1
    log(f"TFLITE_INT8: {len(paths)} models, {bad} failing")
    log(f"MODEL GATE: {'PASS' if bad == 0 else 'FAIL'}  int8 N={a.n} T={a.tile_size} lanes={a.lanes} TFLite layers: {len(paths)} models; "
        f"hardware: {hw_bad} of {len(paths)} fail the true function; reported, not gated: {n_interp} of {n_words} codes differ from the "
        f"interpreter, {n_exact} from the bit-exact model"
        f"{'; coverage missing (no SAME-padded per-channel conv with a non-zero zero point)' if not covered else ''}")
    log("RESULT: PASSED" if bad == 0 else "RESULT: FAILED")
    sys.exit(1 if bad else 0)


GROUPS = [["fc8x8_linear", "fc8x4_relu", "fc6x8_relu6"], ["conv3x3_6x6x1x8_linear", "fc16x16_relu"]]


def model_of(path):
    """(pack_jobs model, output shape, interpreter's outputs) of one saved .tflite with its npz."""
    ref = np.load(path[:-len(".tflite")] + ".npz")
    layer = load_layer(path)
    job, shape = job_of(layer, ref["x_test"], ref, os.path.basename(path)[:-len(".tflite")])
    (X, W), = job["terms"]
    return {"W": W, "bias": job["bias"], "act": "linear", "req": job["req"], "inputs": [X]}, shape, ref["y_test"].astype(np.int64)


def layer_truth(job, got):
    """(truth.gate_requantize Result, bit-exact model codes, int32 sums) of a linear int8 job's outputs got: each against the true
    requantize of its exact int32 sum by its channel's real scale (job['req']['ratio']), zero point and clamp."""
    (X, W), req = job["terms"][0], job["req"]
    acc = wrap32(imatmul(np.asarray(X, np.int64), np.asarray(W, np.int64)) + np.asarray(job["bias"], np.int64)[None, :])
    S = np.broadcast_to(np.asarray(req["ratio"], np.float64)[None, :acc.shape[1]], acc.shape)
    r = truth.gate_requantize(acc, S, req["zp"], req["amin"], req["amax"], np.asarray(got, np.int64).reshape(acc.shape))
    return r, requantize(acc, req), acc


def tflite_pack_main(argv=None):
    """Groups of TFLite layers share one packed layer on the layer contract; every model's outputs are gated on the true function, as each alone;
    agreement with the interpreter is reported."""
    ap = argparse.ArgumentParser(description=tflite_pack_main.__doc__)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--tile-size", type=int, default=4)
    ap.add_argument("--lanes", type=int, default=32)
    ap.add_argument("--models", default=os.path.join(ROOT, "testbenches", "tflite_int8_pack"))
    a = ap.parse_args(argv)
    work = os.path.join(ROOT, "testbenches", "results", "int8")
    os.makedirs(work, exist_ok=True)
    rep = open(os.path.join(work, f"tflite_pack_N{a.n}_T{a.tile_size}.log"), "w")
    sim = RtlLayer(a.n, a.lanes, work, "int8", a.tile_size)
    sim.build()
    bad = 0

    def fits(names):  # the group, or its halves until each part packs at this N (three blocks of 8 need N = 32)
        try:
            pack_jobs([model_of(os.path.join(a.models, f"{n}.tflite"))[0] for n in names], a.n, int8=True)
            return [names]
        except ValueError as e:
            if len(names) == 1:  # a model wider than N / 2 cannot pack at this N: reported, not run
                line = f"SKIP {names[0]}: {e}"
                print(line, flush=True)
                rep.write(line + "\n")
                return []
            return fits(names[:len(names) // 2]) + fits(names[len(names) // 2:])

    parts = [part for grp in GROUPS for part in fits(grp)]
    if not parts:
        rep.write(f"TFLITE_PACK: no model packs at N = {a.n}\nRESULT: FAILED\n")
        sys.exit(f"TFLITE_PACK: no model packs at N = {a.n}")
    for g, names in enumerate(parts):
        got = [model_of(os.path.join(a.models, f"{n}.tflite")) for n in names]
        job, recipe = pack_jobs([m for m, _, _ in got], a.n, int8=True)
        Y, sets, cyc = sim.run_job(job, f"tflp{g}")
        for (m, shape, y), outs, n in zip(got, unpack(Y, recipe), names):
            o = np.vstack(outs)
            r = layer_truth({"terms": [(m["inputs"][0], m["W"])], "bias": m["bias"], "req": m["req"]}, o)[0]
            mism = int(np.sum(o.reshape(shape) != y.reshape(shape)))
            bad += int(not r.ok)
            line = (f"PACKED {n} (group {g}, b = {a.n >> job['pack']['shift']}): {truth.stage_line(r)}; reported: {mism}/{y.size} differ "
                    f"from the interpreter; {sets} sets, {cyc} cycles")
            print(line, flush=True)
            rep.write(line + "\n")
    tail = f"TFLITE_PACK: {sum(len(x) for x in parts)} of {sum(len(x) for x in GROUPS)} models in {len(parts)} packed layers at N = {a.n}, {bad} failing"
    print(tail)
    rep.write(tail + "\nRESULT: " + ("PASSED" if bad == 0 else "FAILED") + "\n")
    sys.exit(1 if bad else 0)


BERT_BOUND = {"fp32": 1e-4, "bf16": 5e-2}  # end to end, max|hw-golden|/max|golden| on the hidden states, pooled output and MLM logits: fp32 measured 3.7e-6 (27x margin); bf16 measured 1.7e-2 on the hidden states and 2.9e-2 on the pooled tanh at N = 16 and 64 (1.7x margin)
BERT_TEXTS = (  # masked sentences and the token the float model should put first; the task gate compares the hardware's top-1 with the float reference's
    "the capital of france is [MASK] .",
    "the quick brown fox jumps over the lazy [MASK] .",
    "she plays the [MASK] in an orchestra .",
)


def bert_run(a, sim, log, tally) -> tuple:
    """BERT-Tiny (google/bert_uncased_L-2_H-128_A-2, MODELS['bert'] under --model-dir) as a model of make model: --count masked sentences of BERT_TEXTS,
    --bert-seq tokens each. The golden is the model run on the CPU in float64 (bert_forward with a numpy backend; it agrees with the Hugging Face
    implementation to 1.3e-7). The hardware run puts every matrix product (Q K V, Q K^T per head, P V, the output and FFN layers, the pooler as a tanh
    lane job at --tier, the MLM head on the [MASK] rows) through the RTL and does softmax, LayerNorm, GELU, the embedding lookup and the residual adds
    on the host in float64. Gate per sentence, into the tally: the final hidden states, the pooled output and the MLM logits within BERT_BOUND (hardware),
    and the same top-1 masked token (task); the layer gate's bit-exact comparison is a diagnostic. Returns (runs, source)."""
    d = os.path.join(a.model_dir, "bert_tiny")
    cfg = json.load(open(os.path.join(d, "config.json")))
    w = load_safetensors(os.path.join(d, "model.safetensors"))
    vocab = {t.rstrip("\n"): i for i, t in enumerate(open(os.path.join(d, "vocab.txt"), encoding="utf-8"))}
    words = {i: t for t, i in vocab.items()}
    heads, layers = cfg["num_attention_heads"], cfg["num_hidden_layers"]
    fmt = getattr(sim, "fmt_name", "fp32")
    texts = BERT_TEXTS[: a.count]
    source = f"{len(texts)} masked sentences of {a.bert_seq} tokens (BERT_TEXTS); golden: the model on the CPU in float64"
    log(f"\n== bert (bert_tiny: {layers} layers, d = {cfg['hidden_size']}, {heads} heads, FFN {cfg['intermediate_size']}, vocab {cfg['vocab_size']}), inputs: {source}")
    log("  hardware run: every matrix product and the pooler's tanh on the RTL; embeddings, softmax, LayerNorm, GELU and residual adds on the host")
    bound, lane_tol = BERT_BOUND[fmt], gpnae_model.TIER_TOL[a.tier]
    ref_run = lambda job, tag: (job_reference(job)[0] if job["act"] == "linear" else _true_act(job_reference(job)[0], job["act"])).astype(np.float32)
    runs = []
    for si, text in enumerate(texts):
        ids, mask = bert_tokens(text, vocab, a.bert_seq)
        ref = bert_forward(w, ids, mask, ref_run, heads, vocab["[MASK]"], a.tier)
        ref_top = [int(np.argmax(r)) for r in ref["logits"]]
        desc = f"sentence {si}: {text!r} ({int(mask.sum())} tokens)"
        log(f"  inference on {desc}; CPU golden: [MASK] -> {', '.join(words[t] for t in ref_top)}")
        if sim is None:
            runs.append({"input": desc, "ref_top": ref_top})
            continue
        stats = []

        def run(job, tag):
            y, st = run_checked(job, sim, f"s{si}.{tag}")
            stats.append(dict(st, act=job["act"], tier=job.get("tier", 0)))
            rec = st["exact"]
            log(f"    {tag:<12} {str(tuple(job['shape'])):<14} K {job['terms'][0][1].shape[0]:5d} {job['act']:<7} sets {st['sets']:5d}  cycles {st['cycles']:7d}  "
                f"MACs {st['macs']:9d}  job err {st['err']:.2e}" + ("" if rec is None else f"  diag: {rec['differ']}/{rec['words']} words off the bit-exact model"))
            return y

        c0, s0, t0 = sim.cycles, sim.sets, time.time()
        hw = bert_forward(w, ids, mask, run, heads, vocab["[MASK]"], a.tier)
        cyc, sets = sim.cycles - c0, sim.sets - s0
        macs = sum(st["macs"] for st in stats)
        hw_top = [int(np.argmax(r)) for r in hw["logits"]]
        rel = lambda k: float(np.max(np.abs(hw[k].astype(np.float64) - ref[k]))) / (float(np.max(np.abs(ref[k]))) or 1.0)
        dh, dp, dl = rel("hidden"), rel("pooled"), rel("logits")
        g = {"hw": [], "task": [], "reported": [], "bad_layers": [], "rep_key": None, "task_line": f"[MASK] -> {', '.join(words[t] for t in hw_top)}, golden {', '.join(words[t] for t in ref_top)}"}
        for what, v, b_ in (("hidden states", dh, bound), ("pooled output (tanh lane)", dp, max(bound, lane_tol)), ("MLM logits", dl, bound)):
            if not v <= b_:
                g["hw"].append(f"FAIL hardware bert [{desc}]: {what} max|hw-golden|/max|golden| {v:.2e} above {b_:g}")
                g["bad_layers"].append(what)
        if hw_top != ref_top:
            g["task"].append(f"FAIL task bert [{desc}]: {g['task_line']}")
        part = lambda f: sum(st["cycles"] for st in stats if f(st["tag"]))
        enc = part(lambda t: ".L" in t)
        r = {"input": desc, "ref_top": ref_top, "hw_top": hw_top, "cycles": cyc, "encoder_cycles": enc, "sets": sets, "macs": macs, "layers": stats, "wall_s": time.time() - t0,
             "hidden_err": dh, "pooled_err": dp, "logits_err": dl, "gate": g}
        log(f"  result: [MASK] -> {', '.join(words[t] for t in hw_top)} (golden {', '.join(words[t] for t in ref_top)}); end to end max|hw-golden|/max|golden|: hidden states {dh:.2e}, "
            f"pooled {dp:.2e} (tanh lane, tier {a.tier}), MLM logits {dl:.2e}  {cyc} cycles = {cyc / 950e3:.3f} ms @950 MHz (assumed), the encoder's {layers} layers {enc} of them  "
            f"{sets} sets  {macs} MACs  wall {r['wall_s']:.0f} s")
        log(f"  gate: hardware {'PASS' if not g['hw'] else 'FAIL'} ({len(stats)} GEMM jobs; outputs against the CPU golden, {fmt} bound {bound:g}, pooled {max(bound, lane_tol):g})  task {'PASS' if not g['task'] else 'FAIL'} ({g['task_line']})")
        for m in g["hw"] + g["task"]:
            log(f"    {m}")
        tally_add(tally, "bert", g, len(stats))
        runs.append(r)
    return runs, source


def model_pack_run(sim, model_dir: str, fmt: str, log, models: str = "resnet8,ad01,kws,vww", N: int = None) -> int:
    """Layers of different models in one packed set (sienna-packing case b) on sim, with the activations a real inference gives them: every layer of the
    models is lowered on its first input, those that fit a block (packable) are first-fit grouped into sets of N / b blocks, run packed and each alone.
    Golden: the layer on the CPU in float64 (job_reference); the packed words must also equal the lone run's. Logs each model's packable share of its
    multiply-accumulates and per set the cycles packed against the sum alone. Returns the number of failures (0 passes). With sim None, lists what packs."""
    N = N or sim.N
    log(f"MODEL PACKING: layers of {models} that fit a block at N = {N} (depth and width <= N / 2 = {N // 2}, one pass), {fmt}")
    cands = []
    for name in models.split(","):
        miss, supply = missing_inputs(name, model_dir)
        if miss:
            log(f"  skipped: model {name}: {', '.join(miss)} not in {model_dir} ({supply})")
            continue
        model = load_tflite(os.path.join(model_dir, MODELS[name]))
        (x, _, desc), = model_inputs(name, model_dir, 1, 7)[0][:1]
        jobs = []
        execute(model, x, jobs=jobs)
        total = sum(macs_of(j) for _, _, j in jobs)
        fit = [(li, kind, j, packable(j, N)) for li, kind, j in jobs if packable(j, N)]
        share = sum(macs_of(j) for _, _, j, _ in fit) / total if total else 0
        log(f"  {name} on {desc}: {len(fit)} of {len(jobs)} layers pack, {100 * share:.1f}% of its {total} MACs: "
            + ", ".join(f"L{li:02d} {kind} {j['terms'][0][0].shape[0]}x{j['terms'][0][1].shape[0]}x{j['terms'][0][1].shape[1]} {j['act']} b={b}" for li, kind, j, b in fit))
        cands += [(name, li, j, b) for li, kind, j, b in fit]
    if not cands:
        log(f"MODEL PACKING: nothing packs at N = {N}")
        return 0
    groups = []  # first fit, widest blocks first: a group takes N / b jobs of block <= b
    for c in sorted(cands, key=lambda c: -c[3]):
        for g in groups:
            if len(g) < N // g[0][3]:
                g.append(c)
                break
        else:
            groups.append([c])
    log(f"  {len(cands)} packable layers in {len(groups)} packed sets")
    if sim is None:
        log("MODEL PACKING: not run (no simulator)")
        return 0
    bound = LAYER_BOUND[fmt]
    fails, tot_p, tot_a = [], 0, 0
    for gi, g in enumerate(groups):
        ms = [{"W": j["terms"][0][1], "bias": j["bias"], "act": j["act"], "inputs": [j["terms"][0][0]]} for _, _, j, _ in g]
        job, recipe = pack_jobs(ms, N, int8=False)
        b = N >> job["pack"]["shift"]
        Y, st = run_checked(job, sim, f"mp{gi}")
        cyc_p = st["cycles"]
        tot_p += cyc_p
        names = ", ".join(f"{n}.L{li:02d}" for n, li, _, _ in g)
        same = len({n for n, _, _, _ in g}) < len(g)
        log(f"== set {gi}: {names}; b = {b}, {len(g)} of {N // b} blocks, {job['shape'][0]} rows: {st['sets']} sets, {cyc_p} cycles packed"
            + (" (layers of one model side by side: two of its inferences in flight, not one)" if same else ""))
        cyc_a = 0
        for (name, li, j, _), outs in zip(g, unpack(Y, recipe)):
            yp = np.vstack(outs)
            ya, sa = run_checked(j, sim, f"mp{gi}.{name}.L{li:02d}")
            cyc_a += sa["cycles"]
            ref = job_reference(dict(j, terms=[(op_round(X, fmt), op_round(W, fmt)) for X, W in j["terms"]], bias=None if j["bias"] is None else op_round(j["bias"], fmt)))[1]
            err = float(np.max(np.abs(yp.astype(np.float64) - ref))) / (float(np.max(np.abs(ref))) or 1.0)
            diff = int(np.sum(fmt_bits(yp, fmt) != fmt_bits(ya, fmt)))
            if not err <= bound:
                fails.append(f"FAIL output set {gi} {name} L{li:02d}: packed output max|hw-golden|/max|golden| {err:.2e} above {bound:g}")
            if diff:
                fails.append(f"FAIL interference set {gi} {name} L{li:02d}: {diff} of {yp.size} packed words differ from the layer run alone")
            log(f"    {name} L{li:02d} {str(tuple(j['shape'])):<20} alone {sa['sets']:5d} sets {sa['cycles']:7d} cycles; packed block vs CPU golden {err:.2e}, {diff} words differ from alone")
        tot_a += cyc_a
        log(f"  set {gi}: {cyc_a} cycles alone (sum) vs {cyc_p} packed: {cyc_a / cyc_p:.2f}x")
    for m in fails:
        log(m)
    log(f"MODEL PACKING: {'PASS' if not fails else 'FAIL'}  {fmt} N={N}: {len(cands)} layers in {len(groups)} packed sets, {tot_a} cycles alone vs {tot_p} packed ({tot_a / tot_p:.2f}x); "
        f"{len(fails)} failures (outputs against the CPU golden, bound {bound:g}; packed = alone word for word)")
    return len(fails)


def model_pack_main(argv=None):
    """make pack's real-layer part on its own: model_pack_run on a fresh layer-engine build (python model_runner.py --action model --pack)."""
    ap = argparse.ArgumentParser(description=model_pack_main.__doc__)
    ap.add_argument("--action", choices=ACTIONS, default="model")
    ap.add_argument("--pack", action="store_true")
    ap.add_argument("--models", default="resnet8,ad01,kws,vww")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--tile-size", type=int, default=4)
    ap.add_argument("--lanes", type=int, default=32)
    ap.add_argument("--format", dest="fmt_name", default="fp32", choices=("fp32", "bf16"))
    ap.add_argument("--work", default=os.path.join(ROOT, "testbenches", "results", "models"))
    ap.add_argument("--no-sim", action="store_true", help="only list what packs at this N")
    a = ap.parse_args(argv)
    os.makedirs(a.work, exist_ok=True)
    rep = open(os.path.join(a.work, f"model_pack_N{a.n}_T{a.tile_size}_{a.fmt_name}.log"), "w")

    def log(s):
        print(s, flush=True)
        rep.write(s + "\n")
        rep.flush()

    sim = None
    if not a.no_sim:
        sim = RtlLayer(a.n, a.lanes, a.work, a.fmt_name, a.tile_size)
        sim.build()
    if model_pack_run(sim, a.model_dir, a.fmt_name, log, a.models, a.n):
        sys.exit(1)

def lstm_run(a, sim, log, tally) -> tuple:
    """The ECG5000 LSTM classifier (MODELS['lstm'] under --model-dir, trained by regression.py --action lstm-model) as a model of make model: one
    inference of --lstm-batch heartbeats (a seeded draw over the test file). Per time step the gates' sigmoid and the candidate's tanh are lane jobs on
    [x_t, h_{t-1}], the cell state's tanh a scaled-identity lane job, the classifier a linear job; the Hadamard products and cell update run on the host
    in float64. Golden: the same model on the CPU in float64. Gate, into the tally: every job within its tier's bound (hardware), and the same top-1
    class as the golden for every heartbeat whose golden top two logits the format's bound can tell apart (task) at tier 0; at tiers 1 and 2 the
    disagreements are reported. Returns (runs, source)."""
    w = load_lstm_npz(os.path.join(a.model_dir, MODELS["lstm"]))
    X, y = ecg5000(os.path.join(a.model_dir, "ecg5000", "ECG5000_TEST.txt"))
    idx = np.random.RandomState(7).choice(len(X), a.lstm_batch, replace=False)
    X, y = X[idx], y[idx]
    u, T = w["lstm_U"].shape[0], X.shape[1]
    fmt = getattr(sim, "fmt_name", "fp32")
    source = f"{a.lstm_batch} ECG5000 test heartbeats (seed 7) as one inference; golden: the model on the CPU in float64"
    log(f"\n== lstm (lstm_ecg5000: {u} units over {T} steps, {w['fc_w'].shape[1]} classes, trained test top-1 {100 * float(w['meta_test_top1']):.1f}%), inputs: {source}")
    log("  hardware run: the gates (sigmoid), candidate (tanh) and cell tanh on the lanes behind the mesh each step, the classifier as a linear job; Hadamard products and the cell update on the host")
    ref_run = lambda job, tag: (job_reference(job)[0] if job["act"] == "linear" else _true_act(job_reference(job)[0], job["act"])).astype(np.float32)
    ref = lstm_forward(w, X, ref_run, a.tier)
    ref_top = np.argmax(ref["logits"], axis=1)
    desc = f"{a.lstm_batch} heartbeats"
    log(f"  inference on {desc}; CPU golden: top-1 right on {int(np.sum(ref_top == y))} of {a.lstm_batch}")
    if sim is None:
        return [{"input": desc, "ref_right": int(np.sum(ref_top == y))}], source
    stats, g = [], {"hw": [], "task": [], "reported": [], "bad_layers": [], "rep_key": None, "task_line": ""}

    def run(job, tag):
        yv, st = run_checked(job, sim, tag)
        st = dict(st, act=job["act"])
        stats.append(st)
        b_ = layer_bound(fmt, job["act"], job.get("tier", 0))
        if not st["err"] <= b_:
            g["hw"].append(f"FAIL hardware lstm [{desc}] {tag}: max|hw-ref|/max|ref| {st['err']:.2e} above {b_:g}")
            g["bad_layers"].append(tag)
        if tag.startswith("t000.") or tag == "fc":  # the first step's three jobs and the classifier in full; the rest summed below
            rec = st["exact"]
            log(f"    {tag:<10} {str(tuple(job['shape'])):<10} K {job['terms'][0][1].shape[0]:3d} {job['act']:<7} sets {st['sets']:4d}  cycles {st['cycles']:6d}  "
                f"MACs {st['macs']:8d}  job err {st['err']:.2e}  diag: {rec['differ']}/{rec['words']} words off the bit-exact model")
        return yv

    c0, s0, t0 = sim.cycles, sim.sets, time.time()
    hw = lstm_forward(w, X, run, a.tier)
    cyc, sets = sim.cycles - c0, sim.sets - s0
    hw_top = np.argmax(hw["logits"], axis=1)
    agree = int(np.sum(hw_top == ref_top))
    kinds = {}
    for st in stats:
        k = st["tag"].split(".")[-1] if "." in st["tag"] else st["tag"]
        dd = kinds.setdefault(k, [0, 0, 0.0])
        dd[0] += st["cycles"]; dd[1] += 1; dd[2] = max(dd[2], st["err"])
    for k, (cy, n, e) in kinds.items():
        log(f"    {k:<6} {n:4d} jobs {cy:8d} cycles  worst job err {e:.2e}")
    dl = float(np.max(np.abs(hw["logits"].astype(np.float64) - ref["logits"]))) / (float(np.max(np.abs(ref["logits"]))) or 1.0)
    dh = float(np.max(np.abs(hw["h"] - ref["h"]))) / (float(np.max(np.abs(ref["h"]))) or 1.0)
    macs = sum(st["macs"] for st in stats)
    diff = np.flatnonzero(hw_top != ref_top)
    tie = tie_within_bound(ref["logits"], fmt)
    for i in diff:
        s_ = np.sort(ref["logits"][i].astype(np.float64))
        log(f"    heartbeat {i}: hardware class {hw_top[i]}, golden {ref_top[i]} (label {y[i]}); the golden's top two logits differ by {s_[-1] - s_[-2]:.4f}"
            f" = {(s_[-1] - s_[-2]) / float(np.max(np.abs(ref['logits']))):.4f} of max |logit|" + (" (a tie within the format's bound)" if tie[i] else ""))
    gated = [i for i in diff if not tie[i]]
    g["task_line"] = f"top-1 agrees with the golden on {agree} of {a.lstm_batch} heartbeats (right on {int(np.sum(hw_top == y))}, golden {int(np.sum(ref_top == y))})"
    if a.tier == 0 and gated:
        g["task"].append(f"FAIL task lstm [{desc}]: top-1 differs from the CPU golden on {len(gated)} heartbeats beyond a tie within the {fmt} bound")
    elif diff.size:
        g["reported"].append(f"lstm [{desc}]: top-1 differs from the golden on {diff.size} heartbeats" + (f" (reported, not gated: the lanes ran at tier {a.tier})" if a.tier else f" (reported, not gated: each a tie within the {fmt} bound)"))
    r = {"input": desc, "cycles": cyc, "sets": sets, "macs": macs, "layers": stats, "agree": agree, "hw_right": int(np.sum(hw_top == y)), "ref_right": int(np.sum(ref_top == y)),
         "hidden_err": dh, "logits_err": dl, "wall_s": time.time() - t0, "gate": g}
    log(f"  result: {g['task_line']}; final hidden state max|hw-golden|/max|golden| {dh:.2e}, logits {dl:.2e}  {cyc} cycles = {cyc / 950e3:.3f} ms @950 MHz (assumed) "
        f"= {cyc / a.lstm_batch / 950:.2f} us per heartbeat  {sets} sets  {macs} MACs  wall {r['wall_s']:.0f} s")
    log(f"  gate: hardware {'PASS' if not g['hw'] else 'FAIL'} ({len(stats)} jobs, each within its tier's bound)  task {'PASS' if not g['task'] else 'FAIL'} ({g['task_line']})")
    for m in g["hw"] + g["task"] + g["reported"]:
        log(f"    {m}")
    tally_add(tally, "lstm", g, len(stats))
    return [r], source


def main():
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--action", choices=ACTIONS, default="model")
    pre.add_argument("--pack", action="store_true")
    a, rest = pre.parse_known_args()
    if a.action == "model":
        (model_pack_main if a.pack else model_main)(rest)
    else:
        (tflite_pack_main if a.pack else tflite_main)(rest)


if __name__ == "__main__":
    main()
