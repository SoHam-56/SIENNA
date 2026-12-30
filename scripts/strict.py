"""Strict checks of the pipeline's stages against exact mathematics, on the words the RTL held (TB_sienna's truth dump) and the operands the host sent.

Nothing here uses the project's models (mesh_model, gpnae_model, fpu, truth): words are decoded from their definition, sums are exact (math.fsum over
float64 products, which hold an fp32 or bf16 product without error; Python integers in int8), functions come from Python's decimal at 100 digits.
Limits: a float sum of n products (n + 8) 2^-24 of its terms' magnitudes; an int8 sum exact; a rounding half a unit; an activation its tier's
tolerance (int8: or one output step); a maximum and a dropout exact. `end to end` goes from the operands to the pooled word in one step.
"""
import math
from decimal import Decimal, getcontext

import numpy as np

getcontext().prec = 100  # tanh and e^x - 1 lose up to 38 digits to cancellation at the formats' smallest normal
ALPHA, LAMBDA = Decimal("1.6732632423543772848170429916717"), Decimal("1.0507009873554804934193349852946")
SLOPE = {"selu": 1.7581, "sigmoid": 0.25, "tanh": 1.0, "relu": 1.0, "linear": 1.0}  # the steepest slope: what an input error grows by, at most
TINY = 2.0 ** -126  # the formats' smallest normal
_memo = {}


def value(fmt, w):
    """fp32 or bf16 words as float64, subnormals zero (the formats' rule here); an infinity or NaN as itself."""
    w = np.asarray(w, dtype=np.int64)
    m = {"fp32": 23, "bf16": 7}[fmt]
    s, e, f = (w >> (m + 8)) & 1, (w >> m) & 255, w & ((1 << m) - 1)
    v = np.where(e == 0, 0.0, np.ldexp(1.0 + f / (1 << m), e - 127))
    v = np.where(e == 255, np.where(f == 0, np.inf, np.nan), v)
    return np.where(s == 1, -v, v)


def s8(w):
    w = np.asarray(w, dtype=np.int64) & 255
    return np.where(w > 127, w - 256, w)


def s32(w):
    w = np.asarray(w, dtype=np.int64) & 0xFFFFFFFF
    return np.where(w >> 31, w - (1 << 32), w)


def true_fn(func, x):
    """func at the float x, to at least 60 digits, then as float64."""
    k = (func, float(x))
    if k not in _memo:
        v = Decimal(k[1])  # exact
        if func == "linear" or func == "relu":
            y = v if func == "linear" else max(v, Decimal(0))
        elif func == "selu" and v > 0:
            y = LAMBDA * v
        else:
            e = min(max(v, Decimal(-1000)), Decimal(1000)).exp()  # past +-1000 each function is at its limit, far inside a float64
            y = (e * e - 1) / (e * e + 1) if func == "tanh" else e / (1 + e) if func == "sigmoid" else LAMBDA * ALPHA * (e - 1)
        _memo[k] = float(y)
    return _memo[k]


class Strict:
    def __init__(self, fmt):
        self.fmt, self.stat = fmt, {}

    def note(self, stage, err, limit, at):
        """err and limit in one unit, elementwise; an error that is not a number fails."""
        err, limit = np.broadcast_arrays(np.asarray(err, np.float64), np.asarray(limit, np.float64))
        err, limit = err.ravel(), limit.ravel()
        bad = ~(err <= limit)
        with np.errstate(all="ignore"):
            r = np.where(err == 0, 0.0, err / limit)
        s = self.stat.setdefault(stage, [0, 0.0, 0, ""])
        s[0] += err.size
        s[1] = max(s[1], float(np.nanmax(r))) if err.size else s[1]
        if bad.any() and not s[2]:
            i = int(np.flatnonzero(bad)[0])
            s[3] = f"{at} element {i}: off by {err[i]:.4g}, limit {limit[i]:.4g}"
        s[2] += int(bad.sum())

    def mesh(self, at, passes, bias, pre):
        """The set's sums against the exact A B summed over its passes, plus the bias; returns (exact sums, the limit each is held to)."""
        n = passes[0][0].shape[0]
        if self.fmt == "int8":
            t = sum(s8(a) @ s8(b) for a, b in passes) + (s32(bias)[None, :] if bias is not None else 0)
            t = s32(t).ravel()
            self.note("1 matrix sum + bias", np.abs(s32(pre) - t), 0, at)
            return t.astype(np.float64), np.zeros(n * n)
        ops = [(value(self.fmt, a), value(self.fmt, b)) for a, b in passes]
        bv = value("fp32", bias) if bias is not None else np.zeros(n)
        t, mag = np.empty((n, n)), np.empty((n, n))
        for r in range(n):
            for c in range(n):
                terms = np.concatenate([a[r] * b[:, c] for a, b in ops] + [bv[c:c + 1]])
                t[r, c], mag[r, c] = math.fsum(terms), math.fsum(np.abs(terms))
        lim = ((n * len(ops) + 8) * 2.0 ** -24 * mag + (n * len(ops) + 8) * TINY).ravel()
        self.note("1 matrix sum + bias", np.abs(value("fp32", pre) - t.ravel()), lim, at)
        return t.ravel(), lim

    def narrow(self, at, pre, post):
        v = value("fp32", pre)
        self.note("2 bf16 rounding", np.abs(value("bf16", post) - v), np.abs(v) * 2.0 ** -8 + TINY, at)

    def scale(self, at, pre, mult, shift, zp, lo, hi, out):
        """int8: the word is the nearest code to sum * mult / 2^shift + zp, held to the clamp."""
        t = [min(max(int(a) * int(m) / (1 << int(s)) + int(z), int(l)), int(h)) for a, m, s, z, l, h in zip(s32(pre), mult, shift, zp, lo, hi)]
        self.note("2 int8 scaling", np.abs(s8(out) - np.array(t)), 0.5, at)

    def add(self, at, q1, q2, w, out):
        t = [min(max(((int(a) - w["zp1"]) * w["m1"] + (int(b) - w["zp2"]) * w["m2"]) / (1 << w["shift"]) + w["zpo"], w["amin"]), w["amax"])
             for a, b in zip(s8(q1), s8(q2))]
        self.note("3 residual add", np.abs(s8(out) - np.array(t)), 0.5, at)

    def act(self, at, func, x, out, tol, quant=None):
        """quant (int8): the real input scale, its zero point, the output scale and its zero point."""
        name = f"4 activation {func}"
        if self.fmt == "int8":
            if func in ("relu", "linear"):  # the clamp made the ReLU: the word passes unchanged
                return self.note(name, np.abs(s8(out) - s8(x)), 0, at)
            si, zi, so, zo = quant
            t = np.array([min(max(true_fn(func, si * (int(q) - zi)) / so, -128 - zo), 127 - zo) for q in s8(x)])
            return self.note(name, np.abs(s8(out) - zo - t), np.maximum(1.0, tol * np.abs(t)), at)
        t = np.array([true_fn(func, v) for v in value(self.fmt, x)])
        self.note(name, np.abs(value(self.fmt, out) - t), 0.0 if func in ("relu", "linear") else tol * np.abs(t) + TINY, at)

    def windows(self, x, geom, fill):
        """Each window's maximum over its in-image elements, in raster order; fill where it has none."""
        ph, pw, sr, sc, pad = geom
        h, w = x.shape
        return np.array([max([x[r, c] for r in range(max(i * sr - pad, 0), min(i * sr - pad + ph, h)) for c in range(max(j * sc - pad, 0), min(j * sc - pad + pw, w))],
                             default=fill) for i in range((h + 2 * pad - ph) // sr + 1) for j in range((w + 2 * pad - pw) // sc + 1)], dtype=np.float64)

    def pool(self, at, bank, out, geom):
        v, o = (s8(bank), s8(out)) if self.fmt == "int8" else (value(self.fmt, bank), value(self.fmt, out))
        n = math.isqrt(v.size)
        t = self.windows(v.reshape(n, n), geom, -128 if self.fmt == "int8" else -np.inf)
        self.note("5 pooling", np.where(o == t, 0.0, np.abs(o - t)), 0, at)

    def drop(self, at, x, keep, out, training, zp):
        """A kept word is x / (1 - p), here 2 x (int8: x, the factor is in the next layer's scale); a dropped one is zero (int8: the zero point)."""
        keep = np.asarray(keep, bool) if training else np.ones(len(x), bool)
        if self.fmt == "int8":
            t, o = np.where(keep, s8(x), zp), s8(out)
        else:
            t, o = np.where(keep, value(self.fmt, x) * (2.0 if training else 1.0), 0.0), value(self.fmt, out)
        self.note("6 dropout", np.where(o == t, 0.0, np.abs(o - t)), 0, at)

    def end(self, at, t, lim, func_of, tol, out, geom, quant_of=None, ratio=None, clamp=None):
        """From the exact sums t to the pooled word: true function, true maximum. The limit is the activation's, plus what the sums' own limits and
        the rounding of the lane's input may grow to at the function's steepest slope. int8: ratio is each element's scale mult / 2^shift."""
        n = math.isqrt(t.size)
        y, b = np.empty(t.size), np.empty(t.size)
        for i in range(t.size):
            f = func_of[i]
            if self.fmt == "int8":
                si, zi, so, zo = quant_of[i]
                q = min(max(t[i] * ratio[i] + zi, clamp[i][0]), clamp[i][1])
                if f in ("relu", "linear"):
                    y[i], b[i] = q, 0.5
                else:
                    v = min(max(true_fn(f, si * (q - zi)) / so, -128 - zo), 127 - zo)
                    y[i], b[i] = v + zo, max(1.0, tol * abs(v)) + SLOPE[f] * 0.5 * si / so + (tol * SLOPE[f] * 0.5 * si / so)
            else:
                e = lim[i] + (abs(t[i]) * 2.0 ** -8 * (1 + 2.0 ** -8) if self.fmt == "bf16" else 0.0)
                y[i] = true_fn(f, t[i])
                b[i] = SLOPE[f] * e * (1 + tol) + (0.0 if f in ("relu", "linear") else tol * abs(y[i])) + TINY
        g = self.windows(y.reshape(n, n), geom, -128 if self.fmt == "int8" else -np.inf)
        w = self.windows(b.reshape(n, n), geom, 0.0)
        o = s8(out).astype(np.float64) if self.fmt == "int8" else value(self.fmt, out)
        self.note("7 end to end: operands to pooled word", np.where(o == g, 0.0, np.abs(o - g)), w, at)

    def report(self):
        """(lines, misses)"""
        rows = [f"{k:40s} {n:8d} values  worst {100 * r:6.2f}% of the limit  over it {m}" + (f"  first: {w}" if m else "") for k, (n, r, m, w) in sorted(self.stat.items())]
        return rows, [r for r, s in zip(rows, (self.stat[k] for k in sorted(self.stat))) if s[2]]
