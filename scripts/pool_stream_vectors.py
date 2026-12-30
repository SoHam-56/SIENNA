#!/usr/bin/env python3
"""Vectors for TB_pool_stream (C14b): a random image and, per lane, the windows it owns in rank order with their max.

The reference is sienna_top's pooling rule generalised to any stride: a fold from the format's lowest value over the window's positions in
raster order with a strict greater (positions outside the image hold the lowest value), as regression.py's _maxpool_bits. A window's
owner is the lane holding its last in-image element; a lane emits its windows in completion order (pool_stream's rank_of): block lanes
(a lane of whole rows) in raster order; row lanes (a lane a part of a row) the windows whose first column is in the lane, then those whose
first column is in an earlier lane, each by column, then window row.

usage: pool_stream_vectors.py OUTDIR FMT N LANES IN_COLS PH PW SR SC PAD SEED [SETS]
writes OUTDIR/img.mem (N^2 words a set, row-major), OUTDIR/exp.mem (each lane's windows, lane after lane, set after set), OUTDIR/cnt.mem
(windows per lane). Every set has its own image, so a window folded or emitted with another set's word differs.
"""
import os
import random
import struct
import sys


def fmt_info(fmt):
    if fmt == "int8":
        return 8, 0x80
    if fmt == "bf16":
        return 16, 0xFF80
    return 32, 0xFF800000


def greater(a, b, fmt):
    """fmt_pkg::fmt_greater_than on raw bits."""
    w, _ = fmt_info(fmt)
    if fmt == "int8":
        sa = a - 256 if a & 0x80 else a
        sb = b - 256 if b & 0x80 else b
        return sa > sb
    m = (1 << (w - 1)) - 1
    if (a & m) == 0 and (b & m) == 0:
        return False
    sa, sb = a >> (w - 1), b >> (w - 1)
    if sa != sb:
        return sa == 0
    if sa == 0:
        return (a & m) > (b & m)
    return (a & m) < (b & m)


def rand_word(rng, fmt):
    w, _ = fmt_info(fmt)
    if fmt == "int8":
        return rng.randrange(256)
    # floats: small value set so ties (equal values, +0 and -0) happen often
    pick = rng.random()
    if pick < 0.15:
        return 0
    if pick < 0.30:
        return 1 << (w - 1)  # -0
    v = rng.choice([-3.0, -1.5, -1.0, -0.25, 0.5, 1.0, 1.25, 2.0, 7.0])
    b = struct.unpack("<I", struct.pack("<f", v))[0]
    return b >> 16 if fmt == "bf16" else b


def one_set(rng, fmt, N, L, IN_C, PH, PW, SR, SC, PAD):
    """A random image and each lane's windows in rank order."""
    _, lowest = fmt_info(fmt)
    IN_R = N * N // IN_C
    PER = N * N // L
    OR = (IN_R + 2 * PAD - PH) // SR + 1
    OC = (IN_C + 2 * PAD - PW) // SC + 1
    img = [rand_word(rng, fmt) for _ in range(N * N)]
    lanes = [[] for _ in range(L)]
    for orr in range(OR):
        for oc in range(OC):
            run = lowest
            last = first = None
            for pr in range(PH):
                for pc in range(PW):
                    r, c = orr * SR - PAD + pr, oc * SC - PAD + pc
                    if 0 <= r < IN_R and 0 <= c < IN_C:
                        v = img[r * IN_C + c]
                        last = r * IN_C + c
                        if first is None or c < first % IN_C:
                            first = r * IN_C + c
                    else:
                        v = lowest
                    if greater(v, run, fmt):
                        run = v
            ln = last // PER
            # the window's first column in its last row: in an earlier lane, it is a head
            head = PER <= IN_C and ((last // IN_C) * IN_C + first % IN_C) // PER < ln
            lanes[ln].append(((orr, oc) if PER > IN_C else (head, oc, orr), run))
    lanes = [[v for _, v in sorted(ln, key=lambda t: t[0])] for ln in lanes]
    return img, lanes


def main(argv):
    out, fmt = argv[0], argv[1]
    geom = [int(a) for a in argv[2:10]]
    rng = random.Random(int(argv[10]))
    sets = [one_set(rng, fmt, *geom) for _ in range(int(argv[11]) if len(argv) > 11 else 1)]
    os.makedirs(out, exist_ok=True)
    hw = fmt_info(fmt)[0] // 4
    with open(os.path.join(out, "img.mem"), "w") as f:
        f.write("\n".join(f"{v:0{hw}x}" for img, _ in sets for v in img) + "\n")
    with open(os.path.join(out, "exp.mem"), "w") as f:
        f.write("\n".join(f"{v:0{hw}x}" for _, lanes in sets for ln in lanes for v in ln) + "\n")
    lanes = sets[0][1]
    with open(os.path.join(out, "cnt.mem"), "w") as f:
        f.write("\n".join(f"{len(ln):08x}" for ln in lanes) + "\n")
    print(f"windows {sum(map(len, lanes))}, lanes owning some {sum(1 for ln in lanes if ln)}, most a lane {max(len(ln) for ln in lanes)}")


if __name__ == "__main__":
    main(sys.argv[1:])
