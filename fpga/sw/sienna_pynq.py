"""SIENNA on PYNQ: the ARM side of the AXI wrapper (fpga/rtl/sienna_axi_core.sv), the notebook's driver.

It runs a layer job exactly as SIENNA's own flows do (scripts/model_runner.py: format_layer lowers it into the layer contract's
configuration and row streams, layer_epilogue gives int8's bias beat words, gpnae_model the coefficient images) and only replaces the
simulator with the wrapper's registers and the DMAs. So a notebook can hand a PynqLayer to the same model code that drives RtlLayer:
    sim = PynqLayer(Overlay("sienna.bit"), fmt="int8")
    Y, sets, cycles = sim.run_job(job, "conv1")

Packing (pack_layer) is plain numpy and has no PYNQ dependency: StimLayer writes the same bytes to files, which the AXI testbench
(fpga/tb/TB_sienna_axi.sv, +axi_stim=) checks against its own packing and then runs, so the driver is verified in simulation before
the board. With instances > 1 the layer's column blocks are split round-robin over sienna_0..sienna_{k-1}, as the testbench does.

Register map and stream formats: the header of sienna_axi_core.sv (the one source; this file follows it).
"""
import hashlib
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for d in (os.environ.get("SIENNA_SCRIPTS"), os.path.join(HERE, "..", "..", "scripts")):
    if d and os.path.isdir(d) and d not in sys.path:
        sys.path.insert(0, d)
import model_runner as mr  # noqa: E402

# Registers (byte offsets), sienna_axi_core.sv
R_CTRL, R_STATUS, R_CYCLES, R_OUT_BEATS, R_OUT_SENT = 0x00, 0x04, 0x08, 0x0C, 0x10
R_COEF_ADDR, R_COEF_DATA, R_SETS, R_INFO0, R_INFO1, R_INFO2, R_VERSION, R_CFG = 0x14, 0x18, 0x1C, 0x20, 0x24, 0x28, 0x2C, 0x100
VERSION = 0x53490001  # results in window order (round-robin RTL)
VERSION_BLOCKS = 0x53490002  # each lane's block in turn (per-lane activation banks): merge_results transposes each set
ST_BUSY, ST_DONE, ST_COEF_READY, ST_COEF_REFUSED, ST_START_REFUSED, ST_W_CMD_BAD = 1, 2, 4, 8, 16, 32
FMT_CODES = {0: "fp32", 1: "bf16", 2: "int8"}
DW = {"int8": 8, "bf16": 16, "fp32": 32}
WORD_DTYPE = {"int8": np.uint8, "bf16": np.uint16, "fp32": np.uint32}

# Field widths of the configuration vector (sienna_fmt_pkg's packed structs; 1-bit dummies in floats)
CONTROL_W, LFSR_W, DIM_W, PACK_ENTRIES = 3, 32, 16, 8
ENTRY_FIELDS = (("zp", 8), ("amin", 8), ("amax", 8), ("mx", 16), ("shx", 5), ("mout", 24), ("shout", 6), ("zout", 8))  # lane_entry_t, MSB first
ADD_FIELDS = (("zp1", 8), ("zp2", 8), ("m1", 32), ("m2", 32), ("shift", 6), ("zpo", 8), ("amin", 8), ("amax", 8))  # add_params_t, MSB first
SCALE_W_INT8 = 30  # requant_scale_t: mantissa (24) above shift (6)
ACC_W = 32


def struct_bits(fields, vals):
    """A packed struct's value, its first field the most significant; negative values in two's complement of their width."""
    v = 0
    for name, w in fields:
        v = (v << w) | (int(vals.get(name, 0)) & ((1 << w) - 1))
    return v


class Geometry:
    """A build's sizes: from the wrapper's INFO registers on the board, or given for StimLayer."""

    def __init__(self, fmt, N, lanes, tile):
        self.fmt, self.N, self.lanes, self.tile = fmt, N, lanes, tile
        self.int8 = fmt == "int8"
        self.dw = DW[fmt]
        self.axis_w = N * self.dw
        self.entry_w = sum(w for _, w in ENTRY_FIELDS) if self.int8 else 1
        self.add_w = sum(w for _, w in ADD_FIELDS) if self.int8 else 1
        self.scale_w = SCALE_W_INT8 if self.int8 else 1
        self.pmw = (PACK_ENTRIES - 1).bit_length()
        self.cfg_bits = (3 * DIM_W + 1 + 1 + CONTROL_W + 2 + 1 + LFSR_W + self.entry_w + self.add_w + 3 + (N // 2) * self.pmw
                         + (PACK_ENTRIES - 1) * CONTROL_W + (PACK_ENTRIES - 1) * self.entry_w)
        self.cfg_words = -(-self.cfg_bits // 32)
        self.bias_beats = -(-(N * ACC_W + N * self.scale_w) // self.axis_w)
        self.beat_bytes = self.axis_w // 8
        self.wpb = self.axis_w // self.dw  # result words per beat


def cfg_vector(g, cfg, req, add, tier, n_cols):
    """The CFG registers' bit vector, LSB first: cfg_m, cfg_kb, cfg_n, cfg_residual, cfg_bias, cfg_act, cfg_tier, cfg_train, cfg_seed,
    cfg_lane, cfg_add, cfg_pack_shift, cfg_pack_map, cfg_pack_act, cfg_pack_lane (no packing here: zeros)."""
    fields = [(cfg["m"], DIM_W), (cfg["kb"], DIM_W), (n_cols, DIM_W), (cfg["residual"], 1), (cfg["bias"], 1), (cfg["act"], CONTROL_W),
              (tier, 2), (0, 1), (0, LFSR_W)]
    if g.int8:
        fields.append((struct_bits(ENTRY_FIELDS, req), g.entry_w))
        a = dict(add or {})
        a["zp1"] = req["zp"]  # the conv output's zero point: the requantize's, as TB_sienna (layer) takes it
        fields.append((struct_bits(ADD_FIELDS, a) if add is not None else struct_bits(ADD_FIELDS, {"zp1": req["zp"]}), g.add_w))
    else:
        fields += [(0, 1), (0, 1)]
    fields += [(0, 3), (0, (g.N // 2) * g.pmw), (0, (PACK_ENTRIES - 1) * CONTROL_W), (0, (PACK_ENTRIES - 1) * g.entry_w)]
    v, pos = 0, 0
    for val, w in fields:
        v |= (int(val) & ((1 << w) - 1)) << pos
        pos += w
    assert pos == g.cfg_bits, (pos, g.cfg_bits)
    return [(v >> (32 * k)) & 0xFFFFFFFF for k in range(g.cfg_words)]


def row_words(rows, fmt):
    """Rows of operand values as the format's words, one row of N per beat, little-endian in memory: model_runner.op_hex's words
    (the same op_round), as arrays rather than hex strings, which cost the ARM more than the fabric's whole layer."""
    r = np.asarray(rows, np.float32)
    v = mr.op_round(r.flatten(), fmt)
    if fmt == "int8":
        w = (v.astype(np.int64) & 0xFF).astype(np.uint8)
    elif fmt == "fp32":
        w = v.view(np.uint32)
    elif fmt == "bf16":
        w = (v.view(np.uint32) >> 16).astype(np.uint16)
    else:
        w = v.astype(np.float16).view(np.uint16)
    return w.astype(WORD_DTYPE[fmt]).reshape(len(r), -1)


def beat_from_int(g, v):
    return int(v).to_bytes(g.beat_bytes, "little")


def pack_layer(g, job, instances=1):
    """A job -> (cfg, rt, ct, M, C, per-instance dicts {blocks, cfg_words, out_beats, a: bytes, w: bytes}), the wrapper's streams."""
    cfg, a, w, (M, C, rt, ct) = mr.format_layer(job, g.N)
    if job.get("pack"):
        raise ValueError("packed layers are not driven through the AXI wrapper")
    req = job.get("req")
    if g.int8 and req is None:
        raise ValueError("an int8 job needs its requantize words (job['req'])")
    ep = mr.layer_epilogue(job, g.N) if g.int8 else None  # (ct, 3, N): biases, multipliers, shifts
    na, nw = len(a), len(w)
    if na % ct or nw % ct:
        raise ValueError(f"{na} A and {nw} W rows do not split over {ct} column blocks")
    ar, wr = na // ct, nw // ct
    A, W = row_words(a, g.fmt), row_words(w, g.fmt)
    tier = int(job.get("tier", 0))
    out = []
    for i in range(instances):
        blocks = list(range(i, ct, instances))
        if not blocks:
            out.append(None)
            continue
        n_cols = (len(blocks) - 1) * g.N + (C - (ct - 1) * g.N) if blocks[-1] == ct - 1 else len(blocks) * g.N
        a_parts, w_parts = [], []
        for b in blocks:
            a_parts.append(A[b * ar:(b + 1) * ar].tobytes())
            rows = W[b * wr:(b + 1) * wr]
            if g.int8:  # the block's first row is its bias row: a BIAS command and record instead
                assert ep is not None
                rec = 0
                for c in range(g.N):
                    m_, s_ = int(ep[b, 1, c]), int(ep[b, 2, c])
                    if not (0 <= m_ < 1 << 24 and 0 <= s_ < 64):
                        raise ValueError(f"block {b} channel {c}: requantize words {m_} {s_} are too wide")
                    rec |= (int(ep[b, 0, c]) & 0xFFFFFFFF) << (c * ACC_W)
                    rec |= ((m_ << 6) | s_) << (g.N * ACC_W + c * g.scale_w)
                w_parts.append(beat_from_int(g, 1 << 30))
                w_parts.append(rec.to_bytes(g.bias_beats * g.beat_bytes, "little"))
                rows = rows[1:]
            if len(rows):
                w_parts.append(beat_from_int(g, len(rows)))
                w_parts.append(rows.tobytes())
        out.append(dict(blocks=blocks, cfg_words=cfg_vector(g, cfg, req, job.get("add"), tier, n_cols),
                        out_beats=len(blocks) * rt * g.N * g.N // g.wpb, a=b"".join(a_parts), w=b"".join(w_parts)))
    return cfg, rt, ct, M, C, out


def merge_results(g, parts, rt, ct, instances):
    """Each instance's result words (N*N per set, in the core's stream order: window order, or each lane's block in turn when
    g.lane_blocks) -> the layer's tiles, column blocks outer and row tiles inner."""
    N = g.N
    int8 = g.int8
    Y = np.zeros((rt * N, ct * N), np.int64 if int8 else np.float32)
    pos = [0] * instances
    for c in range(ct):
        i = c % instances
        for r in range(rt):
            words = parts[i][pos[i]:pos[i] + N * N]
            pos[i] += N * N
            if getattr(g, "lane_blocks", False):  # stream position j*lanes + l is lane l's word j, window l*PER + j
                words = words.reshape(N * N // g.lanes, g.lanes).T.reshape(-1)
            if int8:
                tile = ((words.astype(np.int64) + 128) % 256) - 128
            elif g.fmt == "bf16":
                tile = (words.astype(np.uint32) << 16).view(np.float32)
            else:
                tile = words.astype(np.uint32).view(np.float32)
            Y[r * N:(r + 1) * N, c * N:(c + 1) * N] = tile.reshape(N, N)
    return Y


def dense_x(job):
    """A job's activation matrix X when its stream is a plain re-tiling of X (one product, no residual input, not depthwise, not packed,
    not a residual ADD), else None: then format_layer's general path builds it."""
    if job.get("kk") or job.get("pack") or job.get("add") is not None:
        return None
    terms = job["terms"]
    for X, W in terms:
        if W.shape[0] == W.shape[1] and np.array_equal(W, np.eye(W.shape[0], dtype=W.dtype)):
            return None  # a residual input: format_layer interleaves its tiles
    return np.hstack([x for x, _ in terms]) if len(terms) > 1 else terms[0][0]


def a_rows_fast(g, X, rt, dt):
    """format_layer's A rows of one column block for a dense job, vectorized: X padded to (rt*N, dt*N), then its N x N tiles row tile
    outer, depth tile inner, each N rows of N words. Every column block streams the same rows (format_layer's A_c does not depend on c)."""
    N = g.N
    Xp = np.zeros((rt * N, dt * N), np.float32)
    Xp[: X.shape[0], : X.shape[1]] = X
    return row_words(Xp.reshape(rt, N, dt, N).transpose(0, 2, 1, 3).reshape(rt * dt * N, N), g.fmt)


def job_key(job):
    """What a layer's plan depends on, apart from its activations: the weights, bias, requantize and ADD words, act, tier and row count."""
    h = hashlib.blake2b(digest_size=16)
    for X, W in job["terms"]:
        w = np.ascontiguousarray(W)
        h.update(str((w.shape, w.dtype.str, X.shape)).encode())
        h.update(memoryview(w).cast("B"))
    for k in ("bias",):
        v = job.get(k)
        if v is not None:
            h.update(np.ascontiguousarray(np.asarray(v)).tobytes())
    q = job.get("req")
    if q is not None:
        for k in sorted(q):
            h.update(k.encode()); h.update(np.ascontiguousarray(np.asarray(q[k])).tobytes())
    h.update(str((job.get("act"), job.get("tier", 0), job.get("add") is not None, job.get("kk"), job.get("shape"))).encode())
    return h.hexdigest()


def pack_activations(g, plan, X):
    """The A stream of each instance for a planned dense job: the block's rows once per column block it runs (bytes per instance)."""
    one = a_rows_fast(g, X, plan["rt"], plan["dt"]).tobytes()
    return [None if p is None else one * len(p["blocks"]) for p in plan["parts"]]


class StimLayer:
    """No hardware: writes each instance's configuration, streams and result size to <work>/<tag>.axi.<i> for TB_sienna_axi's
    +axi_stim=<work>/<tag>.axi, which compares them with its own packing of the same layer file before it runs them."""

    def __init__(self, fmt, N, lanes, tile, work, instances=1):
        self.g = Geometry(fmt, N, lanes, tile)
        self.work, self.instances = work, instances

    def write(self, job, tag):
        _, rt, ct, M, C, parts = pack_layer(self.g, job, self.instances)
        X = dense_x(job)
        if X is not None:  # the board's fast path packs A itself: the bench must see its bytes, not pack_layer's
            dt = -(-X.shape[1] // self.g.N)
            fast = pack_activations(self.g, dict(rt=rt, dt=dt, parts=parts), X)
            for p, a in zip(parts, fast):
                if p is not None:
                    p["a"] = a
        base = os.path.join(self.work, f"{tag}.axi")
        for i, p in enumerate(parts):
            if p is None:
                continue
            bb = self.g.beat_bytes
            with open(f"{base}.{i}", "w") as fh:
                fh.write("C " + " ".join(f"{x:08x}" for x in p["cfg_words"]) + "\n")
                fh.write(f"O {p['out_beats']}\n")
                for k in range(0, len(p["a"]), bb):
                    fh.write("A " + int.from_bytes(p["a"][k:k + bb], "little").to_bytes(bb, "big").hex() + "\n")
                for k in range(0, len(p["w"]), bb):
                    fh.write("W " + int.from_bytes(p["w"][k:k + bb], "little").to_bytes(bb, "big").hex() + "\n")
        return base


def exact_job(job):
    """An int8 job's output codes from SIENNA's bit-exact model: what execute_int8 computes with no sim."""
    if job.get("add") is not None:
        return np.asarray(mr.int8_residual_exact(*mr._residual_args(job)), np.int64)
    return np.asarray(mr.layer_truth(job, np.zeros(job["shape"], np.int64))[1], np.int64)


_stage_gates = mr.layer_stage_gates


def board_gates(job, Y, stages, N):
    """model_runner's per-stage gates need the simulator's stage dump, which the board has no way to give; a board layer's gate is
    instead its output against the bit-exact model (PynqLayer(check_exact=True) puts the count of differing codes in last_stages)."""
    if isinstance(stages, dict) and "exact_diff" in stages:
        return [("bit-exact", SimpleNamespace(ok=stages["exact_diff"] == 0))]
    if stages is None:  # PynqLayer(check_exact=False): no check on the ARM, so no gate (the caller compares results itself)
        return []
    return _stage_gates(job, Y, stages, N)


class PynqLayer:
    """The board: one PynqLayer drives every sienna_<i> of the overlay (with its axi_dma_a_<i> and axi_dma_w_<i>) and splits each
    layer's column blocks over them. run_job is model_runner.RtlLayer.run_job's contract: (Y[:M, :C], sets, cycles)."""

    def __init__(self, overlay, instances=None, poll_s=0.0, check_exact=True, timeout_s=10.0, fast=True):
        from pynq import allocate  # noqa: F401  (only on the board)
        self.ol = overlay
        names = sorted(k for k in overlay.ip_dict if k.startswith("sienna_"))
        self.instances = instances or len(names)
        self.cores = [getattr(overlay, f"sienna_{i}") for i in range(self.instances)]
        self.dma_a = [getattr(overlay, f"axi_dma_a_{i}") for i in range(self.instances)]
        self.dma_w = [getattr(overlay, f"axi_dma_w_{i}") for i in range(self.instances)]
        i0 = self.cores[0].read(R_INFO0)
        fmt, N, lanes, tile = FMT_CODES[i0 >> 24], (i0 >> 16) & 0xFF, (i0 >> 8) & 0xFF, i0 & 0xFF
        self.g = Geometry(fmt, N, lanes, tile)
        for k, core in enumerate(self.cores):
            i1, i2, ver = core.read(R_INFO1), core.read(R_INFO2), core.read(R_VERSION)
            if ver not in (VERSION, VERSION_BLOCKS) or core.read(R_VERSION) != self.cores[0].read(R_VERSION) or core.read(R_INFO0) != i0 or (i1 >> 16) != self.g.axis_w or (i1 & 0xFFFF) != self.g.cfg_words \
                    or (i2 >> 16) != self.g.bias_beats:
                raise RuntimeError(f"sienna_{k}: INFO {core.read(R_INFO0):08x} {i1:08x} {i2:08x} VERSION {ver:08x} do not match this driver")
        self.g.lane_blocks = self.cores[0].read(R_VERSION) == VERSION_BLOCKS
        self.N, self.lanes, self.fmt_name, self.T = N, lanes, fmt, tile
        self.poll_s = poll_s
        self.timeout_s = timeout_s  # a DMA or DONE wait longer than this stops with the core's registers
        self.cycles = self.sets = self.words = 0
        self.check_s = 0.0  # time spent in the bit-exact check (exact_job on the ARM), kept out of the hardware time
        self.last = None  # per-instance timings of the last layer
        self.check_exact = check_exact
        self.fast = fast  # a dense layer's weights, configuration and buffers prepared once (plans); its activations packed per call
        self.plans = {}  # job_key -> plan: per instance cfg words, out_beats and persistent DMA buffers (W written once)
        self._coef_key = None  # the coefficient image the lanes hold, so an unchanged image is not reloaded
        self.last_stages = None
        mr.layer_stage_gates = board_gates  # execute_int8's gates: the bit-exact comparison on the board

    def load_coef(self, mem):
        """A coefficient image (gpnae_model.Mem) into every lane of every instance, through COEF_ADDR / COEF_DATA."""
        writes = mr.coef_writes(mem)
        for k, core in enumerate(self.cores):
            nxt = -1
            for a, d in writes:
                self._wait(lambda: core.read(R_STATUS) & ST_COEF_READY, k, "COEF_READY")
                if a != nxt:
                    core.write(R_COEF_ADDR, a)
                core.write(R_COEF_DATA, d & 0xFFFFFFFF)
                nxt = a + 1
            if core.read(R_STATUS) & ST_COEF_REFUSED:
                raise RuntimeError(f"sienna_{k} refused a coefficient write")

    def _wait(self, ready, k, what):
        """Poll ready() until true; after timeout_s, stop with what was awaited and sienna_<k>'s registers instead of hanging."""
        t0 = time.perf_counter()
        while not ready():
            if time.perf_counter() - t0 > self.timeout_s:
                c = self.cores[k]
                raise TimeoutError(f"sienna_{k}: no {what} after {self.timeout_s:.0f} s; STATUS {c.read(R_STATUS):#x} CYCLES {c.read(R_CYCLES)} "
                                   f"SETS {c.read(R_SETS)} OUT_BEATS {c.read(R_OUT_BEATS)} OUT_SENT {c.read(R_OUT_SENT)}")
            time.sleep(self.poll_s)

    def load_coef_once(self, mem):
        """load_coef, skipped when the lanes already hold this image (every job of a model usually carries the same one)."""
        writes = tuple(mr.coef_writes(mem))
        key = hashlib.blake2b(repr(writes).encode(), digest_size=16).hexdigest()
        if key != self._coef_key:
            self.load_coef(mem)
            self._coef_key = key

    def close(self):
        """Frees the plans' DMA buffers."""
        for plan in self.plans.values():
            for _, a_buf, w_buf, o_buf in plan["bufs"]:
                for b in (a_buf, w_buf, o_buf):
                    b.freebuffer()
        self.plans = {}

    def _make_plan(self, job, X):
        from pynq import allocate
        g = self.g
        cfg, rt, ct, M, C, parts = pack_layer(g, job, self.instances)
        bufs = []
        for k, p in enumerate(parts):
            if p is None:
                continue
            a_buf = allocate(shape=(len(p["a"]),), dtype=np.uint8)
            w_buf = allocate(shape=(len(p["w"]),), dtype=np.uint8)
            o_buf = allocate(shape=(p["out_beats"] * g.beat_bytes,), dtype=np.uint8)
            w_buf[:] = np.frombuffer(p["w"], np.uint8)  # the weights, bias records and commands: written once per plan
            w_buf.flush()
            bufs.append((k, a_buf, w_buf, o_buf))
        return dict(rt=rt, ct=ct, M=M, C=C, dt=-(-X.shape[1] // g.N), parts=parts, bufs=bufs)

    def _run_bufs(self, bufs, parts, tag):
        """Configure each live instance, start its three DMAs and the core, wait for all of them, and read the result words back."""
        g = self.g
        for k, a_buf, w_buf, o_buf in bufs:
            core = self.cores[k]
            for j, wd in enumerate(parts[k]["cfg_words"]):
                core.write(R_CFG + 4 * j, wd)
            core.write(R_OUT_BEATS, parts[k]["out_beats"])
        t0 = time.perf_counter()
        for k, a_buf, w_buf, o_buf in bufs:  # results first, so the S2MM channel is ready before any beat can leave
            self.dma_a[k].recvchannel.transfer(o_buf)
            self.dma_w[k].sendchannel.transfer(w_buf)
            self.dma_a[k].sendchannel.transfer(a_buf)
            self.cores[k].write(R_CTRL, 0x3)  # clear the sticky bits and start
        for k, a_buf, w_buf, o_buf in bufs:
            for ch, what in ((self.dma_a[k].sendchannel, "A stream (MM2S)"), (self.dma_w[k].sendchannel, "W stream (MM2S)"),
                             (self.dma_a[k].recvchannel, "results (S2MM)")):
                self._wait(lambda: ch.idle, k, f"{tag}: {what}")
                ch.wait()
        self.wall_s = time.perf_counter() - t0
        results = [None] * self.instances
        self.last = []
        for k, a_buf, w_buf, o_buf in bufs:
            core = self.cores[k]
            self._wait(lambda: core.read(R_STATUS) & ST_DONE, k, f"{tag}: DONE")
            st = core.read(R_STATUS)
            if st & (ST_COEF_REFUSED | ST_START_REFUSED | ST_W_CMD_BAD):
                raise RuntimeError(f"{tag}: sienna_{k} STATUS {st:#x}: a refused write or start, or a bad W command")
            sent = core.read(R_OUT_SENT)
            if sent != parts[k]["out_beats"]:
                raise RuntimeError(f"{tag}: sienna_{k} sent {sent} result beats, {parts[k]['out_beats']} expected")
            o_buf.invalidate()
            results[k] = np.array(o_buf).view(WORD_DTYPE[g.fmt]).copy()
            self.last.append(dict(instance=k, blocks=len(parts[k]["blocks"]), cycles=core.read(R_CYCLES), sets=core.read(R_SETS)))
        return results

    def _finish(self, job, Y, rt, ct, M, C, parts, results):
        g = self.g
        Y = merge_results(g, results, rt, ct, self.instances)
        self.last_stages = None
        if self.check_exact and g.int8:
            t_chk = time.perf_counter()
            ref = exact_job(job)
            self.check_s += time.perf_counter() - t_chk
            self.last_stages = {"exact_diff": int(np.sum(Y[:M, :C] != ref.reshape(M, C)))}
        cyc = max(x["cycles"] for x in self.last)
        sets = sum(x["sets"] for x in self.last)
        self.cycles += cyc
        self.sets += sets
        self.words += sum(len(p["a"]) + len(p["w"]) for p in parts if p) // max(1, g.dw // 8)
        return Y[:M, :C], sets, cyc

    def exact(self, job):
        """A float job's bit-exact output words (model_runner.check_layer's gate): RtlLayer.exact's model of the same streams (format_layer),
        which needs only N, T and the format. int8 jobs are judged by board_gates instead (execute_int8 does not call this)."""
        return mr.RtlLayer.exact(self, job)

    def run_job(self, job, tag=""):
        if job.get("coef") is not None:
            self.load_coef_once(job["coef"])
        X = dense_x(job) if self.fast else None
        if X is None:
            return self._run_job_slow(job, tag)
        key = job_key(job)
        plan = self.plans.get(key)
        if plan is None:
            plan = self.plans[key] = self._make_plan(job, X)
        for (k, a_buf, w_buf, o_buf), a in zip(plan["bufs"], [a for a in pack_activations(self.g, plan, X) if a is not None]):
            a_buf[:] = np.frombuffer(a, np.uint8)
            a_buf.flush()
        results = self._run_bufs(plan["bufs"], plan["parts"], tag)
        return self._finish(job, None, plan["rt"], plan["ct"], plan["M"], plan["C"], plan["parts"], results)

    def _run_job_slow(self, job, tag=""):
        """Any layer, packed and buffered per call (residual, depthwise and other non-dense layers, or fast=False)."""
        from pynq import allocate
        g = self.g
        cfg, rt, ct, M, C, parts = pack_layer(g, job, self.instances)
        bufs = []
        for k, p in enumerate(parts):
            if p is None:
                continue
            a_buf = allocate(shape=(len(p["a"]),), dtype=np.uint8)
            w_buf = allocate(shape=(len(p["w"]),), dtype=np.uint8)
            o_buf = allocate(shape=(p["out_beats"] * g.beat_bytes,), dtype=np.uint8)
            a_buf[:] = np.frombuffer(p["a"], np.uint8)
            w_buf[:] = np.frombuffer(p["w"], np.uint8)
            a_buf.flush()
            w_buf.flush()
            bufs.append((k, a_buf, w_buf, o_buf))
        try:
            results = self._run_bufs(bufs, parts, tag)
        finally:
            for _, a_buf, w_buf, o_buf in bufs:
                for b in (a_buf, w_buf, o_buf):
                    b.freebuffer()
        return self._finish(job, None, rt, ct, M, C, parts, results)
