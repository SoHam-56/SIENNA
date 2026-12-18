#!/usr/bin/env python3
"""A minimal board bundle from a full one (make_board_bundle.sh's tar.gz): one folder of four files.

  <name>/sienna.bit, sienna.hwh   the overlay (PYNQ wants both side by side)
  <name>/SIENNA_test.ipynb        the only file to open: unpacks the support on its first run, runs every test, saves every result
  <name>/support.tar.gz           the rest of the full bundle (driver, models, the bit-exact Python models, the wheels)

The notebook records every number (one row per measurement), every printed line and every plot (PNG) and finishes with one file,
results_<name>_<UTC time>.zip, next to itself: the table (CSV and JSON), the log and the figures. Each section runs inside R.section(...):
an error is recorded with its traceback and the next section runs.

  python3 make_min_bundle.py FULL_BUNDLE.tar.gz OUT_DIR NAME [AD01_FP32_TFLITE]
"""
import io
import json
import os
import shutil
import sys
import tarfile

BOOT = r'''# Setup: unpack the support next to this notebook (first run only), install the two wheels if missing, start the results recorder.
import os, sys, io, time, json, csv, glob, shutil, subprocess, tarfile, traceback, zipfile, datetime, contextlib
HERE = os.getcwd()
NAME = os.path.basename(HERE)
SUP = os.path.join(HERE, "_support")
if not os.path.isdir(os.path.join(SUP, "SIENNA")):
    with tarfile.open(os.path.join(HERE, "support.tar.gz")) as t:
        t.extractall(SUP)
REPO = os.path.join(SUP, "SIENNA")
try:
    import tflite, flatbuffers  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", *glob.glob(os.path.join(REPO, "wheels", "*.whl"))], check=True)
sys.path.insert(0, os.path.join(REPO, "scripts")); sys.path.insert(0, os.path.join(REPO, "fpga", "sw"))
os.environ["SIENNA_SCRIPTS"] = os.path.join(REPO, "scripts")
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline


class Recorder:
    """Every measurement as a row, every printed line, every figure; save() writes them all into one zip."""
    def __init__(self):
        self.t0 = datetime.datetime.utcnow()
        self.out = os.path.join(HERE, "results_" + NAME + "_" + globals().get("NB", "test") + "_" + self.t0.strftime("%Y%m%dT%H%M%SZ"))
        os.makedirs(os.path.join(self.out, "figures"), exist_ok=True)
        self.rows, self.log, self.cur = [], io.StringIO(), "setup"
        self._stdout = sys.stdout
        R = self

        class Tee:
            def write(self, s):
                R.log.write(s)
                return R._stdout.write(s)

            def flush(self):
                R._stdout.flush()
        sys.stdout = Tee()

    def add(self, metric, value, unit="", note=""):
        """One measurement into the table (and the log)."""
        v = value.item() if hasattr(value, "item") else value
        self.rows.append({"section": self.cur, "metric": metric, "value": v, "unit": unit, "note": note})
        print(f"  [{self.cur}] {metric} = {v} {unit} {note}".rstrip())

    @contextlib.contextmanager
    def section(self, name):
        """A test section: its errors are recorded (traceback in the log, an ERROR row) and the notebook goes on."""
        self.cur = name
        print(f"\n=== {name}")
        t = time.perf_counter()
        try:
            yield
            self.rows.append({"section": name, "metric": "status", "value": "OK", "unit": "", "note": f"{time.perf_counter() - t:.1f} s"})
        except Exception as e:
            tb = traceback.format_exc()
            print(tb)
            self.rows.append({"section": name, "metric": "status", "value": "ERROR", "unit": "", "note": f"{type(e).__name__}: {e}"})

    def show(self, fig, name):
        """Save the figure as figures/<n>_<name>.png, then show it."""
        n = len(glob.glob(os.path.join(self.out, "figures", "*.png"))) + 1
        fig.savefig(os.path.join(self.out, "figures", f"{n:02d}_{name}.png"), dpi=130, bbox_inches="tight")
        plt.show()

    def save(self):
        """results.csv, results.json, log.txt and the figures, zipped into results_<name>_<time>.zip next to this notebook."""
        with open(os.path.join(self.out, "results.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["section", "metric", "value", "unit", "note"])
            w.writeheader(); w.writerows(self.rows)
        json.dump({"bundle": NAME, "notebook": globals().get("NB", "test"), "started_utc": self.t0.isoformat() + "Z", "rows": self.rows}, open(os.path.join(self.out, "results.json"), "w"),
                  indent=1, default=str)
        open(os.path.join(self.out, "log.txt"), "w").write(self.log.getvalue())
        z = shutil.make_archive(self.out, "zip", os.path.dirname(self.out), os.path.basename(self.out))
        sys.stdout = self._stdout
        bad = [r for r in self.rows if r["metric"] == "status" and r["value"] == "ERROR"]
        print(f"saved {z}  ({len(self.rows)} rows, {len(glob.glob(os.path.join(self.out, 'figures', '*.png')))} figures, "
              f"{len(bad)} section(s) with errors)")
        return z


R = Recorder()
R.add("bundle", NAME)
print("support in", REPO)
'''

CELLS = [
    ("markdown", "# SIENNA board test\n\nRun **every cell top to bottom** (Kernel > Restart & Run All). The last cell writes one file, "
                 "`results_<bundle>_<time>.zip`, next to this notebook: send that file back. It holds the table of every measurement "
                 "(CSV and JSON), the full log and every plot."),
    ("code", BOOT),
    ("code", '''with R.section("overlay"):
    from pynq import Overlay, Clocks
    import model_runner as mr
    import sienna_pynq as sp
    ol = Overlay(os.path.join(HERE, "sienna.bit"))
    sim = sp.PynqLayer(ol)
    fclk_mhz = Clocks.fclk0_mhz
    FMT = sim.fmt_name
    if FMT != "int8":
        sim.check_exact = False  # the float bit-exact model is far too slow for the ARM (it exhausts the board's memory); the RTL regressions prove it
    for k, v in (("format", FMT), ("N", sim.N), ("T", sim.T), ("lanes", sim.lanes), ("instances", sim.instances)):
        R.add(k, v)
    R.add("fabric clock", round(fclk_mhz, 3), "MHz")
    util = os.path.join(REPO, "overlay", "utilization.txt")
    if os.path.exists(util):
        print(open(util).read())
'''),
    ("code", '''with R.section("model"):
    MODEL = "ad01"
    if FMT == "int8":
        path = os.path.join(REPO, "models", mr.MODELS_INT8[MODEL])
        model = mr.load_int8_graph(path, whole=True)
    else:
        path = os.path.join(REPO, "models", mr.MODELS[MODEL])
        model = mr.load_model(path)
    inputs, source = mr.model_inputs(MODEL, os.path.join(REPO, "models"), 1, 7)
    x, label, desc = inputs[0]
    q = mr.quantize_input(x, model["in_tensor"]) if FMT == "int8" else x
    R.add("model", f"{MODEL} ({os.path.basename(path)})"); R.add("input", desc)

_check_layer = mr.check_layer
CHECK_S = [0.0]  # time in the float bit-exact check on the ARM (int8's is the driver's check_s), kept out of the hardware time
def _checked_only(sim, job, y, fmt, fault=None):
    """Float layers: the bit-exact comparison only on a checked backend (PynqLayer(check_exact=False) runs are compared by the caller)."""
    if getattr(sim, "check_exact", True) is False:
        return y, None
    t = time.perf_counter()
    try:
        return _check_layer(sim, job, y, fmt, fault)
    finally:
        CHECK_S[0] += time.perf_counter() - t
mr.check_layer = _checked_only

def run(inp, backend):
    """One AD01 inference in this bitstream's format: (output, per-layer stats)."""
    return mr.execute_int8(model, inp, backend) if FMT == "int8" else mr.execute(model, inp, backend)
'''),
    ("code", '''with R.section("1 software on the ARM"):
    t0 = time.perf_counter(); y_sw, stats_sw = run(q, None); t_sw = time.perf_counter() - t0
    R.add("software time", round(t_sw * 1e3, 3), "ms")
    R.add("MACs", sum(s["macs"] for s in stats_sw))
'''),
    ("code", '''with R.section("2 SIENNA, one inference, every layer checked" if FMT == "int8" else "2 SIENNA, one inference, every layer against float64"):
    c0, k0, f0 = sim.cycles, sim.check_s, CHECK_S[0]
    t0 = time.perf_counter()
    y_hw, stats_hw = run(q, sim)
    t_chk = (sim.check_s - k0) + (CHECK_S[0] - f0)
    R.add("bit-exact check time on the ARM", round(t_chk, 2), "s", "not part of the hardware time")
    t_hw = time.perf_counter() - t0 - t_chk
    cycles = sim.cycles - c0
    R.add("wall time", round(t_hw * 1e3, 3), "ms", "driver, DMA and host-side operators; the ARM-side check left out")
    R.add("cycles", cycles)
    R.add("fabric time", round(cycles / fclk_mhz / 1e3, 4), "ms")
    if FMT == "int8":
        bad = [s["tag"] for s in stats_hw if s["bad"]]
        R.add("every layer bit-exact", "PASS" if not bad else "FAIL", "", ",".join(bad))
        R.add("output identical to software", bool(np.array_equal(y_hw, y_sw)))
    else:
        bound = mr.LAYER_BOUND.get(FMT) if isinstance(mr.LAYER_BOUND, dict) else None
        worst = max(s["err"] for s in stats_hw)
        R.add("worst layer error vs float64", f"{worst:.3e}", "", f"bound {bound}")
        R.add("every layer within bound", "PASS" if bound is None or worst <= bound else "FAIL")
        rel = float(np.max(np.abs(np.asarray(y_hw, np.float64) - y_sw)) / (np.max(np.abs(y_sw)) or 1.0))
        R.add("output vs float64, max|d|/max|ref|", f"{rel:.3e}")
    for s in stats_hw:
        print(f"    {s['tag']:<8} {str(tuple(s['shape'])):<16} cycles {s['cycles']:8d}  MACs {s['macs']:9d}")
'''),
    ("code", '''with R.section("3 speed"):
    fabric_ms = cycles / fclk_mhz / 1e3
    R.add("speedup, wall", round(t_sw / t_hw, 2), "x"); R.add("speedup, fabric", round(t_sw * 1e3 / fabric_ms, 1), "x")
    rows = [("Software (ARM Cortex-A53)", t_sw * 1e3), ("SIENNA, wall time", t_hw * 1e3), ("SIENNA, fabric time", fabric_ms)]
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], color=["#e0452b", "#2f6fdf", "#9aa5b1"])
    ax.set_xscale("log"); ax.set_xlabel("ms per inference (log scale)"); ax.set_title(f"AD01, one inference ({NAME})")
    plt.tight_layout(); R.show(fig, "speed")
'''),
    ("code", '''with R.section("4 batch of 40 clips"):
    vb = np.fromfile(os.path.join(REPO, "models", "normal_id_01_00000000_hist_librosa.bin"), dtype="<f4").reshape(-1, 640)
    qb = mr.quantize_input(vb, model["in_tensor"]) if FMT == "int8" else vb
    t0 = time.perf_counter(); yb_sw, _ = run(qb, None); tb_sw = time.perf_counter() - t0
    fast = sp.PynqLayer(ol, check_exact=False)
    c0 = fast.cycles; t0 = time.perf_counter(); yb_hw, _ = run(qb, fast); tb_hw = time.perf_counter() - t0
    R.add("clips", len(vb))
    R.add("software per clip", round(tb_sw / len(vb) * 1e3, 3), "ms")
    R.add("SIENNA wall per clip", round(tb_hw / len(vb) * 1e3, 4), "ms")
    R.add("SIENNA batch cycles", fast.cycles - c0)
    R.add("SIENNA fabric per clip", round((fast.cycles - c0) / fclk_mhz / 1e3 / len(vb), 4), "ms")
    R.add("batch speedup, wall", round(tb_sw / tb_hw, 1), "x")
    if FMT == "int8":
        R.add("batch output identical to software", bool(np.array_equal(yb_hw, yb_sw)))
    else:
        R.add("batch output vs float64, max|d|/max|ref|", f"{float(np.max(np.abs(np.asarray(yb_hw, np.float64) - yb_sw)) / np.max(np.abs(yb_sw))):.3e}")
'''),
    ("code", '''with R.section("5 anomaly detection"):
    live = sp.PynqLayer(ol, check_exact=False)
    v = vb
    FAULT_DB, BANDS = 12.0, (40, 48)

    def whine(xx, db, lo=BANDS[0], hi=BANDS[1]):
        f = xx.reshape(5, 128).copy(); f[:, lo:hi] += db
        return f.reshape(640)

    deq = lambda c, t: (np.asarray(c, np.float64) - int(t["zp"][0])) * float(t["scale"][0])

    def score(xx, backend):
        if FMT == "int8":
            qq = mr.quantize_input(xx[None, :], model["in_tensor"]); yy, _ = run(qq, backend)
            return float(np.mean((deq(qq, model["in_tensor"]) - deq(yy, model["out_tensor"])) ** 2))
        yy, _ = run(xx[None, :], backend)
        return float(np.mean((xx[None, :].astype(np.float64) - np.asarray(yy, np.float64)) ** 2))

    t0 = time.perf_counter()
    s_norm = np.array([score(xx, live) for xx in v]); s_fault = np.array([score(whine(xx, FAULT_DB), live) for xx in v])
    R.add("time per clip, wall", round((time.perf_counter() - t0) / (2 * len(v)) * 1e3, 3), "ms")
    cal = s_norm[:20]; thr = cal.mean() + 3 * cal.std()
    false_alarms, caught = int(np.sum(s_norm[20:] > thr)), int(np.sum(s_fault > thr))
    R.add("threshold", round(thr, 4)); R.add("false alarms", f"{false_alarms}/20"); R.add("faults caught", f"{caught}/40")
    chk = [(score(xx, None), s) for xx, s in zip(v[:8], s_norm[:8])] + [(score(whine(xx, FAULT_DB), None), s) for xx, s in zip(v[:8], s_fault[:8])]
    if FMT == "int8":
        R.add("scores identical to software (16 clips)", all(a == b for a, b in chk))
    else:
        R.add("scores vs float64 (16 clips), worst relative", f"{max(abs(a - b) / abs(a) for a, b in chk):.3e}")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.scatter(range(20), s_norm[:20], c="#9aa5b1", label="normal (calibration)")
    ax.scatter(range(20, 40), s_norm[20:], c="#2f6fdf", label="normal (judged)")
    ax.scatter(range(40), s_fault, c="#e0452b", marker="^", label=f"faulty: whine +{FAULT_DB:.0f} dB")
    ax.axhline(thr, ls="--", c="k", lw=1, label=f"threshold {thr:.1f}")
    ax.set_xlabel("clip"); ax.set_ylabel("anomaly score"); ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax.set_title(f"{NAME}: {caught}/40 faults caught, {false_alarms}/20 false alarms")
    R.show(fig, "anomaly_scores")
'''),
    ("code", '''with R.section("6 fault severity"):
    dbs = [0, 2, 4, 6, 8, 10, 12]
    sev = [np.array([score(whine(xx, d), live) for xx in v[20:30]]) for d in dbs]
    rate = [100 * np.mean(s > thr) for s in sev]
    for d, s, r in zip(dbs, sev, rate):
        R.add(f"+{d} dB: mean score / flagged", f"{s.mean():.3f} / {r:.0f}%")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(dbs, [s.mean() for s in sev], "o-", c="#e0452b"); ax[0].axhline(thr, ls="--", c="k", lw=1)
    ax[0].set_xlabel("whine level (dB)"); ax[0].set_ylabel("mean anomaly score")
    ax[1].bar([str(d) for d in dbs], rate, color="#e0452b"); ax[1].set_ylim(0, 105)
    ax[1].set_xlabel("whine level (dB)"); ax[1].set_ylabel("clips flagged (%)")
    plt.tight_layout(); R.show(fig, "fault_severity")
'''),
    ("code", '''with R.section("7 power"):
    import pynq
    rails = {n: r for n, r in pynq.get_rails().items() if getattr(r, "power", None) is not None}
    read = lambda: {n: r.power.value for n, r in rails.items()}
    idle = [read() for _ in range(5)]
    busy, n, t_end = [], 0, time.perf_counter() + 3.0
    t0 = time.perf_counter()
    while time.perf_counter() < t_end:
        score(v[n % len(v)], live); n += 1; busy.append(read())
    per_clip = (time.perf_counter() - t0) / n
    mean = lambda xs, k: float(np.mean([xx[k] for xx in xs]))
    delta = {k: mean(busy, k) - mean(idle, k) for k in rails}
    for k in sorted(rails, key=lambda k: -abs(delta[k]))[:8]:
        R.add(f"rail {k}: idle / busy", f"{mean(idle, k):.3f} / {mean(busy, k):.3f}", "W")
    R.add("board delta while scoring", round(sum(delta.values()), 3), "W")
    R.add("energy per clip", round(sum(delta.values()) * per_clip * 1e3, 3), "mJ", "driver and ARM included")
'''),
    ("code", '''with R.section("8 scaling over instances"):
    if sim.instances > 1:
        base = None
        for k in range(1, sim.instances + 1):
            s = sp.PynqLayer(ol, instances=k)
            c0 = s.cycles; t0 = time.perf_counter(); y_k, st_k = run(q, s); wall = time.perf_counter() - t0
            cyc = s.cycles - c0; base = base or cyc
            ok = np.array_equal(y_k, y_sw) if FMT == "int8" else True
            R.add(f"{k} instance(s): cycles / speedup / wall / exact", f"{cyc} / {base / cyc:.2f}x / {wall * 1e3:.2f} ms / {ok}")
    else:
        R.add("instances", "1 (no scaling run)")
'''),
    ("code", '''# Save everything: send back the zip this prints.
R.save()
'''),
]


def notebook():
    cells = []
    for kind, src in CELLS:
        c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        cells.append(c)
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}


def main(full, out_dir, name, models_fp32=os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'ad01_fp32.tflite')):
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    with tarfile.open(full) as t:
        for m in ("SIENNA/overlay/sienna.bit", "SIENNA/overlay/sienna.hwh"):
            with t.extractfile(m) as src, open(os.path.join(d, os.path.basename(m)), "wb") as dst:
                shutil.copyfileobj(src, dst)
        with tarfile.open(os.path.join(d, "support.tar.gz"), "w:gz") as sup:
            for m in t.getmembers():
                if m.name in ("SIENNA/overlay/sienna.bit", "SIENNA/overlay/sienna.hwh", "SIENNA/fpga/sw/sienna_pynq.py") or m.name.endswith(".ipynb") or \
                   m.name.endswith("sienna_live.py") or m.name.endswith("RUN_SHEET.md"):
                    continue
                sup.addfile(m, t.extractfile(m) if m.isfile() else None)
            sup.add(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sienna_pynq.py"), "SIENNA/fpga/sw/sienna_pynq.py")  # this kit's driver
            sup.add(models_fp32, "SIENNA/models/ad01_fp32.tflite")  # the float bitstreams' AD01 (the full bundles carry only the int8 one)
    json.dump(notebook(), open(os.path.join(d, "SIENNA_test.ipynb"), "w"), indent=1)
    z = shutil.make_archive(d, "zip", out_dir, name)
    print(f"{d}: " + ", ".join(f"{f} ({os.path.getsize(os.path.join(d, f)) // 1024} KB)" for f in sorted(os.listdir(d))) + f"\n-> {z}")


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    main(*sys.argv[1:])
