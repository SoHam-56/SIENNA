#!/usr/bin/env python3
"""The board package: one folder (and one .tar.gz) holding every bitstream to test, each in its own clearly named folder with its notebooks.

  LAYLA_board_<date>/
    README.md                 what each folder is for, the order to run them, how to send the results back
    COLLECT_RESULTS.ipynb     run last: every results_*.zip of every folder into one ALL_RESULTS_<time>.zip
    NN_<format>_<size>_<clock>[_PROVEN|_SIENNA]/
      README.txt              this bitstream: configuration, build facts, what to run, what to expect
      sienna.bit, sienna.hwh  the overlay
      support.tar.gz          driver, host stack, bit-exact models, wheels, AD01 (int8 and fp32), and for bf16 the SIENNA demo files
      AD01_board_test.ipynb   every folder: the full board test (bit-exact, speed, batch, detection, severity, power, scaling)
      AD01_live_demo.ipynb    int8 folders: the interactive machine-health monitor and the ARM-vs-LAYLA race
      SIENNA_mri.ipynb        bf16 folders: SIENNA brain-MRI classification, LAYLA's scores beside the model's float64 scores

Every notebook writes results_<folder>_<notebook>_<UTC time>.zip next to itself (table CSV/JSON, log, figures).

  python3 make_board_package.py SPEC.json OUT_DIR
SPEC.json: {"name": ..., "date": ..., "folders": [{"dir": ..., "full_bundle": ..., "purpose": ..., "proven": bool,
           "config": {...}, "sienna": bool (bf16 SIENNA folders)}], "ad01_fp32": path, "demo_models": dir, "scans": dir}
"""
import json
import os
import shutil
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "sienna_demo"))
import make_min_bundle as mmb  # noqa: E402  the board test notebook and its setup cell (BOOT)
import make_sienna_bundle as msb  # noqa: E402  the SIENNA MRI notebook

LIVE_SETUP = '''with R.section("setup"):
    from IPython.display import display
    from pynq import Overlay, Clocks
    import model_runner as mr, sienna_pynq as sp, sienna_live as sl
    ol = Overlay(os.path.join(HERE, "sienna.bit"))
    hw = sp.PynqLayer(ol, check_exact=False)        # the fast driver: each layer's weights prepared once, only the sound slices sent per batch
    fclk = Clocks.fclk0_mhz
    model = mr.load_int8_graph(os.path.join(REPO, "models", mr.MODELS_INT8["ad01"]), whole=True)
    clips = np.fromfile(os.path.join(REPO, "models", "normal_id_01_00000000_hist_librosa.bin"), dtype="<f4").reshape(-1, 640)
    scorer = sl.Scorer(mr, model)
    for k, v in (("format", hw.fmt_name), ("N", hw.N), ("lanes", hw.lanes), ("instances", hw.instances)):
        R.add(k, v)
    R.add("fabric clock", round(fclk, 3), "MHz")
    # Before anything goes live: LAYLA's scores must equal the bit-exact software model's, clip for clip.
    s_hw, s_sw = scorer.scores(clips[:8], hw), scorer.scores(clips[:8], None)
    R.add("scores on LAYLA identical to the software model (8 clips)", bool(np.array_equal(s_hw, s_sw)))
    mon = sl.Monitor(scorer, hw, clips, fclk, batch=8)
    R.add("threshold (mean + 3 sigma of 20 healthy clips, on LAYLA)", round(mon.calibrate(), 4))

    _race = sl.race
    def _recorded_race(*a, **k):
        """Every race, from the button or the automatic run, into the results."""
        r = _race(*a, **k)
        R.cur = "race"
        f_ms = r["SIENNA"].get("cycles", 0) / fclk / 1e3
        R.add("race: clips / ARM ms / LAYLA end-to-end ms / LAYLA fabric ms / identical",
              f'{len(r["ARM"]["scores"])} / {r["ARM"]["wall_s"] * 1e3:.1f} / {r["SIENNA"]["wall_s"] * 1e3:.1f} / {f_ms:.2f} / {r["identical"]}')
        return r
    sl.race = _recorded_race
'''

LIVE_AUTO = '''with R.section("automatic run (recorded)"):
    # A fixed sequence, so every board gives comparable numbers even if nobody touches the controls.
    for db, steps in ((0.0, 10), (12.0, 10), (0.0, 5)):
        mon.fault_db = db
        for _ in range(steps):
            mon.step()
        st = mon.stats()
        R.add(f"after {steps} batches at {db:.0f} dB: clips / flagged / clips per s / fabric us per clip",
              f'{st["clips"]} / {st["flagged"]} / {st["clips_per_s"]:.1f} / {st["fabric_us"]:.2f}')
    sl.race(scorer, hw, clips, n=400, batch=40)
'''

LIVE_SAVE = '''# Save everything: the monitor's counters and its score history (table and plot), every race, then the zip. Send back the zip this prints.
with R.section("final state"):
    for k, v in mon.stats().items():
        R.add("monitor " + k, v if not isinstance(v, float) else round(v, 4))
    h = list(mon.hist)
    with open(os.path.join(R.out, "live_score_history.csv"), "w") as f:
        f.write("slice,score,flagged\\n" + "".join(f"{i},{s:.6f},{int(b)}\\n" for i, (s, b) in enumerate(h)))
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot([s for s, _ in h], ".-", color="#2f6fdf"); ax.axhline(mon.thr, ls="--", color="k", lw=1)
    ax.set_xlabel("slice (most recent history)"); ax.set_ylabel("anomaly score"); ax.set_title(f"{NAME}: live monitor history")
    R.show(fig, "live_history")
R.save()
'''

COLLECT = '''# Gathers every results_*.zip under this folder into one ALL_RESULTS_<time>.zip here: send that one file back.
import glob, os, zipfile, datetime
here = os.getcwd()
zips = sorted(glob.glob(os.path.join(here, "*", "results_*.zip")))
out = os.path.join(here, "ALL_RESULTS_" + datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ") + ".zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
    for p in zips:
        z.write(p, os.path.relpath(p, here))
        print("  added", os.path.relpath(p, here))
print(f"{len(zips)} results files -> {out}")
for d in sorted(glob.glob(os.path.join(here, "[0-9]*_*"))):
    n = len(glob.glob(os.path.join(d, "results_*.zip")))
    print(f"  {os.path.basename(d):<34} {n} result(s)" + ("" if n else "   <- not run yet"))
'''


def nb(cells):
    out = []
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}


def with_nb_name(cells, name):
    """The notebook's setup cell with NB set first, so its results zip names the notebook."""
    return [(k, (f'NB = "{name}"\n' + s) if (k == "code" and s is mmb.BOOT) else s) for k, s in cells]


def sectioned(name, src):
    """A cell's code inside R.section(name): an error is recorded and Run All goes on to the save cell."""
    return f'with R.section("{name}"):\n' + "".join("    " + l if l.strip() else l for l in src.splitlines(keepends=True))


def live_cells():
    live = json.load(open(os.path.join(HERE, "SIENNA_live.ipynb")))
    md = ["".join(c["source"]) for c in live["cells"] if c["cell_type"] == "markdown"]
    code = ["".join(c["source"]) for c in live["cells"] if c["cell_type"] == "code"]
    return [("markdown", md[0] + "\n\nEvery result (both races, the automatic run, the monitor's history) is saved by the last cell."),
            ("code", mmb.BOOT), ("code", LIVE_SETUP), ("markdown", md[1]), ("code", sectioned("dashboard", code[1])), ("markdown", md[2]),
            ("code", sectioned("race widget", code[2])),
            ("markdown", "## Automatic run\n\nNormal clips, then a 12 dB fault, then normal again, then one race: recorded."), ("code", LIVE_AUTO),
            ("markdown", md[3]), ("code", LIVE_SAVE)]


def support(full, path, spec, f):
    """support.tar.gz: the full bundle's tree without the overlay and old notebooks, this kit's driver and live module, AD01 fp32, and the
    SIENNA demo files for a bf16 folder."""
    with tarfile.open(full) as t, tarfile.open(path, "w:gz") as sup:
        for m in t.getmembers():
            if m.name in ("SIENNA/overlay/sienna.bit", "SIENNA/overlay/sienna.hwh", "SIENNA/fpga/sw/sienna_pynq.py", "SIENNA/fpga/sw/sienna_live.py") \
               or m.name.endswith((".ipynb", "RUN_SHEET.md")):
                continue
            sup.addfile(m, t.extractfile(m) if m.isfile() else None)
        sup.add(os.path.join(HERE, "sienna_pynq.py"), "SIENNA/fpga/sw/sienna_pynq.py")
        sup.add(os.path.join(HERE, "sienna_live.py"), "SIENNA/fpga/sw/sienna_live.py")
        sup.add(spec["ad01_fp32"], "SIENNA/models/ad01_fp32.tflite")
        if f.get("sienna"):
            sup.add(os.path.join(spec["demo_models"], "sienna_mri.npz"), "SIENNA/models/sienna_mri.npz")
            sup.add(os.path.join(spec["demo_models"], "sienna_mri_slices.npz"), "SIENNA/models/sienna_mri_slices.npz")
            for g in sorted(os.listdir(spec["scans"])):
                if g.endswith(("_raw.png", "_premo.png")):
                    sup.add(os.path.join(spec["scans"], g), "SIENNA/models/scans/" + g)


def folder_readme(f):
    c = f["config"]
    nbs = ["AD01_board_test.ipynb   the full board test of this bitstream: run first (Kernel > Restart & Run All)"]
    nbs.append("SIENNA_mri.ipynb        SIENNA brain-MRI classification (12 scans against the float64 model, scan picker)" if f.get("sienna")
               else "AD01_live_demo.ipynb    the interactive machine-health monitor and the ARM-vs-LAYLA race (booth demo)")
    return (f"{f['dir']}\n{'=' * len(f['dir'])}\n\nPURPOSE: {f['purpose']}\n\n"
            f"Configuration: {c['precision']}, N = {c['N']} (mesh {c['N']}x{c['N']}), T = {c['T']}, {c['lanes']} activation lanes, "
            f"{c['instances']} instance(s), {c['clock']}\n"
            f"Build: {c['luts']} LUTs of the ZCU104's 230,400; timing slack {c['slack']} (estimated Fmax {c['fmax']}); RTL {c['rtl']}\n"
            f"Board status: {'TESTED on the board before: bit-exact' if f['proven'] else 'not run on the board yet'}\n\n"
            "Run, in this order (open this folder in Jupyter):\n" + "".join(f"  {i + 1}. {n}\n" for i, n in enumerate(nbs)) +
            "\nEach notebook writes results_<this folder>_<notebook>_<time>.zip here. Then run ../COLLECT_RESULTS.ipynb.\n")


def top_readme(spec):
    rows = "".join(f"| `{f['dir']}` | {f['config']['precision']} | {f['config']['N']} | {f['config']['instances']} | {f['config']['clock']} | "
                   f"{'yes' if f['proven'] else 'no'} | {f['purpose']} |\n" for f in spec["folders"])
    return f"""# {spec['name']}

One folder per bitstream. The folder name says what it is: precision, mesh size N (N x N), instances, clock; `_PROVEN` = already bit-exact on
this board; `_SIENNA` = runs the SIENNA brain-MRI demo.

| Folder | Precision | N | Instances | Clock | Tested before | Purpose |
|---|---|---|---|---|---|---|
{rows}
## How to run

1. Copy this whole folder to the board (one file: `{spec['name']}.tar.gz`; on the board `tar xzf {spec['name']}.tar.gz`).
2. In Jupyter, open a numbered folder and run its notebooks top to bottom (**Kernel > Restart & Run All**); its README.txt says which, in
   which order. Each notebook loads its own bitstream, so folders can be run in any order. Suggested: `01` first (the proven one, to check the
   board and the setup), then the others.
3. Every notebook writes `results_<folder>_<notebook>_<time>.zip` next to itself, with every number, the printed log and every plot. A failing
   section is recorded with its error and the notebook goes on.
4. At the end, open **`COLLECT_RESULTS.ipynb`** here and run it: it puts every results zip into one `ALL_RESULTS_<time>.zip`. **Send that one
   file back.** It also lists which folders have not been run.

## What is what

- `AD01_board_test.ipynb`: MLPerf Tiny anomaly detection (AD01) on LAYLA: every layer checked bit-exact against the model, software vs fabric
  time, a batch of 40 clips, fault detection (40 faulty / 20 healthy clips), fault severity, power from the board's rails, and for the 2x
  folders the speed-up from 1 to 2 instances.
- `AD01_live_demo.ipynb` (int8 folders): the booth demo: live machine-health monitor with a fault slider, the ARM-vs-LAYLA race; an
  automatic recorded run as well.
- `SIENNA_mri.ipynb` (bf16 folders): SIENNA classifies brain-MRI scans (non-tumor, glioblastoma, metastasis) on LAYLA; every layer's output is
  set beside the model's float64 scores on the ARM; a scan picker for the booth; all 12 scans as a table and a figure.
"""


def main(spec_path, out_dir):
    spec = json.load(open(spec_path))
    top = os.path.join(out_dir, spec["name"])
    if os.path.exists(top):
        shutil.rmtree(top)
    os.makedirs(top)
    test = with_nb_name(mmb.CELLS, "AD01_board_test")
    sienna = with_nb_name(msb.CELLS, "SIENNA_mri")
    live = with_nb_name(live_cells(), "AD01_live_demo")
    for f in spec["folders"]:
        d = os.path.join(top, f["dir"])
        os.makedirs(d)
        with tarfile.open(f["full_bundle"]) as t:
            for m in ("SIENNA/overlay/sienna.bit", "SIENNA/overlay/sienna.hwh"):
                with t.extractfile(m) as src, open(os.path.join(d, os.path.basename(m)), "wb") as dst:
                    shutil.copyfileobj(src, dst)
        support(f["full_bundle"], os.path.join(d, "support.tar.gz"), spec, f)
        json.dump(nb(test), open(os.path.join(d, "AD01_board_test.ipynb"), "w"), indent=1)
        json.dump(nb(sienna if f.get("sienna") else live), open(os.path.join(d, "SIENNA_mri.ipynb" if f.get("sienna") else "AD01_live_demo.ipynb"), "w"),
                  indent=1)
        open(os.path.join(d, "README.txt"), "w").write(folder_readme(f))
        print(f"  {f['dir']}: " + ", ".join(sorted(os.listdir(d))))
    open(os.path.join(top, "README.md"), "w").write(top_readme(spec))
    json.dump(nb([("markdown", "# Collect the results\n\nRun this last: it gathers every folder's results into one file to send back."),
                  ("code", COLLECT)]), open(os.path.join(top, "COLLECT_RESULTS.ipynb"), "w"), indent=1)
    tgz = shutil.make_archive(top, "gztar", out_dir, spec["name"])
    print(f"-> {tgz} ({os.path.getsize(tgz) / 2 ** 20:.1f} MB)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
