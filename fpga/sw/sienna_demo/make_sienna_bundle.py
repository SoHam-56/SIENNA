#!/usr/bin/env python3
"""The SIENNA MRI demo bundle for a bf16 bitstream: one folder with the overlay, SIENNA_mri.ipynb and support.tar.gz.

support.tar.gz: the full board bundle's support (driver, model_runner, the bit-exact Python models, wheels) plus the SIENNA model, the demo scans
(model inputs, raw and PREMO images). Correctness is proven by the RTL regressions; on the board SIENNA runs, LAYLA's scores are set beside
the model's own float64 scores on the ARM, with fabric time against the ARM; then all 12 scans as one table and figure; every result, printed
line and figure saved into one zip.

  python3 make_sienna_bundle.py FULL_BUNDLE.tar.gz DEMO_MODELS_DIR SAMPLES_DIR OUT_DIR NAME
"""
import json
import os
import shutil
import sys
import tarfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from make_min_bundle import BOOT  # noqa: E402  the setup cell: unpack the support, the wheels, the results recorder

CELLS = [
    ("markdown", "# SIENNA brain-MRI classification on LAYLA\n\nRun **every cell top to bottom** (Kernel > Restart & Run All). Then use the scan "
                 "picker in section 3. The last cell writes `results_<folder>_SIENNA_mri_<time>.zip` next to this notebook."),
    ("code", BOOT),
    ("code", '''with R.section("overlay"):
    from pynq import Overlay, Clocks
    import model_runner as mr
    import sienna_pynq as sp
    from PIL import Image
    ol = Overlay(os.path.join(HERE, "sienna.bit"))
    sim = sp.PynqLayer(ol, check_exact=False)   # correctness is proven by the RTL regressions; here the board runs the model
    fclk_mhz = Clocks.fclk0_mhz
    FMT = sim.fmt_name
    for k, v in (("format", FMT), ("N", sim.N), ("T", sim.T), ("lanes", sim.lanes)):
        R.add(k, v)
    R.add("fabric clock", round(fclk_mhz, 3), "MHz")
    M = os.path.join(REPO, "models")
    model = mr.load_model(os.path.join(M, "sienna_mri.npz"))
    Z = np.load(os.path.join(M, "sienna_mri_slices.npz"), allow_pickle=False)
    CLASSES = ["Non-tumor", "GBM", "MET"]
    IDS = [str(s) for s in Z["meta_ids"]]

    _check_layer = mr.check_layer
    def _unchecked(sim_, job, y, fmt, fault=None):
        # no per-layer bit-exact model on the ARM (minutes a scan): LAYLA's outputs are used as they come
        return (y, None) if getattr(sim_, "check_exact", True) is False else _check_layer(sim_, job, y, fmt, fault)
    mr.check_layer = _unchecked

    def classify(i, backend=None):
        # scan i through SIENNA: (scores, cycles, wall seconds) on LAYLA, or on the ARM's float64 model with backend None
        c0, t0 = sim.cycles, time.perf_counter()
        y, _ = mr.execute(model, Z["x_test"][i:i + 1].astype(np.float32), backend)
        return np.asarray(y, np.float64).ravel(), sim.cycles - c0, time.perf_counter() - t0

    def show(i, y):
        raw = np.asarray(Image.open(os.path.join(M, "scans", IDS[i] + "_raw.png")))
        pre = np.asarray(Image.open(os.path.join(M, "scans", IDS[i] + "_premo.png")))
        fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.3]})
        for a, im, t in ((ax[0], raw, "MRI slice"), (ax[1], pre, "after PREMO")):
            a.imshow(im, cmap="gray"); a.set_title(t, fontsize=14); a.axis("off")
        ax[2].barh(CLASSES, y, color=["#54A24B", "#E45756", "#4C78A8"]); ax[2].set_xlim(0, 1); ax[2].invert_yaxis()
        k = int(np.argmax(y))
        ax[2].set_title(f"LAYLA: {CLASSES[k]} {y[k]:.2f}   (truth: {CLASSES[int(Z['y_test'][i])]})", fontsize=14)
        for s in ("top", "right"):
            ax[2].spines[s].set_visible(False)
        plt.tight_layout()
        return fig
'''),
    ("code", '''with R.section("1 software on the ARM (float64 model, one scan)"):
    y_sw, _, t_sw = classify(0, None)
    R.add("software time per scan", round(t_sw * 1e3, 1), "ms")
'''),
    ("code", '''with R.section("2 one scan on LAYLA"):
    i = IDS.index("GBM1") if "GBM1" in IDS else 0
    y, cyc, wall = classify(i, sim)
    y_ref = classify(i, None)[0]
    R.add("scan", IDS[i]); R.add("LAYLA class", CLASSES[int(np.argmax(y))])
    R.add("LAYLA scores", np.round(y, 4).tolist()); R.add("float64 model scores (ARM)", np.round(y_ref, 4).tolist())
    R.add("largest score difference, LAYLA vs float64", round(float(np.abs(y - y_ref).max()), 4))
    R.add("cycles", cyc); R.add("fabric time", round(cyc / fclk_mhz / 1e3, 3), "ms"); R.add("wall time", round(wall * 1e3, 1), "ms")
    R.add("speedup over the ARM, fabric", round(t_sw * 1e3 / (cyc / fclk_mhz / 1e3), 1), "x")
    R.add("speedup over the ARM, end to end", round(t_sw / wall, 2), "x")
    R.show(show(i, y), "scan_" + IDS[i])
'''),
    ("markdown", "## 3. Pick a scan\n\nChoose a scan from the list: LAYLA classifies it."),
    ("code", '''with R.section("3 scan picker"):
    try:
        import ipywidgets as w
        from IPython.display import display, clear_output
        out = w.Output()
        pick = w.Dropdown(options=IDS, value=IDS[0], description="scan")
        def on_pick(change):
            with out:
                clear_output(wait=True)
                i = IDS.index(pick.value)
                y, cyc, wall = classify(i, sim)
                R.cur = "3 scan picker"
                R.add(f"{IDS[i]}: class / fabric ms", f"{CLASSES[int(np.argmax(y))]} / {cyc / fclk_mhz / 1e3:.3f}")
                show(i, y); plt.show()
        pick.observe(on_pick, names="value")
        display(pick, out)
        on_pick(None)
    except ImportError:
        print("no ipywidgets on this image: showing scan 0")
        y, cyc, wall = classify(0, sim); show(0, y); plt.show()
'''),
    ("code", '''with R.section("4 all 12 scans"):
    rows = []
    for i, sid in enumerate(IDS):
        y, cyc, wall = classify(i, sim)
        y_ref = classify(i, None)[0]
        rows.append((sid, CLASSES[int(Z["y_test"][i])], CLASSES[int(np.argmax(y))], float(np.max(y)),
                     int(np.argmax(y)) == int(np.argmax(y_ref)), float(np.abs(y - y_ref).max()), cyc, wall))
    with open(os.path.join(R.out, "sienna_scans.csv"), "w") as f:
        f.write("scan,truth,layla,score,same_class_as_float64,max_diff_vs_float64,cycles,fabric_ms,wall_ms\\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.4f},{r[4]},{r[5]:.4f},{r[6]},{r[6] / fclk_mhz / 1e3:.3f},{r[7] * 1e3:.1f}\\n")
    print(f"{'scan':<11}{'truth':<11}{'LAYLA':<11}{'score':>6}  {'=float64':<9}{'max diff':>9}{'cycles':>9}{'fabric ms':>10}{'wall ms':>9}")
    for r in rows:
        print(f"{r[0]:<11}{r[1]:<11}{r[2]:<11}{r[3]:>6.2f}  {str(r[4]):<9}{r[5]:>9.4f}{r[6]:>9}{r[6] / fclk_mhz / 1e3:>10.3f}{r[7] * 1e3:>9.1f}")
    R.add("correct", f"{sum(r[1] == r[2] for r in rows)}/{len(rows)}")
    R.add("same class as the float64 model", f"{sum(r[4] for r in rows)}/{len(rows)}")
    R.add("largest score difference vs float64", round(max(r[5] for r in rows), 4))
    R.add("mean fabric time per scan", round(np.mean([r[6] for r in rows]) / fclk_mhz / 1e3, 3), "ms")
    R.add("mean wall time per scan", round(np.mean([r[7] for r in rows]) * 1e3, 1), "ms")
    fig, ax = plt.subplots(2, 6, figsize=(18, 6.6))
    for a, (i, r) in zip(ax.ravel(), enumerate(rows)):
        a.imshow(np.asarray(Image.open(os.path.join(M, "scans", IDS[i] + "_raw.png"))), cmap="gray"); a.axis("off")
        a.set_title(f"{r[0]}\\nLAYLA: {r[2]} {r[3]:.2f}", fontsize=12, color="#2a7a2a" if r[1] == r[2] else "#c0392b")
    fig.suptitle(f"SIENNA on LAYLA ({FMT}, N={sim.N}): {sum(r[1] == r[2] for r in rows)}/{len(rows)} correct", fontsize=16)
    plt.tight_layout(); R.show(fig, "all_scans")
'''),
    ("code", '''# Save everything: send back the zip this prints (or run ../COLLECT_RESULTS.ipynb at the end).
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


def main(full, demo_models, samples, out_dir, name):
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    drv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sienna_pynq.py")
    with tarfile.open(full) as t:
        for m in ("SIENNA/overlay/sienna.bit", "SIENNA/overlay/sienna.hwh"):
            with t.extractfile(m) as src, open(os.path.join(d, os.path.basename(m)), "wb") as dst:
                shutil.copyfileobj(src, dst)
        with tarfile.open(os.path.join(d, "support.tar.gz"), "w:gz") as sup:
            for m in t.getmembers():
                if m.name in ("SIENNA/overlay/sienna.bit", "SIENNA/overlay/sienna.hwh", "SIENNA/fpga/sw/sienna_pynq.py") or m.name.endswith(".ipynb") \
                   or m.name.endswith("sienna_live.py") or m.name.endswith("RUN_SHEET.md"):
                    continue
                sup.addfile(m, t.extractfile(m) if m.isfile() else None)
            sup.add(drv, "SIENNA/fpga/sw/sienna_pynq.py")
            sup.add(os.path.join(demo_models, "sienna_mri.npz"), "SIENNA/models/sienna_mri.npz")
            sup.add(os.path.join(demo_models, "sienna_mri_slices.npz"), "SIENNA/models/sienna_mri_slices.npz")
            for f in sorted(os.listdir(samples)):
                if f.endswith(("_raw.png", "_premo.png")):
                    sup.add(os.path.join(samples, f), "SIENNA/models/scans/" + f)
    json.dump(notebook(), open(os.path.join(d, "SIENNA_mri.ipynb"), "w"), indent=1)
    z = shutil.make_archive(d, "zip", out_dir, name)
    print(f"{d}: " + ", ".join(f"{f} ({os.path.getsize(os.path.join(d, f)) // 1024} KB)" for f in sorted(os.listdir(d))) + f"\n-> {z}")


if __name__ == "__main__":
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    main(*sys.argv[1:])
