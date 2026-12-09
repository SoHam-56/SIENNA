"""SIENNA live: a machine-health monitor on the ZCU104 (SIENNA_live.ipynb).

MLPerf Tiny's AD01 autoencoder scores ToyCar sound slices (log-mel, 5 frames x 128 bands) on SIENNA as they "arrive"; a fault slider adds
a whine to the slices (mel bands 40-47 raised by the slider's dB), and the dashboard shows the score live: a health light, a gauge, a
scrolling chart against the threshold, and counters. The anomaly score is SIENNA_demo.ipynb's: the mean squared reconstruction error of
the dequantized input against the dequantized output. A race scores the same clips on the ARM (SIENNA's bit-exact model in software)
and on SIENNA, both measured.

The sound the Play button gives is an illustration, labelled as such: the model scores the real MLPerf Tiny spectrogram slices, and no
raw audio of them ships with MLPerf Tiny, so the player synthesizes a motor hum with a whine whose level follows the slider.

Everything but build_dashboard is plain numpy (testable without a board or ipywidgets); build_dashboard imports ipywidgets and IPython.
"""
import threading
import time
from collections import deque

import numpy as np

BANDS = (40, 48)  # the whine: mel bands 40-47, as SIENNA_demo.ipynb


def whine(x, db, lo=BANDS[0], hi=BANDS[1]):
    """A 640-value slice (5 frames x 128 log-mel bands) with the whine's bands raised by db."""
    f = np.asarray(x, np.float32).reshape(5, 128).copy()
    f[:, lo:hi] += db
    return f.reshape(640)


class Scorer:
    """AD01 anomaly scores of a batch of slices on a backend (None: the bit-exact model on the ARM; a PynqLayer: SIENNA)."""

    def __init__(self, mr, model):
        self.mr, self.model = mr, model
        tin, tout = model["in_tensor"], model["out_tensor"]
        self._din = (int(tin["zp"][0]), float(tin["scale"][0]))
        self._dout = (int(tout["zp"][0]), float(tout["scale"][0]))

    def scores(self, X, backend):
        X = np.atleast_2d(np.asarray(X, np.float32))
        q = self.mr.quantize_input(X, self.model["in_tensor"])
        y, _ = self.mr.execute_int8(self.model, q, backend)
        xin = (np.asarray(q, np.float64).reshape(len(X), -1) - self._din[0]) * self._din[1]
        yo = (np.asarray(y, np.float64).reshape(len(X), -1) - self._dout[0]) * self._dout[1]
        return np.mean((xin - yo) ** 2, axis=1)


class Monitor:
    """The live state: a threshold from normal clips, then batches of clips at the slider's fault level, scored on SIENNA."""

    def __init__(self, scorer, backend, clips, fclk_mhz, batch=8, history=160, seed=7):
        self.scorer, self.hw, self.clips = scorer, backend, np.asarray(clips, np.float32)
        self.fclk_mhz, self.batch = float(fclk_mhz), int(batch)
        self.rng = np.random.default_rng(seed)
        self.hist = deque(maxlen=history)  # (score, flagged)
        self.fault_db = 0.0
        self.n = self.flagged = 0
        self.wall_s = 0.0
        self.cycles = 0
        self.thr = None
        self.t_start = None

    def calibrate(self, n=20):
        """Threshold: mean + 3 standard deviations of the first n normal clips, scored on SIENNA (as SIENNA_demo.ipynb)."""
        s = self.scorer.scores(self.clips[:n], self.hw)
        self.thr = float(s.mean() + 3 * s.std())
        return self.thr

    def step(self):
        """One batch at the current fault level (a +-1 dB spread around it, none at 0): returns its scores."""
        idx = self.rng.integers(0, len(self.clips), self.batch)
        db = self.fault_db
        lv = np.clip(db + self.rng.uniform(-1, 1, self.batch), 0, None) if db > 0 else np.zeros(self.batch)
        X = np.stack([whine(self.clips[i], d) if d > 0 else self.clips[i] for i, d in zip(idx, lv)])
        c0 = getattr(self.hw, "cycles", 0)
        t0 = time.perf_counter()
        s = self.scorer.scores(X, self.hw)
        self.wall_s += time.perf_counter() - t0
        self.cycles += getattr(self.hw, "cycles", 0) - c0
        if self.t_start is None:
            self.t_start = time.perf_counter()
        for v in s:
            f = bool(v > self.thr)
            self.hist.append((float(v), f))
            self.n += 1
            self.flagged += f
        return s

    def stats(self):
        """Counters: clips, the measured clips per second (scoring wall time), faults flagged, cycles and fabric time a clip."""
        per = self.cycles / self.n if self.n else 0.0
        return dict(clips=self.n, flagged=self.flagged, clips_per_s=self.n / self.wall_s if self.wall_s else 0.0,
                    cycles_per_clip=per, fabric_us=per / self.fclk_mhz, fabric_clips_per_s=self.fclk_mhz * 1e6 / per if per else 0.0,
                    last=self.hist[-1][0] if self.hist else None)


# ---- drawing: SVG strings, so a thread can update an HTML widget without a plotting library ----

def svg_strip(hist, thr, w=760, h=220, top=None):
    """The scores as a scrolling chart: blue dots under the threshold, red above, the threshold dashed."""
    vals = [v for v, _ in hist]
    top = top or max([thr * 1.6] + vals)
    n = max(len(hist), 1)
    xs = lambda i: 40 + (w - 50) * i / max(n - 1, 1)
    ys = lambda v: h - 25 - (h - 40) * min(v, top) / top
    pts = "".join(f'<circle cx="{xs(i):.1f}" cy="{ys(v):.1f}" r="3.2" fill="{"#e0452b" if f else "#2f6fdf"}"/>'
                  for i, (v, f) in enumerate(hist))
    line = " ".join(f"{xs(i):.1f},{ys(v):.1f}" for i, (v, _) in enumerate(hist))
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" font-family="sans-serif">'
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>'
            f'<line x1="40" y1="{ys(thr):.1f}" x2="{w - 10}" y2="{ys(thr):.1f}" stroke="#222" stroke-dasharray="6 4"/>'
            f'<text x="{w - 12}" y="{ys(thr) - 6:.1f}" font-size="12" text-anchor="end">threshold {thr:.1f}</text>'
            f'<polyline points="{line}" fill="none" stroke="#9aa5b1" stroke-width="1"/>{pts}'
            f'<text x="10" y="16" font-size="13" fill="#333">anomaly score, last {len(hist)} clips</text>'
            f'<line x1="40" y1="{h - 25}" x2="{w - 10}" y2="{h - 25}" stroke="#bbb"/></svg>')


def svg_gauge(score, thr, w=260, h=160, top=None):
    """A half-dial: green up to the threshold, red beyond; the needle at the latest score."""
    import math
    top = top or thr * 2.0
    cx, cy, r = w / 2, h - 20, min(w / 2 - 15, h - 30)

    def pt(frac, rr):
        a = math.pi * (1 - min(max(frac, 0), 1))
        return cx + rr * math.cos(a), cy - rr * math.sin(a)

    def arc(f0, f1, col):
        (x0, y0), (x1, y1) = pt(f0, r), pt(f1, r)
        return f'<path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 0 1 {x1:.1f},{y1:.1f}" stroke="{col}" stroke-width="16" fill="none"/>'

    ft = thr / top
    nx, ny = pt((score or 0) / top, r - 10)
    lab = "—" if score is None else f"{score:.1f}"
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" font-family="sans-serif">'
            f'{arc(0, ft, "#3aa76d")}{arc(ft, 1, "#e0452b")}'
            f'<line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="#222" stroke-width="4"/>'
            f'<circle cx="{cx}" cy="{cy}" r="7" fill="#222"/>'
            f'<text x="{cx}" y="{cy - 40}" font-size="26" font-weight="700" text-anchor="middle">{lab}</text></svg>')


def html_light(state, sub=""):
    col, txt = {"ok": ("#3aa76d", "HEALTHY"), "fault": ("#e0452b", "FAULT"), "idle": ("#9aa5b1", "STOPPED")}[state]
    return (f'<div style="background:{col};color:white;border-radius:14px;padding:18px 10px;text-align:center;font-family:sans-serif">'
            f'<div style="font-size:34px;font-weight:800;letter-spacing:2px">{txt}</div><div style="font-size:14px">{sub}</div></div>')


def html_counters(st):
    def box(big, small):
        return (f'<div style="display:inline-block;min-width:150px;margin:4px 6px;padding:8px 12px;border:1px solid #ddd;border-radius:10px;'
                f'font-family:sans-serif;text-align:center"><div style="font-size:28px;font-weight:800">{big}</div>'
                f'<div style="font-size:12px;color:#555">{small}</div></div>')
    return ("".join([box(f"{st['clips']:,}", "clips scored on SIENNA"), box(f"{st['clips_per_s']:,.0f}", "clips / s (measured, end to end)"),
                     box(f"{st['flagged']:,}", "faults flagged"), box(f"{st['cycles_per_clip']:,.0f}", "SIENNA cycles / clip"),
                     box(f"{st['fabric_us']:,.1f} µs", "fabric time / clip"),
                     box(f"{st['fabric_clips_per_s']:,.0f}", "clips / s the fabric sustains")]))


# ---- sound: an illustration of a motor with a whine (see the module note) ----

def motor_sound(fault_db, seconds=2.5, sr=16000, seed=3):
    """A motor hum (110 Hz and harmonics, some noise) plus a 3.2 kHz whine at fault_db above silence: int16 samples, rate sr."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    hum = sum(a * np.sin(2 * np.pi * f * t + p) for a, f, p in ((1.0, 110, 0), (0.5, 220, 1), (0.3, 330, 2), (0.15, 440, 3)))
    hum *= 1 + 0.05 * np.sin(2 * np.pi * 7 * t)
    noise = rng.standard_normal(t.size) * 0.08
    g = 0.0 if fault_db <= 0 else 0.02 * 10 ** (fault_db / 20)  # 0 dB slider: no whine; +12 dB: clearly audible
    wh = g * np.sin(2 * np.pi * 3200 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
    s = hum * 0.25 + noise + wh
    return (s / max(1.0, np.max(np.abs(s))) * 0.9 * 32767).astype(np.int16), sr


# ---- the race: the same clips on the ARM and on SIENNA, measured ----

def race(scorer, hw, clips, n=400, batch=40, on_progress=None):
    """Scores n clips (whole batches) on the ARM (bit-exact model, no hardware) and on SIENNA; returns the two wall times and the fabric
    time, and whether the scores agree. on_progress(which, done, n) after each batch."""
    reps = int(np.ceil(n / len(clips)))
    X = np.concatenate([clips] * reps)[:n]
    out = {}
    for which, backend in (("ARM", None), ("SIENNA", hw)):
        c0 = getattr(hw, "cycles", 0)
        t0 = time.perf_counter()
        s = []
        for k in range(0, n, batch):
            s.append(scorer.scores(X[k:k + batch], backend))
            if on_progress:
                on_progress(which, min(k + batch, n), n)
        out[which] = dict(wall_s=time.perf_counter() - t0, scores=np.concatenate(s))
        if backend is hw:
            out[which]["cycles"] = getattr(hw, "cycles", 0) - c0
    out["identical"] = bool(np.array_equal(out["ARM"]["scores"], out["SIENNA"]["scores"]))
    return out


# ---- the dashboard (on the board: ipywidgets, IPython) ----

def build_dashboard(mon):
    """The live monitor: Start/Stop, the fault slider, Play, the light, the gauge, the chart and the counters, updated by a thread."""
    import ipywidgets as W
    from IPython.display import Audio, display

    light, gauge, strip, counters = W.HTML(html_light("idle")), W.HTML(svg_gauge(None, mon.thr)), W.HTML(svg_strip([], mon.thr)), W.HTML(html_counters(mon.stats()))
    slider = W.FloatSlider(value=0.0, min=0.0, max=15.0, step=0.5, description="fault (dB)", continuous_update=True,
                           layout=W.Layout(width="420px"), style={"description_width": "70px"})
    run = W.ToggleButton(value=False, description="Start monitoring", button_style="success", icon="play", layout=W.Layout(width="200px"))
    play = W.Button(description="Hear the machine", icon="volume-up", layout=W.Layout(width="200px"))
    sound = W.Output(layout=W.Layout(height="60px"))
    note = W.HTML('<span style="font-size:11px;color:#777">The sound is an illustration (a synthesized motor hum and whine at the '
                  'slider\'s level); SIENNA scores the real MLPerf Tiny ToyCar spectrogram slices with the whine added.</span>')

    def on_slider(ch):
        mon.fault_db = float(ch["new"])
    slider.observe(on_slider, names="value")

    def on_play(_):
        with sound:
            sound.clear_output(wait=True)
            s, sr = motor_sound(slider.value)
            display(Audio(s, rate=sr, autoplay=True))
    play.on_click(on_play)

    stop = threading.Event()

    def loop():
        while not stop.is_set():
            mon.step()
            st = mon.stats()
            counters.value = html_counters(st)
            if stop.is_set():  # Stop came during the batch: the light is the Stop handler's
                break
            bad = sum(f for _, f in list(mon.hist)[-mon.batch:]) > mon.batch // 2
            light.value = html_light("fault" if bad else "ok", f"fault slider {mon.fault_db:.1f} dB")
            gauge.value = svg_gauge(st["last"], mon.thr)
            strip.value = svg_strip(list(mon.hist), mon.thr)

    worker: list = [None]

    def on_run(ch):
        if ch["new"]:
            run.description, run.button_style, run.icon = "Stop", "danger", "stop"
            stop.clear()
            worker[0] = threading.Thread(target=loop, daemon=True)
            worker[0].start()
        else:
            stop.set()
            if worker[0] is not None:
                worker[0].join(timeout=10)  # its last batch, then the light goes grey for good
            run.description, run.button_style, run.icon = "Start monitoring", "success", "play"
            light.value = html_light("idle")
    run.observe(on_run, names="value")

    top = W.HBox([W.VBox([light, gauge], layout=W.Layout(width="280px")), W.VBox([strip, counters])])
    ctrl = W.HBox([run, slider, play])
    return W.VBox([ctrl, top, sound, note])


def build_race(scorer, hw, clips, fclk_mhz, n=400, batch=40):
    """Two progress bars and a Go button: the same n clips on the ARM and on SIENNA."""
    import ipywidgets as W
    bars = {k: W.IntProgress(value=0, min=0, max=n, description=k, bar_style=s, layout=W.Layout(width="600px"))
            for k, s in (("ARM", "warning"), ("SIENNA", "info"))}
    res = W.HTML()
    go = W.Button(description=f"Race: {n} clips", button_style="primary", icon="flag-checkered")

    def on_go(_):
        for b in bars.values():
            b.value = 0
        res.value = "racing..."
        r = race(scorer, hw, clips, n, batch, lambda k, d, m: setattr(bars[k], "value", d))
        f_ms = r["SIENNA"]["cycles"] / fclk_mhz / 1e3
        res.value = (f'<div style="font-family:sans-serif;font-size:16px">ARM (software, bit-exact model): <b>{r["ARM"]["wall_s"]*1e3:,.0f} ms</b>'
                     f' &nbsp;|&nbsp; SIENNA end to end: <b>{r["SIENNA"]["wall_s"]*1e3:,.0f} ms</b> &nbsp;|&nbsp; SIENNA fabric alone: '
                     f'<b>{f_ms:,.1f} ms</b> &nbsp;|&nbsp; scores identical: <b>{r["identical"]}</b></div>')
    go.on_click(on_go)
    return W.VBox([go, bars["ARM"], bars["SIENNA"], res])
