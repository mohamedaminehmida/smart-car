"""Turn recorded autopilot sessions into an HTML report (runs on a PC).

    python tools/session_report.py runs.zip                 # the zip downloaded from the console (one or many runs)
    python tools/session_report.py recordings/sessions/20261120-101500_pursuit_s50
    python tools/session_report.py recordings/sessions      # every run in the folder, plus an index comparing them
    python tools/session_report.py runs.zip --out reports --svg

For each run it writes report.html next to the run's files: plots of speed, steering, line offset, detection
quality (confidence, clutter, glare) and the autopilot state against time, the events, the settings that differ
from the defaults, and pictures of the key moments (start, each time the line was lost, obstacles, marks, end)
taken from the overlay video. With several runs, index.html compares them side by side (model, safety, speed, offset),
and groups them by the test preset they started with (Test presets card, car/presets.py; round 5).

Runs recorded with the richer format (detector.jsonl, system.jsonl, round 4) also get: what the detector saw
against time (candidates and their scores, the margin between the chosen line and the next one, alternatives,
evidence, blur, floor limit), the camera exposure / gain / light, the vision time and the control-loop jitter, the
Pi's temperature and throttling, the calibration state and the exact software version, the detector's candidates at
each key moment, and the commands to replay the run with tools/replay.py (links to replay videos found next to it).

Why: the team tests on the track, we fix the code elsewhere. The report shows WHERE and WHY a run went wrong
(e.g. the line got lost right after a bend where the clutter was high and the speed was still 40 %).

Plots use matplotlib when it is installed, else plain SVG (no dependency at all). The pictures need OpenCV
(pip install opencv-python-headless); without it the report has no pictures but everything else.
"""
import argparse
import base64
import html
import io
import json
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))        # pi/ : the defaults of the settings (car/config.py)

try:
    import cv2
except ImportError:          # pictures are optional
    cv2 = None

VIDEO_NAMES = ("overlay.avi", "overlay.mp4", "raw.avi", "raw.mp4")     # AVI since round 4 (crash-safe)
STATE_COLORS = {"follow": "#3ddc97", "memory": "#38e1ff", "search": "#ffb347", "lost": "#ff4d5e", "end": "#9b8cff",
                "blocked": "#ff7b47", "checking": "#d65cff", "manual": "#5d6a85", "idle": "#8b99b5"}
LOSS_STATES = ("search", "lost", "memory")
KEY_EVENT_KINDS = ("lost", "end", "obstacle", "mark", "estop", "link", "blocked", "disk")


# -- loading ---------------------------------------------------------------------------------------------
def read_jsonl(path):
    rows = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:      # a line cut by a power loss
                        pass
    except OSError:
        pass
    return rows


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def is_session(folder):
    return os.path.isfile(os.path.join(folder, "telemetry.jsonl")) or os.path.isfile(os.path.join(folder, "meta.json"))


def safe_extract(zpath, out_dir):
    """Extract a zip, refusing absolute paths and '..' (a zip from anywhere must not write outside out_dir)."""
    out_dir = os.path.abspath(out_dir)
    with zipfile.ZipFile(zpath) as zf:
        for info in zf.infolist():
            target = os.path.abspath(os.path.join(out_dir, info.filename))
            if not target.startswith(out_dir + os.sep) or info.is_dir():
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                while True:
                    data = src.read(1 << 20)
                    if not data:
                        break
                    dst.write(data)
    return out_dir


def find_sessions(root):
    if is_session(root):
        return [root]
    out = []
    for dirpath, dirnames, _ in os.walk(root):
        dirnames.sort()
        for d in dirnames:
            p = os.path.join(dirpath, d)
            if is_session(p):
                out.append(p)
    return sorted(out)


class Session:
    def __init__(self, folder):
        self.folder = folder
        self.name = os.path.basename(os.path.normpath(folder))
        self.meta = read_json(os.path.join(folder, "meta.json")) or {}
        self.summary = read_json(os.path.join(folder, "summary.json")) or {}
        self.rows = read_jsonl(os.path.join(folder, "telemetry.jsonl"))
        self.events = read_jsonl(os.path.join(folder, "events.jsonl"))
        self.det = read_jsonl(os.path.join(folder, "detector.jsonl"))       # [R] richer recording (may be absent)
        self.sys = read_jsonl(os.path.join(folder, "system.jsonl"))
        self.rows.sort(key=lambda r: r.get("t", 0))
        self.det.sort(key=lambda r: r.get("t", 0))
        cfg = self.meta.get("config") or {}
        self.car_mps = float(cfg.get("car_speed_mps") or 0.5)

    def series(self, getter):
        out = []
        for r in self.rows:
            try:
                v = getter(r)
            except (KeyError, TypeError, AttributeError):
                v = None
            out.append(None if v is None else float(v) if not isinstance(v, bool) else float(v))
        return out

    @property
    def t(self):
        return [r.get("t", 0.0) for r in self.rows]

    def has(self, getter):
        """True when the run carries this value and it is not zero all the time (a module that is not there)."""
        vals = [v for v in self.series(getter) if v is not None]
        return bool(vals) and any(abs(v) > 1e-9 for v in vals)

    def state_runs(self):
        """[(t_start, t_end, state)] contiguous runs of the same state."""
        runs, cur, t0 = [], None, None
        prev_t = None
        for r in self.rows:
            st, t = r.get("state"), r.get("t", 0.0)
            if st != cur:
                if cur is not None:
                    runs.append((t0, t, cur))
                cur, t0 = st, t
            prev_t = t
        if cur is not None:
            runs.append((t0, prev_t if prev_t is not None else t0, cur))
        return runs

    def duration(self):
        d = self.summary.get("duration_s")
        if d is None and self.rows:
            d = self.rows[-1].get("t", 0.0)
        return d or 0.0


# -- plots -----------------------------------------------------------------------------------------------
def panels_for(s):
    """(title, unit, [(label, values, colour)], y range or None)"""
    t = s.t
    out = []
    speed = [("speed (%)", s.series(lambda r: r["speed"]), "#3ddc97")]
    if s.has(lambda r: r["plan"]["v"]):
        speed.append(("planned (%)", s.series(lambda r: r["plan"]["v"] / s.car_mps * 100.0), "#9b8cff"))
    if s.has(lambda r: r["vodo"]["speed_mps"]):
        speed.append(("measured, odometry (%)", s.series(lambda r: r["vodo"]["speed_mps"] / s.car_mps * 100.0), "#ffb347"))
    out.append(("Speed", "% of full power", speed, (0, None)))
    out.append(("Steering", "-1 left .. +1 right", [("steering", s.series(lambda r: r["steer"]), "#d65cff")], (-1, 1)))
    if s.has(lambda r: r["det"]["offset_cm"]):
        out.append(("Line offset", "cm, + = line on the right",
                    [("offset", s.series(lambda r: r["det"]["offset_cm"] if r["det"]["found"] else None), "#38e1ff")], None))
    else:
        out.append(("Line error", "-1 .. +1", [("error", s.series(lambda r: r["det"]["err"] if r["det"]["found"] else None),
                                                "#38e1ff")], (-1, 1)))
    q = [("confidence", s.series(lambda r: r["det"]["conf"]), "#3ddc97")]
    if s.has(lambda r: r["det"]["clutter"]):
        q.append(("clutter", s.series(lambda r: r["det"]["clutter"]), "#ffb347"))
    if s.has(lambda r: r["det"]["glare"]):
        q.append(("glare", s.series(lambda r: r["det"]["glare"]), "#ff4d5e"))
    out.append(("Detection quality", "0 .. 1", q, (0, 1.05)))
    if s.has(lambda r: r["det"]["visible_cm"]):
        out.append(("Line seen ahead", "cm", [("visible", s.series(lambda r: r["det"]["visible_cm"]), "#8b99b5"),
                                              ("traced path", s.series(lambda r: r["det"]["path_cm"]), "#38e1ff")], (0, None)))
    if s.has(lambda r: r["obstacle"]["cm"]) or s.has(lambda r: r["obstacle"]["sonic_cm"]):
        out.append(("Obstacle", "cm", [("nearest obstacle", s.series(lambda r: r["obstacle"]["cm"]), "#ff7b47"),
                                       ("distance sensor", s.series(lambda r: r["obstacle"]["sonic_cm"]), "#8b99b5")], (0, None)))
    if s.has(lambda r: r["det"]["cam_yaw"]) or s.has(lambda r: r["det"]["cam_pitch"]):
        out.append(("Camera head", "deg", [("yaw", s.series(lambda r: r["det"]["cam_yaw"]), "#38e1ff"),
                                           ("pitch", s.series(lambda r: r["det"]["cam_pitch"]), "#d65cff")], None))
    return t, out


def event_marks(s):
    return [(e.get("t", 0.0), e.get("kind")) for e in s.events if e.get("kind") in KEY_EVENT_KINDS]


def plot_matplotlib(s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, panels = panels_for(s)
    n = len(panels) + 1
    fig, axes = plt.subplots(n, 1, figsize=(11, 1.9 * n + 0.6), sharex=True,
                             gridspec_kw={"height_ratios": [3] * len(panels) + [1]})
    marks = event_marks(s)
    for ax, (title, unit, series, yr) in zip(axes, panels):
        for label, vals, col in series:
            ax.plot(t, [float("nan") if v is None else v for v in vals], color=col, lw=1.4, label=label)
        ax.set_ylabel(unit, fontsize=8)
        ax.set_title(title, fontsize=10, loc="left")
        if yr:
            ax.set_ylim(bottom=yr[0], top=yr[1])
        ax.grid(alpha=0.25)
        ax.axvline(0, color="#444", lw=0.8)
        for mt, kind in marks:
            ax.axvline(mt, color="#ff4d5e" if kind in ("lost", "estop", "link") else "#999", lw=0.8, ls="--")
        if len(series) > 1:
            ax.legend(fontsize=7, loc="upper right", ncol=len(series))
    ax = axes[-1]
    for a, b, st in s.state_runs():
        ax.axvspan(a, max(b, a + 0.05), color=STATE_COLORS.get(st, "#ccc"))
        if b - a > 0.6:
            ax.text((a + b) / 2, 0.5, st, ha="center", va="center", fontsize=7)
    ax.set_yticks([])
    ax.set_title("Autopilot state", fontsize=10, loc="left")
    ax.set_xlabel("time since the autopilot engaged (s)")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90)
    plt.close(fig)
    return f'<img class="plot" alt="Plots of the run" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def _svg_panel(t, title, unit, series, yr, marks, w=1000, h=150):
    pad_l, pad_r, pad_t, pad_b = 52, 10, 20, 18
    vals = [v for _, vs, _ in series for v in vs if v is not None]
    if not t or not vals:
        return f'<svg viewBox="0 0 {w} 40" class="chart"><text x="4" y="24" class="lbl">{html.escape(title)}: no data</text></svg>'
    lo = min(vals) if not yr or yr[0] is None else yr[0]
    hi = max(vals) if not yr or yr[1] is None else yr[1]
    if hi - lo < 1e-9:
        hi = lo + 1.0
    t0, t1 = min(t), max(t)
    t1 = t1 if t1 > t0 else t0 + 1.0
    X = lambda x: pad_l + (x - t0) / (t1 - t0) * (w - pad_l - pad_r)
    Y = lambda y: pad_t + (1 - (y - lo) / (hi - lo)) * (h - pad_t - pad_b)
    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{html.escape(title)}">',
             f'<text x="4" y="13" class="ttl">{html.escape(title)}</text><text x="{w - 4}" y="13" class="lbl" text-anchor="end">{html.escape(unit)}</text>']
    for frac in (0, 0.5, 1):
        y = lo + frac * (hi - lo)
        parts.append(f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{Y(y):.1f}" y2="{Y(y):.1f}" class="grid"/>'
                     f'<text x="{pad_l - 4}" y="{Y(y) + 4:.1f}" class="lbl" text-anchor="end">{y:.3g}</text>')
    if t0 <= 0 <= t1:
        parts.append(f'<line x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{pad_t}" y2="{h - pad_b}" class="zero"/>')
    for mt, kind in marks:
        cls = "evbad" if kind in ("lost", "estop", "link") else "ev"
        parts.append(f'<line x1="{X(mt):.1f}" x2="{X(mt):.1f}" y1="{pad_t}" y2="{h - pad_b}" class="{cls}"><title>{html.escape(str(kind))} at {mt:.1f} s</title></line>')
    for i, (label, vs, col) in enumerate(series):
        d, pen = [], False
        for x, v in zip(t, vs):
            if v is None:
                pen = False
                continue
            v = min(max(v, lo), hi)
            d.append(f'{"L" if pen else "M"}{X(x):.1f},{Y(v):.1f}')
            pen = True
        parts.append(f'<path d="{" ".join(d)}" fill="none" stroke="{col}" stroke-width="1.5"><title>{html.escape(label)}</title></path>')
        if len(series) > 1:     # legend in the title row (the time axis is along the bottom)
            parts.append(f'<text x="{170 + i * 170}" y="13" class="lbl" style="fill:{col}">&#9632; '
                         f'<tspan style="fill:#5d6a85">{html.escape(label)}</tspan></text>')
    step = next(st for st in (0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600) if (t1 - t0) / st <= 12)
    k = -(-t0 // step) * step
    while k <= t1 + 1e-9:
        parts.append(f'<line x1="{X(k):.1f}" x2="{X(k):.1f}" y1="{h - pad_b}" y2="{h - pad_b + 3}" class="grid"/>'
                     f'<text x="{X(k):.1f}" y="{h - 4}" class="lbl" text-anchor="middle">{k + 0.0:g} s</text>')
        k += step
    parts.append("</svg>")
    return "".join(parts)


def _svg_states(s, w=1000, h=46):
    runs = s.state_runs()
    if not runs:
        return ""
    t0, t1 = runs[0][0], max(r[1] for r in runs)
    t1 = t1 if t1 > t0 else t0 + 1
    X = lambda x: 52 + (x - t0) / (t1 - t0) * (w - 62)
    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart"><text x="4" y="13" class="ttl">Autopilot state</text>']
    for a, b, st in runs:
        x0, x1 = X(a), max(X(b), X(a) + 1)
        parts.append(f'<rect x="{x0:.1f}" y="18" width="{x1 - x0:.1f}" height="20" fill="{STATE_COLORS.get(st, "#ccc")}">'
                     f'<title>{html.escape(str(st))}: {a:.1f}-{b:.1f} s</title></rect>')
        if x1 - x0 > 50:
            parts.append(f'<text x="{(x0 + x1) / 2:.1f}" y="32" class="lbl" text-anchor="middle" style="fill:#0a0f19">{html.escape(str(st))}</text>')
    parts.append("</svg>")
    return "".join(parts)


def plot_svg(s):
    t, panels = panels_for(s)
    marks = event_marks(s)
    return "".join(_svg_panel(t, title, unit, series, yr, marks) for title, unit, series, yr in panels) + _svg_states(s)


# -- pictures of key moments ----------------------------------------------------------------------------
def key_moments(s, limit=12):
    d = s.duration()
    pre = s.summary.get("video_t0_s", s.meta.get("video_t0_s"))
    moments = []
    if pre is not None and pre < -0.3:
        moments.append((pre + 0.05, "before engaging"))
    moments.append((0.0, "autopilot engaged"))
    for a, _, st in s.state_runs():
        if st in LOSS_STATES and a > 0:
            moments.append((max(a - 0.6, 0.0), f"just before: {st}"))
            moments.append((a, f"{st} starts"))
    for e in s.events:
        if e.get("kind") in KEY_EVENT_KINDS:
            moments.append((e.get("t", 0.0), f"{e.get('kind')}: {str(e.get('text', ''))[:60]}"))
    if d:
        moments.append((max(d - 0.15, 0.0), "end: " + str(s.summary.get("end_text", ""))))
    moments.sort(key=lambda m: m[0])
    out = []
    for t, label in moments:
        if out and abs(out[-1][0] - t) < 0.4:
            out[-1] = (out[-1][0], out[-1][1] + "; " + label)
            continue
        out.append((t, label))
    if len(out) > limit:          # keep the first, the last, and the losses first
        must = [out[0], out[-1]]
        rest = sorted(out[1:-1], key=lambda m: 0 if any(k in m[1] for k in ("lost", "search", "mark", "obstacle")) else 1)
        out = sorted(must + rest[:limit - 2], key=lambda m: m[0])
    return out


def contact_sheet(s, width=320):
    if cv2 is None:
        return '<p class="note">Install OpenCV (pip install opencv-python-headless) to see pictures of the key moments.</p>'
    video = next((os.path.join(s.folder, v) for v in VIDEO_NAMES if os.path.isfile(os.path.join(s.folder, v))), None)
    if video is None:
        return '<p class="note">No video in this run (session_video = none, or the SD card was full).</p>'
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(s.summary.get("fps") or s.meta.get("fps") or cap.get(cv2.CAP_PROP_FPS) or 10)
    v0 = s.summary.get("video_t0_s", s.meta.get("video_t0_s")) or 0.0
    tiles = []
    for t, label in key_moments(s):
        idx = int(round((t - v0) * fps))
        if n:
            idx = min(max(idx, 0), n - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        if not ok:
            continue
        h = int(img.shape[0] * width / img.shape[1])
        img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            tiles.append(f'<figure><img alt="{html.escape(label)}" src="data:image/jpeg;base64,{base64.b64encode(buf.tobytes()).decode()}">'
                         f'<figcaption><b>{t:+.1f} s</b> {html.escape(label)}</figcaption></figure>')
    cap.release()
    note = f'<p class="note">From {os.path.basename(video)}. Open the video in VLC to watch the whole run (time 0 of the video = {v0:+.1f} s).</p>'
    return (f'<div class="sheet">{"".join(tiles)}</div>' if tiles else '<p class="note">Could not read the video.</p>') + note


# -- what the detector saw, the Pi's health, replay ([R], round 4) ------------------------------------------
def _col(rows, getter):
    out = []
    for r in rows:
        try:
            v = getter(r)
        except (KeyError, TypeError, IndexError, AttributeError):
            v = None
        out.append(None if v is None else float(v))
    return out


def _any(vals):
    return any(v is not None and abs(v) > 1e-9 for v in vals)


def detector_panels(s):
    """SVG panels from detector.jsonl (one row per camera frame)."""
    d = s.det
    if not d:
        return ""
    t = [r.get("t", 0.0) for r in d]
    marks = event_marks(s)
    best = _col(d, lambda r: r["cands"][0]["s"] if r.get("cands") else None)
    second = _col(d, lambda r: r["cands"][1]["s"] if len(r.get("cands") or []) > 1 else None)
    margin = [None if a is None or b is None else a - b for a, b in zip(best, second)]
    panels = [("Line candidates", "score (higher = more tape-like)",
               [("best", best, "#3ddc97"), ("second", second, "#ffb347"), ("margin best-second", margin, "#9b8cff")],
               None),
              ("Candidates and alternatives", "count",
               [("candidates", _col(d, lambda r: r.get("n_cands")), "#8b99b5"),
                ("alternatives", _col(d, lambda r: len(r["alts"]) if r.get("alts") else 0), "#d65cff"),
                ("line found", _col(d, lambda r: 1.0 if r.get("found") else 0.0), "#38e1ff")], (0, None))]
    quality = [("confidence", _col(d, lambda r: r.get("conf")), "#3ddc97")]
    for key, label, col in (("blur", "blur", "#ff4d5e"), ("clutter", "clutter", "#ffb347"), ("glare", "glare", "#d65cff")):
        vals = _col(d, lambda r, k=key: r.get(k))
        if _any(vals):
            quality.append((label, vals, col))
    panels.append(("Detection quality (every frame)", "0 .. 1", quality, (0, 1.05)))
    floor_v = _col(d, lambda r: r.get("floor_v"))
    if _any(floor_v):
        panels.append(("Floor limit", "image row (above = not floor)", [("floor_limit_v", floor_v, "#ff7b47")], (0, None)))
    ev_keys = sorted({k for r in d for k, v in (r.get("ev") or {}).items() if isinstance(v, (int, float, bool))})
    if ev_keys:
        cols = ("#38e1ff", "#3ddc97", "#ffb347", "#d65cff", "#ff4d5e", "#8b99b5")
        panels.append(("Evidence for the chosen line", "0 .. 1 (true = 1)",
                       [(k, _col(d, lambda r, k=k: (r.get("ev") or {}).get(k)), cols[i % len(cols)])
                        for i, k in enumerate(ev_keys[:6])], None))
    exp = _col(d, lambda r: r["cam"]["exposure_us"] / 1000.0)
    if _any(exp):
        panels.append(("Camera exposure", "ms / gain / lux/100",
                       [("exposure (ms)", exp, "#ffb347"), ("analogue gain", _col(d, lambda r: r["cam"]["again"]), "#38e1ff"),
                        ("light (lux/100)", _col(d, lambda r: r["cam"]["lux"] / 100.0), "#3ddc97")], (0, None)))
    panels.append(("Vision time per frame", "ms", [("vision work", _col(d, lambda r: r.get("ms")), "#9b8cff"),
                                                   ("capture -> start", _col(d, lambda r: r.get("lat")), "#8b99b5")],
                   (0, None)))
    return "".join(_svg_panel(t, title, unit, series, yr, marks) for title, unit, series, yr in panels)


def health_panels(s):
    out = []
    marks = event_marks(s)
    loop = _col(s.rows, lambda r: r["loop"]["dt_max"])
    if _any(loop):
        out.append(_svg_panel(s.t, "Control loop (50 Hz = 20 ms)", "ms", [
            ("longest time between ticks", loop, "#ff7b47"),
            ("longest tick work", _col(s.rows, lambda r: r["loop"]["work_max"]), "#38e1ff")], (0, None), marks))
    if s.sys:
        t = [r.get("t", 0.0) for r in s.sys]
        cpu = _col(s.sys, lambda r: r.get("cpu_c"))
        series = [("CPU temperature (C)", cpu, "#ff4d5e")] if _any(cpu) else []
        series.append(("load (x10)", _col(s.sys, lambda r: r["load"][0] * 10), "#8b99b5"))
        series.append(("recorder queue (lines/100)", _col(s.sys, lambda r: r["queue"]["lines"] / 100.0), "#9b8cff"))
        out.append(_svg_panel(t, "Raspberry Pi", "C / load / queue", series, (0, None), marks))
    return "".join(out)


def health_facts(s):
    sm = s.summary
    h = sm.get("health") or {}
    flags = set(h.get("throttle_flags") or [])
    for r in s.sys:
        flags.update(r.get("flags") or [])
    facts = [("CPU max", _fmt(h.get("cpu_c_max"), " C")),
             ("Throttling", html.escape(", ".join(sorted(flags))) if flags else "none seen"),
             ("Loop: longest gap", _fmt(h.get("loop_dt_ms_max"), " ms")),
             ("Vision: slowest frame", _fmt(h.get("vision_ms_max"), " ms")),
             ("Detector lines", _fmt(sm.get("detector_rows"), "", 0)),
             ("Detector lines dropped", _fmt(sm.get("detector_dropped"), "", 0))]
    return "".join(f'<div class="fact"><small>{k}</small><b>{v}</b></div>' for k, v in facts)


def _det_at(s, t):
    if not s.det:
        return None
    return min(s.det, key=lambda r: abs(r.get("t", 0.0) - t))


def moments_table(s):
    """The detector's view at each key moment: found or why not, its candidates, alternatives, evidence."""
    if not s.det:
        return ""
    rows = []
    for t, label in key_moments(s, limit=16):
        r = _det_at(s, t)
        if r is None:
            continue
        cands = "; ".join(f'{c.get("s")}' + (f' @{c["b"]}' if c.get("b") else "") for c in (r.get("cands") or [])[:4])
        alts = "; ".join(f'{a.get("why", "")} ({a.get("score")})' for a in (r.get("alts") or []))
        ev = ", ".join(f"{k}={v}" for k, v in (r.get("ev") or {}).items())
        found = "line" if r.get("found") else html.escape(str(r.get("why", "none")))
        rows.append(f'<tr><td class="num">{r.get("t", 0):+.2f} s</td><td>{html.escape(label)}</td><td>{found}</td>'
                    f'<td class="num">{_fmt(r.get("conf"), "", 2)}</td><td>{html.escape(cands) or "--"}</td>'
                    f'<td>{html.escape(alts) or "--"}</td><td>{html.escape(ev) or "--"}</td></tr>')
    return ("<table><tr><th>Time</th><th>Moment</th><th>Detector</th><th>Conf</th><th>Candidates (score @ box px)</th>"
            "<th>Alternatives</th><th>Evidence</th></tr>" + "".join(rows) + "</table>")


def calib_html(meta):
    cal = meta.get("calibration") or {}
    vers = meta.get("versions") or {}
    if not cal and not vers:
        return '<p class="note">Not recorded in this run (older format).</p>'
    items = [(k, v) for k, v in cal.items() if k not in ("wizard",)]
    items += [(f"software {k}", v) for k, v in vers.items()]
    items.append(("video format", meta.get("video_format")))
    return "<table>" + "".join(f"<tr><td><code>{html.escape(str(k))}</code></td><td>{html.escape(str(v))}</td></tr>"
                               for k, v in items if v is not None) + "</table>"


def replay_html(s):
    """How to re-run this session with today's detector (tools/replay.py), and links to replays found here."""
    found = sorted(f for f in os.listdir(s.folder) if f.startswith("replay") and f.endswith((".mp4", ".avi", ".json",
                                                                                              ".jsonl", ".html")))
    links = "".join(f'<li><a href="{html.escape(f)}">{html.escape(f)}</a></li>' for f in found)
    cmd = (f"python tools/replay.py {s.folder} --detector tape,simple --video {os.path.join(s.folder, 'replay.mp4')} "
           f"--json {os.path.join(s.folder, 'replay.json')}")
    return (f'<p class="note">Re-run this run through the current detectors (same frames, same settings and head pose; '
            f'add <code>--set key=value</code> to try a change, <code>--pilot hybrid</code> for what a model would have '
            f'commanded):</p><p><code>{html.escape(cmd)}</code></p>'
            + (f"<ul>{links}</ul>" if links else '<p class="note">No replay files next to this run yet.</p>'))


# -- HTML ------------------------------------------------------------------------------------------------
CSS = """
body{font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;background:#f6f7f9;color:#1b2333}
main{max-width:1080px;margin:0 auto;padding:24px 18px 60px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 10px}
.sub{color:#5d6a85;margin:0 0 16px}
.facts{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px}
.fact{background:#fff;border:1px solid #dde2ea;border-radius:8px;padding:8px 10px}.fact small{display:block;color:#5d6a85;font-size:12px}
.fact b{font-size:16px;font-variant-numeric:tabular-nums}
.end-bad{color:#c92a3c}.end-ok{color:#1f8a5b}
.plot{width:100%;background:#fff;border:1px solid #dde2ea;border-radius:8px}
.chart{width:100%;display:block;background:#fff;border:1px solid #dde2ea;border-radius:8px;margin-bottom:6px}
.chart .ttl{font:600 12px system-ui;fill:#1b2333}.chart .lbl{font:10.5px system-ui;fill:#5d6a85}
.chart .grid{stroke:#e8ebf0}.chart .zero{stroke:#888;stroke-width:1}.chart .ev{stroke:#999;stroke-dasharray:4 3}.chart .evbad{stroke:#ff4d5e;stroke-dasharray:4 3}
table{border-collapse:collapse;width:100%;background:#fff;border:1px solid #dde2ea;font-size:13px}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid #eef0f4;vertical-align:top}th{background:#f0f2f6;font-weight:600}
td.num{font-variant-numeric:tabular-nums;text-align:right}
.sheet{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px}
figure{margin:0;background:#fff;border:1px solid #dde2ea;border-radius:8px;overflow:hidden}figure img{width:100%;display:block}
figcaption{padding:6px 8px;font-size:12.5px}
.note{color:#5d6a85;font-size:12.5px}.legend span{display:inline-block;padding:1px 8px;border-radius:99px;margin:0 4px 4px 0;font-size:12px}
code{background:#eef0f4;padding:1px 4px;border-radius:4px}
"""

GOOD_ENDS = ("end_of_line", "user")


def _or(v, default):
    return default if v is None else v


def _fmt(v, unit="", nd=1):
    if v is None:
        return "--"
    if isinstance(v, (int, float)):
        return f"{v:.{nd}f}{unit}"
    return f"{v}{unit}"


def config_diff(meta):
    cfg = meta.get("config") or {}
    try:
        from car.config import PARAMS
    except Exception:
        return None
    rows = []
    for p in PARAMS:
        if p.key in cfg and cfg[p.key] != p.default:
            if isinstance(p.default, float) and isinstance(cfg[p.key], (int, float)) and abs(cfg[p.key] - p.default) < 1e-9:
                continue
            rows.append((p.group, p.label, p.key, cfg[p.key], p.default))
    return rows


def session_html(s, use_svg=False):
    sm, meta = s.summary, s.meta
    end = sm.get("end_reason", "unknown")
    if use_svg:
        plots = plot_svg(s)
    else:
        try:
            plots = plot_matplotlib(s)
        except ImportError:
            plots = plot_svg(s)
    facts = [
        ("How it ended", f'<span class="{"end-ok" if end in GOOD_ENDS else "end-bad"}">{html.escape(str(sm.get("end_text") or end))}</span>'),
        ("Duration", _fmt(s.duration(), " s")),
        ("Model", html.escape(str(meta.get("model", "?")))),
        ("Preset", html.escape(preset_label(meta))),          # [U] test presets
        ("Safety", html.escape(str(_or(meta.get("safety"), "--")))),
        ("Cruise setting", _fmt(meta.get("auto_speed"), " %", 0)),
        ("Mean speed", _fmt(sm.get("mean_speed_pct"), " %")),
        ("Max speed", _fmt(sm.get("max_speed_pct"), " %")),
        ("Distance (estimate)", _fmt(sm.get("distance_m_est"), " m", 2)),
        ("Mean offset", _fmt(sm.get("mean_abs_offset_cm"), " cm")),
        ("Max offset", _fmt(sm.get("max_abs_offset_cm"), " cm")),
        ("Time searching", _fmt(sm.get("time_searching_s"), " s")),
        ("Time without a line", _fmt(sm.get("time_without_line_s"), " s")),
        ("Steering reversals", _fmt(sm.get("steer_reversals"), "", 0)),
        ("Mean confidence", _fmt(sm.get("mean_conf"), "", 2)),
        ("Frames dropped", _fmt(sm.get("frames_dropped"), "", 0)),
        ("Detector", html.escape(str(meta.get("detector", "?")))),
    ]
    fact_html = "".join(f'<div class="fact"><small>{k}</small><b>{v}</b></div>' for k, v in facts)
    limits = sm.get("time_by_speed_limit_s") or {}
    lim_html = ", ".join(f"{html.escape(k)} {v:.1f} s" for k, v in limits.items()) or "--"
    states = sm.get("time_by_state_s") or {}
    st_html = "".join(f'<span style="background:{STATE_COLORS.get(k, "#ddd")}">{html.escape(k)} {v:.1f} s</span>' for k, v in states.items())
    ev_rows = "".join(f'<tr><td class="num">{e.get("t", 0):+.2f} s</td><td>{html.escape(str(e.get("kind", "")))}</td>'
                      f'<td>{html.escape(str(e.get("text", "")))}</td></tr>' for e in s.events)
    diff = config_diff(meta)
    if diff is None:
        diff_html = '<p class="note">Run this tool from the repository (pi/tools) to compare the settings with the defaults.</p>'
    elif not diff:
        diff_html = '<p class="note">All settings at their defaults.</p>'
    else:
        diff_html = "<table><tr><th>Group</th><th>Setting</th><th>Value</th><th>Default</th></tr>" + "".join(
            f"<tr><td>{html.escape(g)}</td><td>{html.escape(l)} <code>{html.escape(k)}</code></td><td>{html.escape(str(v))}</td>"
            f"<td>{html.escape(str(d))}</td></tr>" for g, l, k, v, d in diff) + "</table>"
    notes = [x for x in (sm.get("video_note"), sm.get("note")) if x]
    if not sm:
        notes.append("No summary.json: the run did not finish properly (power cut or crash?). The data up to the cut are shown.")
    elif end == "unfinished":
        notes.append("The program stopped while recording (killed, crashed or power cut): the summary was rebuilt from "
                     "what was saved when the recorder started again.")
    if s.det:
        det_html = ("<h2>What the detector saw</h2><p class=\"note\">From detector.jsonl: one line per camera frame. "
                    "A small margin between the best and the second candidate = the detector hesitated (reflection?)."
                    "</p>" + detector_panels(s) + "<h3>The detector at the key moments</h3>" + moments_table(s))
    else:
        det_html = ""
    vers = meta.get("versions") or {}
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Run {html.escape(s.name)}</title><style>{CSS}</style></head><body><main>
<h1>Autopilot run {html.escape(str(meta.get("start", s.name)))}</h1>
<p class="sub">{html.escape(s.name)}; software {html.escape(str(vers.get("git", "?")))}; camera {html.escape(str(meta.get("camera", "?")))}</p>
{"".join(f'<p class="note"><b>Note:</b> {html.escape(n)}</p>' for n in notes)}
<div class="facts">{fact_html}</div>
<p class="note">Speed limited by: {lim_html}</p>
<div class="legend">{st_html}</div>
<h2>Against time</h2>
<p class="note">Time 0 = autopilot engaged (negative = the seconds kept before). Dashed lines = events (red: line lost, stop, link).</p>
{plots}
<h2>Key moments</h2>
{contact_sheet(s)}
{det_html}
<h2>Health of the car's computer</h2>
<div class="facts">{health_facts(s)}</div>
{health_panels(s)}
<h2>Events</h2>
<table><tr><th>Time</th><th>Kind</th><th>What happened</th></tr>{ev_rows}</table>
{preset_html(meta)}
<h2>Settings that differ from the defaults</h2>
{diff_html}
<h2>Camera calibration and software</h2>
{calib_html(meta)}
<h2>Replay</h2>
{replay_html(s)}
</main></body></html>"""


# -- test presets [U] (car/presets.py): runs tagged with the presets they started with -------------------------------
NO_PRESET = "my settings (no preset)"
END_SHORT = {"end_of_line": "end of line", "user": "stopped by you", "line_lost": "line lost", "estop": "e-stop",
             "link_lost": "link lost", "unfinished": "unfinished", "other": "switched off"}


def preset_label(meta):
    p = meta.get("preset")
    return str(p.get("name") or p.get("id")) if isinstance(p, dict) and (p.get("name") or p.get("id")) else NO_PRESET


def preset_html(meta):
    """What the run's presets changed, against the team's own settings ("mine -> preset")."""
    p = meta.get("preset")
    if not isinstance(p, dict):
        return ""
    rows = []
    for item in p.get("presets") or [p]:
        for k, ab in (item.get("changed") or {}).items():
            a, b = (ab + [None, None])[:2] if isinstance(ab, list) else (None, ab)
            rows.append(f"<tr><td>{html.escape(str(item.get('name', '')))}</td><td><code>{html.escape(k)}</code></td>"
                        f"<td>{html.escape(str(a))}</td><td>{html.escape(str(b))}</td></tr>")
    plan = p.get("test_plan")
    note = (f'<p class="note">Test plan {html.escape(str(plan.get("plan")))}, run {plan.get("step")} of '
            f'{plan.get("of")}.</p>' if isinstance(plan, dict) else "")
    table = ("<table><tr><th>Preset</th><th>Setting</th><th>Your value</th><th>In this run</th></tr>" + "".join(rows)
             + "</table>") if rows else '<p class="note">The preset changed nothing (your settings already had its values).</p>'
    return f"<h2>Test preset: {html.escape(preset_label(meta))}</h2>{note}{table}"


def _mean(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else None


def preset_groups(sessions):
    """One row per preset (in the order first seen): how its runs went, to compare presets at a glance."""
    groups = {}
    for s in sessions:
        groups.setdefault(preset_label(s.meta), []).append(s)
    rows = []
    for label, runs in groups.items():
        sm = [r.summary for r in runs]
        dur = sum(r.duration() for r in runs)
        states = {}
        for x in sm:
            for k, v in (x.get("time_by_state_s") or {}).items():
                states[k] = states.get(k, 0.0) + (v or 0.0)
        follow = states.get("follow", 0.0)
        search = sum(states.get(k, 0.0) for k in ("search", "memory", "look", "lost"))
        no_line = sum(x.get("time_without_line_s") or 0.0 for x in sm)
        ends = {}
        for x in sm:
            e = x.get("end_reason", "unfinished")
            ends[e] = ends.get(e, 0) + 1
        offs = [x.get("max_abs_offset_cm") for x in sm if isinstance(x.get("max_abs_offset_cm"), (int, float))]
        rows.append({"preset": label, "runs": len(runs), "duration_s": dur,
                     "mean_speed_pct": _mean([x.get("mean_speed_pct") for x in sm]),
                     "max_offset_cm": max(offs) if offs else None,
                     "mean_offset_cm": _mean([x.get("mean_abs_offset_cm") for x in sm]),
                     "follow_s": follow, "search_s": search, "no_line_s": no_line,
                     "steer_reversals": _mean([x.get("steer_reversals") for x in sm]),
                     "ends": ends, "good_ends": sum(n for e, n in ends.items() if e in GOOD_ENDS)})
    return rows


def _pct(part, whole):
    return f" ({100.0 * part / whole:.0f} %)" if whole and whole > 0 else ""


def preset_table(sessions):
    rows = preset_groups(sessions)
    if len(rows) < 2 and all(r["preset"] == NO_PRESET for r in rows):
        return ""
    out = []
    for r in rows:
        ends = ", ".join(f"{n} {END_SHORT.get(e, e)}" for e, n in sorted(r["ends"].items(), key=lambda kv: -kv[1]))
        cls = "end-ok" if r["good_ends"] == r["runs"] else "end-bad" if r["good_ends"] == 0 else ""
        d = r["duration_s"]
        out.append(f'<tr><td><b>{html.escape(r["preset"])}</b></td><td class="num">{r["runs"]}</td>'
                   f'<td class="{cls}">{html.escape(ends)}</td><td class="num">{_fmt(r["mean_speed_pct"], " %")}</td>'
                   f'<td class="num">{_fmt(r["max_offset_cm"], " cm")}</td><td class="num">{_fmt(r["mean_offset_cm"], " cm")}</td>'
                   f'<td class="num">{_fmt(r["follow_s"], " s")}{_pct(r["follow_s"], d)}</td>'
                   f'<td class="num">{_fmt(r["search_s"], " s")}{_pct(r["search_s"], d)}</td>'
                   f'<td class="num">{_fmt(r["no_line_s"], " s")}{_pct(r["no_line_s"], d)}</td>'
                   f'<td class="num">{_fmt(r["steer_reversals"], "", 1)}</td></tr>')
    return ("<h2>By test preset</h2><p class=\"note\">Runs grouped by the presets they started with (Test presets card). "
            "Mean speed and offsets are averaged over the runs, the max offset is the worst run; times are summed "
            "(share of the total driving time). Searching = searching, driving on memory, looking or lost; "
            "no line = no detection at all.</p>"
            "<table><tr><th>Preset</th><th>Runs</th><th>How they ended</th><th>Mean speed</th><th>Max offset</th>"
            "<th>Mean offset</th><th>Following</th><th>Searching</th><th>No line</th><th>Steering reversals / run</th></tr>"
            + "".join(out) + "</table><h2>Every run</h2>")


def index_html(sessions, base):
    rows = []
    for s in sessions:
        sm, meta = s.summary, s.meta
        end = sm.get("end_reason", "unfinished")
        link = os.path.relpath(os.path.join(s.folder, "report.html"), base).replace(os.sep, "/")
        rows.append(f'<tr><td><a href="{html.escape(link)}">{html.escape(str(meta.get("start", s.name)))}</a></td>'
                    f'<td>{html.escape(preset_label(meta))}</td>'
                    f'<td>{html.escape(str(meta.get("model", "?")))}</td><td class="num">{html.escape(str(_or(meta.get("safety"), "--")))}</td>'
                    f'<td class="num">{_fmt(s.duration(), " s")}</td>'
                    f'<td class="{"end-ok" if end in GOOD_ENDS else "end-bad"}">{html.escape(str(sm.get("end_text") or end))}</td>'
                    f'<td class="num">{_fmt(sm.get("mean_speed_pct"), " %")}</td><td class="num">{_fmt(sm.get("max_abs_offset_cm"), " cm")}</td>'
                    f'<td class="num">{_fmt(sm.get("mean_abs_offset_cm"), " cm")}</td><td class="num">{_fmt(sm.get("time_searching_s"), " s")}</td>'
                    f'<td class="num">{_fmt(sm.get("steer_reversals"), "", 0)}</td><td class="num">{_fmt(sm.get("distance_m_est"), " m", 2)}</td></tr>')
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Autopilot runs</title><style>{CSS}</style></head><body><main>
<h1>Autopilot runs</h1><p class="sub">{len(sessions)} runs. Compare the presets, models and safety settings; open a run for its plots and pictures.</p>
{preset_table(sessions)}
<table><tr><th>Run</th><th>Preset</th><th>Model</th><th>Safety</th><th>Duration</th><th>Ended</th><th>Mean speed</th><th>Max offset</th>
<th>Mean offset</th><th>Searching</th><th>Steering reversals</th><th>Distance</th></tr>{"".join(rows)}</table>
</main></body></html>"""


def build(path, out=None, use_svg=False):
    """Make the reports; returns the list of HTML files written (the index first when there are several runs)."""
    path = os.path.abspath(path)
    if zipfile.is_zipfile(path):
        out = out or os.path.splitext(path)[0] + "_report"
        root = safe_extract(path, out)
    else:
        root = path
    sessions = [Session(f) for f in find_sessions(root)]
    written = []
    for s in sessions:
        target = os.path.join(s.folder, "report.html")
        with open(target, "w", encoding="utf-8") as f:
            f.write(session_html(s, use_svg))
        written.append(target)
    if len(sessions) > 1:
        base = root if not is_session(root) else os.path.dirname(root)
        idx = os.path.join(base, "index.html")
        with open(idx, "w", encoding="utf-8") as f:
            f.write(index_html(sessions, base))
        written.insert(0, idx)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="a session folder, a folder of sessions, or a zip downloaded from the console")
    ap.add_argument("--out", help="where to extract a zip (default: next to it, <name>_report/)")
    ap.add_argument("--svg", action="store_true", help="plain SVG plots even if matplotlib is installed")
    args = ap.parse_args(argv)
    written = build(args.path, args.out, args.svg)
    if not written:
        print("No session found (a session folder has meta.json and telemetry.jsonl).")
        return 1
    for w in written:
        print(w)
    return 0


if __name__ == "__main__":
    sys.exit(main())
