"""Autopilot sessions: everything the car saw and decided during one autopilot run, saved for later analysis.

Why: on the track nobody can watch the camera, the planner and the speed at the same time, and "it lost the line
in the second bend" is not enough to fix anything. Every time the autopilot engages, a session folder is created:

    pi/recordings/sessions/<YYYYmmdd-HHMMSS>_<model>_s<safety>/
        meta.json        start time, the full settings, model, safety, software versions
        telemetry.jsonl  ~20 lines per second: state, speed, steering, plan, detection, camera head, obstacle ...
        events.jsonl     what happened (engaged, line lost, obstacle, end of line, user marks ...)
        raw.mp4          the camera (~10 fps), also usable as training data
        overlay.mp4      the "Tracking" view with a HUD (time, state, model, speed, steering, speed limit)
        summary.json     written at the end: duration, how it ended, mean / max speed, max offset, time lost ...

The team downloads the zip from the console and runs tools/session_report.py on a PC to get plots and pictures.

Rules that keep the car safe (the recorder only READS the core's state, it never changes the driving):
* The 50 Hz control loop and the vision thread never touch the disk. They only append to small bounded queues;
  a background writer thread does the JSON encoding, the overlay drawing, the video encoding and the file I/O.
  When the writer cannot keep up (slow SD card), frames are DROPPED and counted, never waited for.
* Disk: videos stop when the SD card has less than `session_min_free_mb` free, everything stops below 60 MB,
  and only the newest `session_keep` sessions are kept.
"""
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections import deque

import cv2
import numpy as np

PI_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SESSIONS_DIR = os.path.join(PI_DIR, "recordings", "sessions")
NAME_RE = re.compile(r"^\d{8}-\d{6}[A-Za-z0-9_.\-]{0,80}$")   # safe folder names only (no "/" and no "..")
FORMAT_VERSION = 1

TELEMETRY_HZ = 20          # telemetry lines per second (the control loop runs at 50 Hz)
FRAME_QUEUE = 6            # frames waiting for the writer; one more is dropped instead of waiting
LINE_QUEUE = 4000          # telemetry / event lines waiting for the writer (~3 minutes of a stalled card)
PREROLL_MAX_FRAMES = 40
DISK_CHECK_S = 5.0
STOP_ALL_FREE_MB = 60      # below this even the telemetry stops (the config file must still fit)
MAX_GAP_REPEAT_S = 2.0     # a frame missing from the video is replaced by the previous one, up to this long
LOST_STATES = ("search", "lost", "memory")

END_TEXT = {
    "user": "stopped by the user",
    "end_of_line": "end of the line reached",
    "line_lost": "line lost",
    "estop": "emergency stop",
    "link_lost": "connection to the console lost",
    "shutdown": "server shut down",
    "other": "autopilot switched off",
}


def _cfg(cfg, key, default=None):
    """A setting that may not exist (another engineer's Param, not merged yet)."""
    try:
        return cfg[key]
    except (KeyError, TypeError):
        return default


def _jsonable(o):
    """json.dumps fallback: numpy numbers / arrays, tuples of them, dataclasses, anything else as text."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist() if o.size <= 64 else f"<array {o.shape}>"
    if hasattr(o, "__dict__"):
        return {k: v for k, v in vars(o).items() if not k.startswith("_") and isinstance(v, (int, float, str, bool))}
    return str(o)


def _dumps(obj):
    return json.dumps(obj, separators=(",", ":"), default=_jsonable)


def _r(x, nd=3):
    try:
        return None if x is None else round(float(x), nd)
    except (TypeError, ValueError):
        return None


def _probe(obj, attrs=("state", "mode", "speed_mps", "moving", "dist_m", "target", "yaw_deg", "pitch_deg")):
    """What another module exposes, without depending on it: its snapshot() if it has one, else known attributes."""
    if obj is None:
        return None
    try:
        snap = getattr(obj, "snapshot", None)
        if callable(snap):
            return snap()
        if isinstance(obj, dict):
            return dict(obj)
        out = {a: getattr(obj, a) for a in attrs if hasattr(obj, a)}
        return {k: v for k, v in out.items() if not callable(v)} or None
    except Exception as e:   # someone else's bug must not stop the telemetry
        return {"error": repr(e)}


def free_mb(path):
    p = path
    while p and not os.path.exists(p):
        p = os.path.dirname(p)
    try:
        return shutil.disk_usage(p or ".").free / 1e6
    except OSError:
        return None


def _versions():
    v = {"format": FORMAT_VERSION, "python": sys.version.split()[0], "opencv": cv2.__version__,
         "numpy": np.__version__, "platform": platform.platform(), "host": platform.node()}
    try:
        out = subprocess.run(["git", "-C", PI_DIR, "describe", "--always", "--dirty", "--tags"],
                             capture_output=True, text=True, timeout=2)
        if out.returncode == 0:
            v["git"] = out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        from .config import CONFIG_VERSION
        v["config"] = CONFIG_VERSION
    except ImportError:
        pass
    return v


def model_name(cfg):
    """Which following model drives: Param auto_model when it exists, else what core.py picks by detector."""
    m = _cfg(cfg, "auto_model")
    if m is None:
        m = "pid" if _cfg(cfg, "vision_mode") == "simple" else "pursuit"
    return str(m)


def _slug(text):
    return re.sub(r"[^A-Za-z0-9\-]+", "-", str(text)).strip("-")[:24] or "x"


class _Stats:
    """Running numbers for summary.json, updated by the control thread at the telemetry rate."""

    def __init__(self):
        self.rows = 0
        self.speed_sum = 0.0
        self.speed_max = 0.0
        self.speed_t = 0.0
        self.off_max = 0.0
        self.off_sum = 0.0
        self.off_n = 0
        self.conf_sum = 0.0
        self.conf_n = 0
        self.lost_s = 0.0
        self.no_line_s = 0.0
        self.state_s = {}
        self.dist_m = 0.0
        self.steer_flips = 0
        self._last_sign = 0
        self.latency_max = 0
        self.limits = {}

    def add(self, row, dt, car_mps):
        self.rows += 1
        sp = abs(row.get("speed") or 0.0)
        self.speed_sum += sp * dt
        self.speed_t += dt
        self.speed_max = max(self.speed_max, sp)
        self.dist_m += sp / 100.0 * car_mps * dt
        st = row.get("state") or "?"
        self.state_s[st] = self.state_s.get(st, 0.0) + dt
        if st in LOST_STATES:
            self.lost_s += dt
        det = row.get("det") or {}
        if det.get("found"):
            off = det.get("offset_cm")
            if off is not None:
                self.off_max = max(self.off_max, abs(off))
                self.off_sum += abs(off)
                self.off_n += 1
            self.conf_sum += det.get("conf") or 0.0
            self.conf_n += 1
        else:
            self.no_line_s += dt
        s = row.get("steer") or 0.0
        sign = 1 if s > 0.15 else -1 if s < -0.15 else 0
        if sign and self._last_sign and sign != self._last_sign:
            self.steer_flips += 1          # left-right-left: weaving
        if sign:
            self._last_sign = sign
        plan = row.get("plan") or {}
        if plan.get("latency") is not None:
            self.latency_max = max(self.latency_max, plan["latency"])
        lim = plan.get("limit")
        if lim:     # "obstacle 32 cm (sonic)" and "obstacle 30 cm (camera)" count as the same reason: "obstacle"
            key = re.sub(r"\(.*?\)|[-+]?\d+(\.\d+)?\s*(cm|m/s|m|%|s)?\b", "", str(lim)).strip(" :,-") or str(lim)
            self.limits[key] = self.limits.get(key, 0.0) + dt

    def as_dict(self):
        return {
            "mean_speed_pct": _r(self.speed_sum / self.speed_t, 1) if self.speed_t else 0.0,
            "max_speed_pct": _r(self.speed_max, 1),
            "distance_m_est": _r(self.dist_m, 2),
            "mean_abs_offset_cm": _r(self.off_sum / self.off_n, 2) if self.off_n else None,
            "max_abs_offset_cm": _r(self.off_max, 2) if self.off_n else None,
            "mean_conf": _r(self.conf_sum / self.conf_n, 3) if self.conf_n else None,
            "time_searching_s": _r(self.lost_s, 2),
            "time_without_line_s": _r(self.no_line_s, 2),
            "time_by_state_s": {k: _r(v, 2) for k, v in sorted(self.state_s.items())},
            "time_by_speed_limit_s": {k: _r(v, 2) for k, v in sorted(self.limits.items(), key=lambda kv: -kv[1])[:8]},
            "steer_reversals": self.steer_flips,
            "max_plan_latency_ms": self.latency_max,
            "telemetry_rows": self.rows,
        }


class _Session:
    """One autopilot run. Producers (control / vision threads) only append to `lines` and `frames`;
    everything else below "writer" belongs to the writer thread."""

    def __init__(self, name, folder, t0, meta, fps, videos, max_s):
        self.name, self.folder, self.t0, self.meta = name, folder, t0, meta
        self.fps, self.videos, self.max_s = fps, videos, max_s
        self.lines = deque()            # ("telemetry" | "events", dict)
        self.frames = deque()           # (ts, frame, res, hud)
        self.frames_in = 0
        self.frames_dropped = 0
        self.lines_dropped = 0
        self.cap = FRAME_QUEUE          # queue size allowed (larger while the pre-roll frames are being written)
        self.stats = _Stats()
        self.state = None
        self.closing = False
        self.end = None                 # {"reason", "text", "t"}
        # writer
        self.opened = False
        self.files = {}
        self.writers = {}
        self.vsize = None
        self.v_t0 = None                # capture time of the first video frame (may be before t0: pre-roll)
        self.vframes = 0
        self.last_imgs = None           # last pictures written, to fill the end of the video
        self.frames_written = 0
        self.video_stop = None          # why the videos stopped early
        self.stopped = None             # why everything stopped early
        self.last_flush = 0.0
        self.last_disk = 0.0
        self.min_free_mb = None


class SessionRecorder:
    """Starts a session when the autopilot engages, ends it on any disengage, writes it in the background."""

    def __init__(self, core, root=None):
        self.core = core
        self.root = root or SESSIONS_DIR
        self._lock = threading.Lock()
        self._cur = None
        self._pending = []              # sessions the writer has not finished (the current one included)
        self._wake = threading.Event()
        self._thread = None
        self._alive = True
        self._pre_frames = deque()      # (ts, frame, res, hud) kept while no session runs: the seconds before engage
        self._pre_rows = deque()
        self._last_frame_t = 0.0
        self._last_row_t = 0.0
        self._seen_event = 0
        self.finished = 0               # sessions completed (the console reloads its list when this changes)
        self.last = None                # short summary of the last finished session
        self.free_mb = None
        self._versions = None

    # -- settings --------------------------------------------------------------------------------------
    def _on(self):
        return bool(_cfg(self.core.cfg, "session_record", True))

    def _fps(self):
        return max(1, int(_cfg(self.core.cfg, "session_fps", 10)))

    def _preroll_n(self):
        return min(PREROLL_MAX_FRAMES, int(float(_cfg(self.core.cfg, "session_preroll_s", 1.5)) * self._fps()))

    def _videos(self):
        v = str(_cfg(self.core.cfg, "session_video", "raw+overlay"))
        return tuple(x for x in ("raw", "overlay") if x in v)

    # -- life of a session (called from the websocket / control threads: no disk access here) -----------
    @property
    def active(self):
        return self._cur is not None

    def start(self, now=None):
        """Autopilot engaged. Builds the session in memory; the writer creates the folder."""
        if not self._on():
            return None
        now = time.time() if now is None else now
        cfg = self.core.cfg
        with self._lock:
            if self._cur is not None:
                return self._cur.name
            model = model_name(cfg)
            safety = _cfg(cfg, "auto_safety")
            base = time.strftime("%Y%m%d-%H%M%S", time.localtime(now)) + \
                f"_{_slug(model)}_s{'NA' if safety is None else _slug(safety)}"
            name, k = base, 2
            taken = {s.name for s in self._pending}
            while name in taken or os.path.exists(os.path.join(self.root, name)):
                name, k = f"{base}-{k}", k + 1
            meta = {"name": name, "start": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now)),
                    "start_epoch": round(now, 3), "model": model, "safety": safety,
                    "auto_speed": _cfg(cfg, "auto_speed"), "detector": _cfg(cfg, "vision_mode"),
                    "camera": getattr(getattr(self.core, "camera", None), "backend", None),
                    "telemetry_hz": TELEMETRY_HZ, "fps": self._fps(), "videos": list(self._videos()),
                    "config": cfg.as_dict()}
            s = _Session(name, os.path.join(self.root, name), now, meta, self._fps(), self._videos(),
                         60.0 * float(_cfg(cfg, "session_max_min", 15)))
            # the seconds before engaging (list() of a deque is atomic: the vision / control threads may append)
            window = float(_cfg(cfg, "session_preroll_s", 1.5)) + 0.3
            pre = [f for f in list(self._pre_frames) if now - window <= f[0] <= now]
            self._pre_frames.clear()
            meta["preroll_s"] = round(now - pre[0][0], 2) if pre else 0.0
            s.frames.extend(pre[-FRAME_QUEUE * 8:])
            s.frames_in = len(s.frames)
            s.cap = FRAME_QUEUE + len(s.frames)
            rows = list(self._pre_rows)
            self._pre_rows.clear()
            for row in rows:
                ts = row.pop("_ts", None)
                if ts is not None and now - window <= ts <= now:
                    row["t"] = round(ts - now, 3)
                    s.lines.append(("telemetry", row))
            s.lines.append(("events", {"t": 0.0, "kind": "session", "text": f"Autopilot engaged ({model}, safety "
                                       f"{'-' if safety is None else safety}). Recording {name}.", "level": "info"}))
            self._seen_event = self._last_event_id()
            self._cur = s
            self._pending.append(s)
        self._ensure_writer()
        self._wake.set()
        return name

    def end(self, reason="user", now=None, text=None):
        """Autopilot off (or it stopped by itself). The writer finishes the files in the background."""
        now = time.time() if now is None else now
        with self._lock:
            s, self._cur = self._cur, None
            if s is None:
                return None
            self._copy_events(s, now)
            t = round(now - s.t0, 3)
            s.end = {"reason": reason, "text": text or END_TEXT.get(reason, reason), "t": t}
            s.lines.append(("events", {"t": t, "kind": "session", "level": "info",
                                       "text": f"Session ended: {s.end['text']}."}))
            s.closing = True
        self._wake.set()
        return s.name

    def mark(self, text="Marked by the user"):
        """A moment the team wants to find again in the report ("here it hesitated")."""
        s = self._cur
        if s is not None:
            s.lines.append(("events", {"t": round(time.time() - s.t0, 3), "kind": "mark", "level": "warn",
                                       "text": str(text)[:200]}))
            return True
        return False

    # -- hooks -----------------------------------------------------------------------------------------
    def on_frame(self, frame, res, now=None):
        """Vision thread, after each processed frame. Never blocks: a full queue drops the frame."""
        s = self._cur
        if s is None and not self._on():
            if self._pre_frames:
                self._pre_frames.clear()
            return
        now = time.time() if now is None else now
        if now - self._last_frame_t < 1.0 / self._fps() - 2e-3 or frame is None:
            return
        self._last_frame_t = now
        ts = getattr(res, "ts", 0.0) or now
        item = (ts, frame, res, self._hud(now))
        if s is not None:
            s.frames_in += 1
            if s.videos and len(s.frames) < s.cap:
                s.frames.append(item)
            elif s.videos:
                s.frames_dropped += 1
        else:
            n = self._preroll_n()
            if n <= 0:
                self._pre_frames.clear()
                return
            self._pre_frames.append(item)
            while len(self._pre_frames) > n:
                self._pre_frames.popleft()
            while self._pre_frames and self._pre_frames[0][0] < ts - n / self._fps() - 0.2:
                self._pre_frames.popleft()          # old frames from before a pause

    def on_tick(self, now):
        """Control thread, end of every 50 Hz tick: telemetry (decimated) and the end of the session."""
        s = self._cur
        core = self.core
        if s is not None and core.mode != "auto":
            self.end(self._why_stopped(s), now)
            return
        if now - self._last_row_t < 1.0 / TELEMETRY_HZ - 2e-3:
            return
        dt = min(now - self._last_row_t, 0.5)
        self._last_row_t = now
        if s is None:
            n = int(float(_cfg(core.cfg, "session_preroll_s", 1.5)) * TELEMETRY_HZ)
            if n > 0 and self._on():
                row = self.row(now)
                row["_ts"] = now
                self._pre_rows.append(row)
                while len(self._pre_rows) > n:
                    self._pre_rows.popleft()
            elif self._pre_rows:
                self._pre_rows.clear()
            return
        row = self.row(now)
        row["t"] = round(now - s.t0, 3)
        s.stats.add(row, dt, float(_cfg(core.cfg, "car_speed_mps", 0.5)))
        if row["state"] != s.state:
            if s.state is not None:
                s.lines.append(("events", {"t": row["t"], "kind": "state", "level": "info",
                                           "text": f"{s.state} -> {row['state']}", "from": s.state, "to": row["state"]}))
            s.state = row["state"]
        self._copy_events(s, now)
        if len(s.lines) < LINE_QUEUE:
            s.lines.append(("telemetry", row))
        else:
            s.lines_dropped += 1

    # -- reading the core (cheap, no locks held for long) ---------------------------------------------
    def _last_event_id(self):
        try:
            ev = list(self.core.events)
            return ev[-1]["id"] if ev else 0
        except Exception:
            return 0

    def _copy_events(self, s, now):
        try:
            events = list(self.core.events)
        except Exception:
            return
        for ev in events:
            if ev.get("id", 0) > self._seen_event:
                self._seen_event = ev["id"]
                s.lines.append(("events", {"t": round(now - s.t0, 3), "kind": ev.get("kind"), "level": ev.get("level"),
                                           "text": ev.get("text"), "src": "core"}))

    def _why_stopped(self, s):
        core = self.core
        if core.estop:
            return "estop"
        if core.auto_state == "end":
            return "end_of_line"
        if core.auto_state == "lost":
            return "line_lost"
        try:
            kinds = [e.get("kind") for e in list(core.events) if e.get("id", 0) > self._seen_event]
        except Exception:
            kinds = []
        if "link" in kinds or not core.link_ok:
            return "link_lost"
        if "end" in kinds:
            return "end_of_line"
        if "lost" in kinds:
            return "line_lost"
        return "other"

    def _hud(self, now):
        c = self.core
        plan = c.plan or {}
        return {"t": now, "state": c.auto_state if c.mode == "auto" else c.mode, "speed": c.speed, "steer": c.steer,
                "limit": plan.get("limit"), "v": plan.get("v"), "model": model_name(c.cfg),
                "safety": _cfg(c.cfg, "auto_safety")}

    def row(self, now):
        """One telemetry line: whatever the core knows right now (other modules' data when they exist)."""
        c = self.core
        r = c.vision.result
        row = {"t": 0.0, "mode": c.mode, "state": c.auto_state if c.mode == "auto" else c.mode,
               "speed": _r(c.speed, 1), "steer": _r(c.steer, 3), "wheels": [_r(w, 1) for w in c.wheels],
               "nitro": bool(c.nitro_active), "blocked": bool(c.blocked), "estop": bool(c.estop), "link": bool(c.link_ok),
               "pan": _r(c.pan, 1), "tilt": _r(c.tilt, 1)}
        plan = c.plan or {}
        if plan:
            p = {}
            for k, v in plan.items():
                if k == "path":
                    continue
                if k == "gaps" and isinstance(v, (list, tuple)):
                    p["gaps"] = len(v)
                elif isinstance(v, (int, float, str, bool, np.generic)) or v is None:
                    p[k] = v
                elif isinstance(v, (list, tuple)) and len(v) <= 8:
                    p[k] = list(v)
            row["plan"] = p
        try:
            path = getattr(r, "path_m", None) or []
            plen = float(np.hypot(*np.diff(np.asarray(path, float), axis=0).T).sum()) if len(path) >= 2 else \
                float(r.z_span[1] - r.z_span[0])
        except Exception:
            plen = 0.0
        row["det"] = {"found": bool(r.found), "usable": bool(c.line_usable), "conf": _r(r.conf, 3),
                      "offset_cm": _r(r.offset_m * 100, 2) if r.metric else None, "err": _r(r.err, 3),
                      "metric": bool(r.metric),
                      "heading": _r(r.heading_deg, 1), "curv": _r(r.curvature, 3), "visible_cm": _r(r.visible_m * 100, 1),
                      "path_cm": _r(plen * 100, 1), "gaps": len(getattr(r, "gaps_m", []) or []),
                      "end_in_view": getattr(r, "end_in_view", None),
                      "clutter": _r(getattr(r, "clutter", 0.0), 3), "glare": _r(getattr(r, "glare_frac", 0.0), 3),
                      "cam_yaw": _r(getattr(r, "cam_yaw_deg", 0.0), 1), "cam_pitch": _r(getattr(r, "cam_pitch_deg", 0.0), 1),
                      "fid": r.frame_id, "age_ms": int(max(0.0, now - r.ts) * 1000) if r.ts else None}
        if not r.found:
            row["det"]["reason"] = r.reason
        try:
            row["obstacle"] = c.obstacle.as_dict()
            sonic = getattr(c, "sonic", None)
            row["obstacle"]["sonic_cm"] = _r(sonic.reading_cm(now), 0) if sonic is not None else None
        except Exception:
            pass
        for key in ("vodo", "gaze"):
            v = _probe(getattr(c, key, None))
            if v is not None:
                row[key] = v
        row["vision"] = {"fps": _r(c.vision.fps, 1), "proc_ms": _r(c.vision.proc_ms, 1), "lat_ms": _r(c.vision.latency_ms, 0)}
        return row

    # -- for the console --------------------------------------------------------------------------------
    def status(self):
        s = self._cur
        out = {"on": self._on(), "active": None, "finished": self.finished, "last": self.last,
               "free_mb": None if self.free_mb is None else round(self.free_mb)}
        if s is not None:
            out["active"] = {"name": s.name, "secs": round(time.time() - s.t0, 1), "frames": s.frames_in,
                             "dropped": s.frames_dropped, "video": bool(s.videos) and s.video_stop is None,
                             "note": s.video_stop or s.stopped}
        return out

    # -- writer thread ----------------------------------------------------------------------------------
    def _ensure_writer(self):
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, daemon=True, name="session-writer")
            self._thread.start()

    def flush(self, timeout=10.0):
        """Wait until every ended session is fully written (tests, shutdown). True when done."""
        t_end = time.time() + timeout
        while time.time() < t_end:
            with self._lock:
                busy = any(s is not self._cur or s.lines or s.frames for s in self._pending)
            if not busy:
                return True
            self._wake.set()
            time.sleep(0.02)
        return False

    def close(self, timeout=5.0):
        if self._cur is not None:
            self.end("shutdown")
        self.flush(timeout)
        self._alive = False
        self._wake.set()

    def _run(self):
        while self._alive:
            with self._lock:
                pending = list(self._pending)
            busy = False
            for s in pending:
                try:
                    busy = self._service(s) or busy
                except Exception as e:     # a writer bug loses the recording, never the car
                    print("session writer error:", repr(e))
                    s.stopped = f"writer error: {e!r}"
                    s.frames.clear()
                    s.lines.clear()
                    if s.closing:
                        self._finish(s)
            if not busy:
                self._wake.wait(0.1)
                self._wake.clear()

    def _service(self, s):
        busy = False
        now = time.time()
        if not s.opened:
            self._open(s)
            busy = True
        if now - s.last_disk > DISK_CHECK_S:
            s.last_disk = now
            self._check_disk(s)
        n = 0
        while s.lines and n < 2000:
            kind, obj = s.lines.popleft()
            f = s.files.get(kind)
            if f is not None and s.stopped is None:
                f.write(_dumps(obj) + "\n")
            n += 1
        busy = busy or n > 0
        for _ in range(2):              # a couple of frames per pass, so the lines never wait long
            if not s.frames:
                break
            ts, frame, res, hud = s.frames.popleft()
            s.cap = max(FRAME_QUEUE, s.cap - 1)
            self._write_frame(s, ts, frame, res, hud)
            busy = True
        if now - s.last_flush > 1.0:
            s.last_flush = now
            for f in s.files.values():
                f.flush()
        if s.closing and not s.lines and not s.frames:
            self._finish(s)
            busy = True
        return busy

    def _open(self, s):
        s.opened = True
        os.makedirs(s.folder, exist_ok=True)
        if self._versions is None:
            self._versions = _versions()
        s.meta["versions"] = self._versions
        self._check_disk(s)
        with open(os.path.join(s.folder, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(s.meta, f, indent=1, default=_jsonable)
        s.files = {"telemetry": open(os.path.join(s.folder, "telemetry.jsonl"), "w", encoding="utf-8"),
                   "events": open(os.path.join(s.folder, "events.jsonl"), "w", encoding="utf-8")}
        self._cleanup()

    def _check_disk(self, s):
        free = free_mb(self.root)
        self.free_mb = free
        if free is None:
            return
        s.min_free_mb = free if s.min_free_mb is None else min(s.min_free_mb, free)
        limit = float(_cfg(self.core.cfg, "session_min_free_mb", 300))
        if free < limit and s.video_stop is None and s.videos:
            s.video_stop = f"videos stopped: only {free:.0f} MB free on the SD card"
            self._close_videos(s)
            s.lines.append(("events", {"t": round(time.time() - s.t0, 3), "kind": "disk", "level": "warn", "text": s.video_stop}))
        if free < STOP_ALL_FREE_MB and s.stopped is None:
            s.stopped = f"recording stopped: only {free:.0f} MB free"

    def _write_frame(self, s, ts, frame, res, hud):
        if s.video_stop is not None or s.stopped is not None or not s.videos:
            return
        if s.v_t0 is None:
            s.v_t0 = ts
            s.meta["video_t0_s"] = round(ts - s.t0, 3)
        if ts - s.v_t0 > s.max_s:
            s.video_stop = f"videos stopped after {s.max_s / 60:.0f} min (session_max_min)"
            s.lines.append(("events", {"t": round(ts - s.t0, 3), "kind": "video", "level": "info", "text": s.video_stop}))
            self._close_videos(s)
            return
        # Keep the video in step with the clock (frame k = time v_t0 + k / fps): a frame that was dropped or not
        # captured is replaced by the previous picture, so the report can find any moment from its time.
        idx = int(round((ts - s.v_t0) * s.fps))
        repeat = min(idx - s.vframes + 1, int(MAX_GAP_REPEAT_S * s.fps))
        if repeat <= 0:
            return
        if s.vsize is None:
            s.vsize = (frame.shape[1], frame.shape[0])
        imgs = {}
        if "raw" in s.videos:
            imgs["raw"] = frame
        if "overlay" in s.videos:
            imgs["overlay"] = self._overlay(s, frame, res, hud)
        self._emit(s, imgs, repeat)
        s.frames_written += 1

    def _emit(self, s, imgs, repeat):
        s.last_imgs = imgs
        for kind, img in imgs.items():
            w = s.writers.get(kind)
            if w is None:
                w = cv2.VideoWriter(os.path.join(s.folder, f"{kind}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), s.fps, s.vsize)
                if not w.isOpened():
                    s.video_stop = "videos stopped: cannot open the video writer"
                    return
                s.writers[kind] = w
            if (img.shape[1], img.shape[0]) != s.vsize:
                img = cv2.resize(img, s.vsize)
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            for _ in range(repeat):
                w.write(img)
        s.vframes += repeat

    def _overlay(self, s, frame, res, hud):
        img = None
        perception = getattr(getattr(self.core, "vision", None), "perception", None)
        if perception is not None:
            try:
                img = perception.render("overlay", frame, res)
            except Exception:
                img = None
        img = frame.copy() if img is None or img is frame else img
        return draw_hud(img, hud, hud["t"] - s.t0)

    def _close_videos(self, s):
        for w in s.writers.values():
            try:
                w.release()
            except cv2.error:
                pass
        s.writers = {}

    def _finish(self, s):
        if s.writers and s.last_imgs and s.end and s.v_t0 is not None:
            # frames dropped at the very end: hold the last picture until the end time, so the video and the
            # telemetry have the same length
            idx_end = int(round((s.t0 + s.end["t"] - s.v_t0) * s.fps))
            repeat = min(idx_end - s.vframes + 1, int(MAX_GAP_REPEAT_S * s.fps))
            if repeat > 0:
                self._emit(s, s.last_imgs, repeat)
        s.last_imgs = None
        self._close_videos(s)
        summary = {"name": s.name, "start": s.meta.get("start"), "model": s.meta.get("model"),
                   "safety": s.meta.get("safety"), "duration_s": s.end["t"] if s.end else None,
                   "end_reason": s.end["reason"] if s.end else "unknown", "end_text": s.end["text"] if s.end else "",
                   "frames_in": s.frames_in, "frames_written": s.frames_written, "frames_dropped": s.frames_dropped,
                   "video_frames": s.vframes, "video_t0_s": s.meta.get("video_t0_s"), "fps": s.fps,
                   "telemetry_dropped": s.lines_dropped, "video_note": s.video_stop, "note": s.stopped,
                   "min_free_mb": _r(s.min_free_mb, 0)}
        summary.update(s.stats.as_dict())
        try:
            if s.opened:
                with open(os.path.join(s.folder, "summary.json"), "w", encoding="utf-8") as f:
                    json.dump(summary, f, indent=1, default=_jsonable)
                with open(os.path.join(s.folder, "meta.json"), "w", encoding="utf-8") as f:
                    json.dump(s.meta, f, indent=1, default=_jsonable)      # now with video_t0_s
        except OSError as e:
            print("session summary error:", repr(e))
        for f in s.files.values():
            try:
                f.close()
            except OSError:
                pass
        s.files = {}
        with self._lock:
            if s in self._pending:
                self._pending.remove(s)
        self.last = {k: summary[k] for k in ("name", "duration_s", "end_reason", "end_text", "mean_speed_pct",
                                             "max_abs_offset_cm", "frames_dropped")}
        self.finished += 1
        self._cleanup()

    def _cleanup(self):
        """Delete the oldest finished sessions beyond session_keep."""
        keep = max(1, int(_cfg(self.core.cfg, "session_keep", 20)))
        with self._lock:
            busy = {s.name for s in self._pending}
        try:
            names = sorted(n for n in os.listdir(self.root) if NAME_RE.match(n) and os.path.isdir(os.path.join(self.root, n)))
        except OSError:
            return
        old = [n for n in names if n not in busy]
        for n in old[:max(0, len(names) - keep)]:
            shutil.rmtree(os.path.join(self.root, n), ignore_errors=True)


def draw_hud(img, hud, t_rel):
    """Top band on the overlay video: time, state, model, speed, steering, what limits the speed."""
    h, w = img.shape[:2]
    band = img[0:44, :]
    band[:] = (band * 0.35).astype(np.uint8)
    state = str(hud.get("state") or "").upper()
    col = {"FOLLOW": (120, 230, 90), "MEMORY": (60, 200, 255), "SEARCH": (40, 170, 255), "LOST": (80, 80, 255),
           "END": (255, 200, 80), "BLOCKED": (60, 140, 255), "CHECKING": (255, 200, 80)}.get(state, (230, 230, 230))
    safety = hud.get("safety")
    cv2.putText(img, f"{t_rel:+6.1f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, state, (88, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
    cv2.putText(img, f"{hud.get('model')}" + ("" if safety is None else f"  safety {safety}"), (max(200, w - 230), 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
    lim = hud.get("limit")
    v = hud.get("v")
    txt = f"speed {hud.get('speed') or 0:5.1f}%  steer {hud.get('steer') or 0:+.2f}" + \
        ("" if v is None else f"  plan {v:.2f} m/s") + ("" if not lim else f"  limit: {lim}")
    cv2.putText(img, txt[:90], (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 235, 255), 1, cv2.LINE_AA)
    return img


# -- reading the sessions folder (server endpoints, report tool) ---------------------------------------------
def session_dir(root, name):
    """Absolute folder of a session, or None when the name is not a safe session name inside root."""
    if not isinstance(name, str) or not NAME_RE.match(name):
        return None
    root = os.path.realpath(root)
    path = os.path.realpath(os.path.join(root, name))
    if os.path.dirname(path) != root or not os.path.isdir(path):
        return None
    return path


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def describe(root, name, active=None):
    folder = os.path.join(root, name)
    summ = _read_json(os.path.join(folder, "summary.json"))
    meta = _read_json(os.path.join(folder, "meta.json")) or {}
    files, size = [], 0
    try:
        for e in os.scandir(folder):
            if e.is_file():
                files.append(e.name)
                size += e.stat().st_size
    except OSError:
        pass
    d = {"name": name, "start": meta.get("start") or name[:15], "model": meta.get("model"), "safety": meta.get("safety"),
         "size_mb": round(size / 1e6, 1), "files": sorted(files), "active": name == active}
    if summ:
        d.update({k: summ.get(k) for k in ("duration_s", "end_reason", "end_text", "mean_speed_pct", "max_speed_pct",
                                           "max_abs_offset_cm", "time_searching_s", "frames_dropped", "distance_m_est")})
    else:
        d["end_reason"] = "recording" if d["active"] else "incomplete"
        d["end_text"] = "recording now" if d["active"] else "not finished (power cut or crash?)"
    return d


def list_sessions(root, active=None):
    try:
        names = [n for n in os.listdir(root) if NAME_RE.match(n) and os.path.isdir(os.path.join(root, n))]
    except OSError:
        return []
    return [describe(root, n, active) for n in sorted(names, reverse=True)]


class _Spool:
    """A write-only file object that keeps what zipfile writes until the response generator takes it."""

    def __init__(self):
        self.buf = bytearray()
        self.pos = 0

    def write(self, b):
        self.buf += b
        self.pos += len(b)
        return len(b)

    def tell(self):
        return self.pos

    def flush(self):
        pass

    def take(self):
        out = bytes(self.buf)
        self.buf.clear()
        return out


def iter_zip(folders, chunk=256 * 1024):
    """Yield a zip of the given session folders piece by piece (never the whole file in memory).
    Videos are stored as they are (already compressed), text files are deflated."""
    spool = _Spool()
    with zipfile.ZipFile(spool, "w") as zf:
        for folder in folders:
            base = os.path.basename(folder.rstrip("/\\"))
            try:
                names = sorted(os.listdir(folder))
            except OSError:
                continue
            for fn in names:
                path = os.path.join(folder, fn)
                if not os.path.isfile(path):
                    continue
                method = zipfile.ZIP_STORED if fn.endswith((".mp4", ".avi", ".jpg", ".png")) else zipfile.ZIP_DEFLATED
                info = zipfile.ZipInfo.from_file(path, f"{base}/{fn}")
                info.compress_type = method
                try:
                    with open(path, "rb") as src, zf.open(info, "w") as dst:
                        while True:
                            data = src.read(chunk)
                            if not data:
                                break
                            dst.write(data)
                            if len(spool.buf) >= chunk:
                                yield spool.take()
                except OSError:
                    continue
                if spool.buf:
                    yield spool.take()
    if spool.buf:
        yield spool.take()
