"""Calibration logs: every calibration run leaves a folder the team can send ([C], round 5).

Why: "the smart calibration does not work as intended" - without the pictures and the numbers nobody can tell
whether the tape was not found, a reflection was measured, the solver diverged or an input was wrong. Each smart
calibration, Recalibrate and "Check my setup" writes

    <recordings>/calibration/<YYYYmmdd-HHMMSS>_<kind>/      (<recordings> = the folder next to the car's config)
        meta.json      start time, kind, the user's inputs, the camera (model, sensor mode, crop, field of view),
                       the full settings before the run
        precheck.json  the live pre-check when Start was pressed (+ precheck.jpg)
        views.json     every head pose: servo angles, the band measured (strict and robust), the board corners
        view_NN.jpg    one picture per head pose (640 x 480, JPEG 80: ~30-50 kB)
        solve.json     the solver's inputs (start values, field-of-view prior) and every attempt with its checks
        result.json    the final report, the user's decision (accepted / rejected / automatic / failed), timing
and keeps the newest KEEP folders. tools/calib_replay.py re-runs the solver on such a folder (or its zip) offline.

All disk work is done by ONE background writer thread (a queue): the control loop and the vision thread only hand
over references (frames are never modified after capture). JPEG encoding happens in the writer too.
"""
import json
import math
import os
import queue
import re
import shutil
import threading
import time

import cv2
import numpy as np

NAME_RE = re.compile(r"^\d{8}-\d{6}[A-Za-z0-9_.\-]{0,80}$")
KEEP = 20
JPEG_QUALITY = 80


def default_root(cfg_path=None):
    """<folder of the car's config>/recordings/calibration (pi/recordings/calibration on the car)."""
    base = os.path.dirname(os.path.abspath(cfg_path)) if cfg_path else \
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, "recordings", "calibration")


def jsonable(o):
    """json.dump default: numpy numbers / arrays, tuples, NaN -> None."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if hasattr(o, "as_dict"):
        return o.as_dict()
    return str(o)


def _clean(o):
    """Replace non-finite floats by None (json would write NaN, which browsers and jq refuse)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_clean(json.loads(json.dumps(obj, default=jsonable))), f, indent=1)
    os.replace(tmp, path)


class CalibLog:
    """Owner of the calibration log folders of one car; begin() starts a run's folder."""

    def __init__(self, root, keep=KEEP):
        self.root = root
        self.keep = keep
        self._q = queue.Queue()
        self._thread = None
        self._lock = threading.Lock()
        self.last = None              # name of the newest folder written by this car
        self.errors = 0

    # -- writer thread ---------------------------------------------------------------------------------------
    def _start(self):
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._writer, daemon=True, name="calib-log")
                self._thread.start()

    def _writer(self):
        while True:
            item = self._q.get()
            try:
                kind, path, payload = item
                if kind == "dir":
                    os.makedirs(path, exist_ok=True)
                elif kind == "json":
                    write_json(path, payload)
                elif kind == "jpg":
                    ok, buf = cv2.imencode(".jpg", payload, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                    if ok:
                        with open(path, "wb") as f:
                            f.write(buf.tobytes())
                elif kind == "prune":
                    self._prune()
            except Exception as e:           # a full SD card must not stop the calibration
                self.errors += 1
                print("calibration log:", repr(e))
            finally:
                self._q.task_done()

    def _put(self, *item):
        self._start()
        self._q.put(item)

    def flush(self, timeout=5.0):
        """Wait until everything handed over is on disk (tests, tools)."""
        t_end = time.time() + timeout
        while self._q.unfinished_tasks and time.time() < t_end:
            time.sleep(0.01)
        return not self._q.unfinished_tasks

    def _prune(self):
        names = list_logs(self.root)
        for n in names[self.keep:]:
            shutil.rmtree(os.path.join(self.root, n), ignore_errors=True)

    # -- runs ------------------------------------------------------------------------------------------------
    def begin(self, kind, meta, now=None):
        """A new run folder (created by the writer). Returns a CalibRun."""
        now = time.time() if now is None else now
        base = time.strftime("%Y%m%d-%H%M%S", time.localtime(now)) + "_" + re.sub(r"[^A-Za-z0-9]+", "", kind)[:20]
        name, k = base, 2
        while os.path.exists(os.path.join(self.root, name)) or name == self.last:
            name, k = f"{base}-{k}", k + 1
        folder = os.path.join(self.root, name)
        self.last = name
        self._put("dir", folder, None)
        run = CalibRun(self, name, folder, now)
        run.json("meta.json", dict(meta, name=name, kind=kind, start=time.strftime("%Y-%m-%dT%H:%M:%S",
                                                                                     time.localtime(now))))
        return run


class CalibRun:
    """One calibration run's folder. Every method only queues work for the writer thread."""

    def __init__(self, log, name, folder, t0):
        self.log, self.name, self.folder, self.t0 = log, name, folder, t0
        self.views = []
        self.frames = 0

    def json(self, fname, obj):
        self.log._put("json", os.path.join(self.folder, fname), obj)

    def frame(self, fname, img):
        if img is not None:
            self.frames += 1
            self.log._put("jpg", os.path.join(self.folder, fname), img)

    def view(self, row, img=None):
        """One head pose: its row in views.json (rewritten each time: a cancelled run keeps what it saw)."""
        k = len(self.views)
        row = dict(row, index=k, image=None)
        if img is not None:
            row["image"] = f"view_{k:02d}.jpg"
            self.frame(row["image"], img)
        self.views.append(row)
        self.json("views.json", {"views": self.views})

    def finish(self, result):
        self.json("result.json", dict(result, duration_s=round(time.time() - self.t0, 1)))
        self.log._put("prune", None, None)


# ------------------------------------------------------------------------------------------------ reading logs
def list_logs(root):
    """Folder names of the calibration logs, newest first."""
    try:
        names = [n for n in os.listdir(root) if NAME_RE.match(n) and os.path.isdir(os.path.join(root, n))]
    except OSError:
        return []
    return sorted(names, reverse=True)


def log_dir(root, name):
    """The folder of log `name` (only safe names), or None."""
    if not isinstance(name, str) or not NAME_RE.match(name):
        return None
    path = os.path.join(root, name)
    return path if os.path.isdir(path) else None


def summary(root, name):
    """One line of the list: name, kind, decision, quality, level."""
    folder = log_dir(root, name)
    out = {"name": name}
    for fn in ("meta.json", "result.json"):
        try:
            with open(os.path.join(folder, fn), encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError, TypeError):
            continue
        for k in ("kind", "decision", "quality", "level", "ok", "error"):
            if k in d:
                out[k] = d[k]
    return out


def load_log(folder):
    """Everything in a log folder as a dict {"meta", "views", "solve", "result", "precheck"} (missing -> {})."""
    out = {}
    for key in ("meta", "views", "solve", "result", "precheck"):
        try:
            with open(os.path.join(folder, key + ".json"), encoding="utf-8") as f:
                out[key] = json.load(f)
        except (OSError, ValueError):
            out[key] = {}
    return out


__all__ = ["CalibLog", "CalibRun", "default_root", "list_logs", "log_dir", "load_log", "summary", "write_json",
           "jsonable"]
