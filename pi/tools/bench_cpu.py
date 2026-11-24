"""CPU benchmark of the car's software: run it ON THE PI and paste back the last line.

    cd pi
    python tools/bench_cpu.py                     # real videos + simulator, about 1-2 minutes on a Pi 4
    python tools/bench_cpu.py --quick             # 2 videos, 8 s of simulator
    python tools/bench_cpu.py --compare           # also the full slow path (Param vision_fast off): speed-up
    python tools/bench_cpu.py --set tape_proc_height=240 --json bench.json

Why: the dev container is "about 3x faster than the Pi" - a guess. At 0.3 m/s every 100 ms of vision is 3 cm of
travel without a new look at the line, plus the latency; the control tick has 20 ms. This prints the REAL numbers.

1. Recorded real videos (pi/tests/data/real/sessions/*/raw.mp4, 640x480, or --video FILE): every frame goes through
   what the vision thread does on the car, with the session's own settings and head angles (as tools/replay.py)
   and the car's recorded motion (so the "does it move like the floor?" check runs too):
       capture     copy + colour conversion of the camera buffer (picamera2 gives a fresh array per frame)
       odometry    visual odometry (speed from the floor)
       perception  floor limit, tape detector stage by stage (tape.*), the rest of Perception.process
       obstacles   camera obstacle detection (on one frame in 3 on the car: the mean is per frame)
       draw / jpeg the console's tracking view and its JPEG (only while a console shows it)
2. The simulator (car/simcar.py SimStepper: the real CarCore on a simulated car, autopilot on an s-curve with
   reflections, 10 fps): the 50 Hz control tick stage by stage, the vision step, and the console's state message
   (snapshot(), 20 Hz in the web server's thread).
Printed: mean and 95th percentile (ms) of each stage, frames per second the vision can reach, and ONE summary line
starting with "BENCH" - paste that line back to the team.
"""
import argparse
import glob
import json
import os
import platform
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PI = os.path.dirname(HERE)
sys.path.insert(0, PI)
sys.path.insert(0, HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from car.camera import to_bgr  # noqa: E402
from car import cpu_timing  # noqa: E402
from car.cpu_timing import Laps  # noqa: E402
from car.ground_motion import MotionHistory  # noqa: E402
from car.odometry import VisualOdometry  # noqa: E402
from car.perception import Perception  # noqa: E402

OBSTACLE_EVERY = 3          # as core.OBSTACLE_EVERY
JPEG_QUALITY = 78           # as core.Vision._encode


def machine():
    """A short name of the computer: the Pi's model when it is one."""
    try:
        with open("/proc/device-tree/model", "rb") as f:
            name = f.read().decode("ascii", "ignore").strip("\x00 \n")
            if name:
                return name.replace("Raspberry Pi", "Pi").replace(" Model ", " ").replace(" Rev ", " r")
    except OSError:
        pass
    return f"{platform.machine()} {os.cpu_count()} cpu"


class Stats:
    """Per-stage samples (ms) -> mean / p95 table."""

    def __init__(self):
        self.rows = []

    def add(self, laps):
        self.rows.append(dict(laps))

    def keys(self):
        seen = []
        for r in self.rows:
            for k in r:
                if k not in seen:
                    seen.append(k)
        return seen

    def series(self, key):
        return np.array([r.get(key, 0.0) for r in self.rows], float)

    def total(self, keys=None):
        keys = keys or self.keys()
        return np.array([sum(r.get(k, 0.0) for k in keys) for r in self.rows], float)

    def summary(self):
        return {k: {"mean": round(float(self.series(k).mean()), 2), "p95": round(float(np.percentile(self.series(k), 95)), 2)}
                for k in self.keys()}

    def table(self, title, total_keys=None, indent="  "):
        if not self.rows:
            return f"{title}: no samples"
        tot = self.total(total_keys)
        lines = [f"{title} ({len(self.rows)} samples)", f"{indent}{'stage':<26}{'mean ms':>9}{'p95 ms':>9}{'share':>7}"]
        for k in self.keys():
            s = self.series(k)
            share = 100.0 * s.mean() / max(tot.mean(), 1e-9) if (total_keys is None or k in total_keys) else None
            lines.append(f"{indent}{k:<26}{s.mean():9.2f}{np.percentile(s, 95):9.2f}"
                         + (f"{share:6.0f}%" if share is not None else "      -"))
        lines.append(f"{indent}{'TOTAL':<26}{tot.mean():9.2f}{np.percentile(tot, 95):9.2f}")
        return "\n".join(lines)


# ================================================================================ 1. real videos
def load_sessions(paths, limit_frames):
    import replay                                       # tools/replay.py: session loading, settings, head pose
    out = []
    for folder in paths:
        s = replay.load_session(folder)
        frames = [f for f in s["frames"] if f is not None][:limit_frames or None]
        if frames:
            s["frames"] = frames
            out.append(s)
    return out


def motion_from_telemetry(session):
    """The car's recorded motion (wheel power, steering, measured speed) as the MotionHistory the core fills."""
    hist = MotionHistory(keep_s=1e9)
    for row in session["telemetry"]:
        if row.get("t") is None:
            continue
        t = session["epoch"] + float(row["t"])
        wheels = row.get("wheels") or [0.0, 0.0]
        v = (row.get("vodo") or {}).get("speed_mps")
        hist.record(t, (float(wheels[0]) + float(wheels[1])) / 2.0, float(row.get("steer") or 0.0), v, t)
    return hist


def bench_video(session, overrides, console=True):
    import replay
    cfg = replay.make_config((session["meta"] or {}).get("config"), overrides, "tape")
    per = Perception(cfg)
    hist = replay.servo_history(session)
    if hist.t:
        replay.install_pose(per, cfg, hist)
    per.motion = motion_from_telemetry(session)
    vodo = VisualOdometry(cfg)
    times = replay.session_times(session)
    stats = Stats()
    found = 0
    for k, raw in enumerate(session["frames"]):
        ts = times[k]
        laps = Laps()
        frame = to_bgr(np.array(raw, copy=True))
        laps.lap("capture")
        vodo.process(frame, ts, per)
        laps.lap("odometry")
        res = per.process(frame, ts, k)
        laps.restart()
        for name, ms in (res.debug.get("ms") or {}).items():
            laps["perception." + name] = ms
        found += bool(res.found)
        if k % OBSTACLE_EVERY == 0 and cfg["obstacle_camera"]:
            per.obstacles(frame, res, ts)
            laps.lap("obstacles (1 in 3)")
        else:
            laps["obstacles (1 in 3)"] = 0.0
        if console:
            img = per.render("overlay", frame, res)
            laps.lap("draw overlay (console)")
            cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            laps.lap("jpeg overlay (console)")
        stats.add(laps)
    return stats, found


# ================================================================================ 2. simulator: tick + vision step
def _timed(store, key, fn):
    def wrapper(*a, **kw):
        t0 = cpu_timing.clock()
        try:
            return fn(*a, **kw)
        finally:
            store[key] = store.get(key, 0.0) + (cpu_timing.clock() - t0) * 1000.0
    return wrapper


def bench_sim(seconds, overrides, track="s_curve"):
    from car import core as core_mod
    from car.simcar import SimStepper, apply_calibration, make_sim_core
    tmp = tempfile.mkdtemp(prefix="bench_cpu_")
    core = make_sim_core(os.path.join(tmp, "c.json"), track=track, sessions_root=os.path.join(tmp, "sessions"))
    core.cfg.set("tape_width_cm", 3.0)
    core.cfg.set("sim_reflections", True)
    for k, v in overrides.items():
        core.cfg.set(k, v)
    apply_calibration(core.cfg)
    core.camera.sim.load_track(track, 3.0)
    st = SimStepper(core, frame_dt=0.1)
    st.send({"t": "cam_preset", "name": "line"})
    st.run(1.0)
    st.run(4.0, until=lambda s: s.core.line_ready)
    st.send({"t": "autopilot", "on": True})
    engaged = core.mode == "auto"

    # the stages of core._tick (instance attributes shadow the methods: nothing in the car is changed)
    cur = {}
    for name in ("_watch_obstacles", "_look_step", "_watch_line", "_adopt_sensor_fov", "_apply_motion",
                 "_apply_camera", "_update_lights"):
        setattr(core, name, _timed(cur, name.strip("_"), getattr(core, name)))
    for obj, name, key in ((core.gaze, "step", "gaze.step"), (core.gaze, "limit_speed", "gaze.limit_speed"),
                           (core.sessions, "on_tick", "sessions.on_tick"), (core.presets, "tick", "presets.tick"),
                           (core.calib, "tick", "calib.tick"), (core.selftest, "tick", "selftest.tick"),
                           (core.kart, "update", "kart.update"), (core.models, "select", "models.select")):
        setattr(obj, name, _timed(cur, key, getattr(obj, name)))
    for p in set(core.models.models.values()) | {core.pilot, core.ctrl}:
        for name, key in (("update", "pilot.update"), ("observe", "pilot.observe")):
            if hasattr(p, name):
                setattr(p, name, _timed(cur, key, getattr(p, name)))
    old_ahr = core_mod.apply_head_request
    core_mod.apply_head_request = _timed(cur, "apply_head_request", old_ahr)
    tick_stats, vision_stats, snap = Stats(), Stats(), []
    step_tick, step_vision = core._tick, core.vision.step

    def tick(now, dt):
        cur.clear()
        t0 = cpu_timing.clock()
        step_tick(now, dt)
        total = (cpu_timing.clock() - t0) * 1000.0
        laps = dict(cur)
        laps["other"] = max(total - sum(cur.values()), 0.0)
        tick_stats.add(laps)

    def vision(frame, ts, fid):
        t0 = cpu_timing.clock()
        res = step_vision(frame, ts, fid)
        total = (cpu_timing.clock() - t0) * 1000.0
        laps = {k: v for k, v in (res.debug.get("ms") or {}).items()}
        laps["other"] = max(total - sum(laps.values()), 0.0)
        vision_stats.add(laps)
        return res

    core._tick, core.vision.step = tick, vision
    end, next_snap = st.t + seconds, st.t
    try:
        while st.t < end:
            st.step()
            if st.t >= next_snap:
                next_snap += 0.05
                t0 = cpu_timing.clock()
                json.dumps(core.snapshot())            # the server sends it as JSON
                snap.append((cpu_timing.clock() - t0) * 1000.0)
    finally:
        core_mod.apply_head_request = old_ahr
        core.sessions.close()
    err = [abs(r["err"]) for r in st.trace if r["mode"] == "auto"]
    info = {"engaged": engaged, "auto_s": round(0.02 * len(err), 1), "max_err_cm": round(100 * max(err), 1) if err else None,
            "travelled_m": round(st.sim.travelled, 2)}
    return tick_stats, vision_stats, np.array(snap or [0.0]), info


# ================================================================================ main
def fmt(x):
    return f"{x:.1f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description="CPU benchmark of the vision step and the control tick (run it on the Pi).")
    ap.add_argument("--sessions", default=os.path.join(PI, "tests", "data", "real", "sessions"),
                    help="folder of recorded sessions (raw.mp4 + meta.json + telemetry.jsonl)")
    ap.add_argument("--video", action="append", default=[], help="a session folder to use instead (repeatable)")
    ap.add_argument("--frames", type=int, default=0, help="at most this many frames per video (0 = all)")
    ap.add_argument("--sim-seconds", type=float, default=15.0, help="simulated seconds of autopilot (0 = no simulator)")
    ap.add_argument("--quick", action="store_true", help="2 videos, 8 s of simulator")
    ap.add_argument("--no-console", action="store_true", help="do not draw / encode the console's tracking view")
    ap.add_argument("--compare", action="store_true", help="also run the videos with Param vision_fast off")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a setting")
    ap.add_argument("--json", default=None, help="write all numbers to this JSON file")
    ap.add_argument("--cpu-clock", action="store_true",
                    help="development PC shared with other programs: time with each thread's own CPU time and one "
                         "OpenCV thread (steadier numbers; on the Pi leave it off: wall time is what the car lives by)")
    a = ap.parse_args(argv)
    overrides = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            overrides[k.strip()] = json.loads(v)
        except ValueError:
            overrides[k.strip()] = v
    folders = a.video or sorted(p for p in glob.glob(os.path.join(a.sessions, "*"))
                                if glob.glob(os.path.join(p, "raw.*")))
    if a.quick:
        folders, a.sim_seconds = folders[:2], min(a.sim_seconds, 8.0)
    if a.cpu_clock:
        cpu_timing.use_thread_clock(True)
        cv2.setNumThreads(1)
    print(f"machine: {machine()}, python {platform.python_version()}, OpenCV {cv2.__version__}, numpy {np.__version__}")
    try:
        cv2.setNumThreads(cv2.getNumThreads())
        print(f"OpenCV threads: {cv2.getNumThreads()}")
    except Exception:
        pass
    out = {"machine": machine(), "overrides": overrides}
    t_start = time.time()

    sessions = load_sessions(folders, a.frames)
    video, found, n_frames = Stats(), 0, 0
    runs = [("fast", dict(overrides))]
    if a.compare:
        runs.append(("slow", dict(overrides, vision_fast=False)))
    per_run = {}
    for name, ov in runs:
        st_all, f_all = Stats(), 0
        for s in sessions:
            st, f = bench_video(s, ov, console=not a.no_console)
            st_all.rows += st.rows
            f_all += f
        per_run[name] = (st_all, f_all)
    if sessions:
        video, found = per_run["fast"]
        n_frames = len(video.rows)
        vision_keys = [k for k in video.keys() if not k.startswith(("draw", "jpeg"))]
        print()
        print(video.table(f"REAL VIDEOS: {len(sessions)} sessions, {n_frames} frames, line found in {found}",
                          vision_keys))
        out["video"] = video.summary()
        if a.compare:
            slow, _ = per_run["slow"]
            vk = [k for k in slow.keys() if not k.startswith(("draw", "jpeg"))]
            print()
            print(slow.table("REAL VIDEOS, full slow path (vision_fast off)", vk))
            out["video_slow"] = slow.summary()
    else:
        print("no recorded video found: only the simulator")

    tick = vis = None
    snap = np.zeros(1)
    if a.sim_seconds > 0:
        try:
            tick, vis, snap, info = bench_sim(a.sim_seconds, overrides)
            print()
            print(f"SIMULATOR: s-curve with reflections, {a.sim_seconds:g} s, autopilot engaged: {info['engaged']}, "
                  f"in auto {info['auto_s']} s, max error {info['max_err_cm']} cm, travelled {info['travelled_m']} m")
            print(vis.table("vision step (core.Vision.step, no console)"))
            print(tick.table("control tick (core._tick, 50 Hz: budget 20 ms)"))
            print(f"  console state message (snapshot + JSON, 20 Hz, server thread): mean {snap.mean():.2f} ms, "
                  f"p95 {np.percentile(snap, 95):.2f} ms")
            out.update(sim=info, sim_vision=vis.summary(), tick=tick.summary(),
                       snapshot={"mean": round(float(snap.mean()), 2), "p95": round(float(np.percentile(snap, 95)), 2)})
        except Exception as e:                       # the videos alone are already worth reporting
            import traceback
            traceback.print_exc()
            print("simulator benchmark failed:", repr(e))

    # ---- the line to paste back
    parts = [f"BENCH {machine()}" + (" cpu-clock" if a.cpu_clock else "")]
    if video.rows:
        vk = [k for k in video.keys() if not k.startswith(("draw", "jpeg"))]
        vt = video.total(vk)
        tape = video.total([k for k in vk if k.startswith("perception.tape.")])
        console = video.total([k for k in video.keys() if k.startswith(("draw", "jpeg"))])
        parts.append(f"video vision {fmt(vt.mean())}/{fmt(np.percentile(vt, 95))} ms ({1000.0 / max(vt.mean(), 1e-3):.1f} fps)"
                     f" tape {fmt(tape.mean())} floor {fmt(video.series('perception.floor_model').mean())}"
                     f" gm {fmt(video.series('perception.tape.ground_motion').mean())}"
                     f" vodo {fmt(video.series('odometry').mean())}"
                     f" obst {fmt(video.series('obstacles (1 in 3)').mean())}"
                     f" console {fmt(console.mean())}")
        if a.compare:
            slow, _ = per_run["slow"]
            sk = [k for k in slow.keys() if not k.startswith(("draw", "jpeg"))]
            parts.append(f"slow path {fmt(slow.total(sk).mean())} ms (x{slow.total(sk).mean() / max(vt.mean(), 1e-3):.1f})")
    if vis is not None and vis.rows:
        vt = vis.total()
        tt = tick.total()
        parts.append(f"sim vision {fmt(vt.mean())}/{fmt(np.percentile(vt, 95))} ms"
                     f" tick {fmt(tt.mean())}/{fmt(np.percentile(tt, 95))} ms (max {fmt(tt.max())})"
                     f" snapshot {fmt(snap.mean())}")
    line = " | ".join(parts)
    print()
    print(f"({time.time() - t_start:.0f} s) paste this line back:")
    print(line)
    out["line"] = line
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
    return line


if __name__ == "__main__":
    main()
