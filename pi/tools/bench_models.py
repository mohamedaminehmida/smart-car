"""Benchmark of the line-following models in the closed-loop simulator ([C1], November 2026).

Every model (car/pilots.py) drives a suite of simulated tracks at several safety levels, through the real camera
model and the real tape detector (tests/sim_world.py). For each run it reports whether the car finished correctly
(stopped at the real end of the line, not at a hole or a corner), the largest and rms sideways error of the camera
point (front axle), the mean speed, the time to the end, and the pilot's CPU time per tick.

    cd pi
    python tools/bench_models.py                          # all models x all tracks x safety 20/50/80 (a few minutes)
    python tools/bench_models.py --quick                  # bird's-eye detector, safety 50: ~1 minute
    python tools/bench_models.py --models hybrid,pursuit --tracks corner_r03 --safety 50 --video videos/
    python tools/bench_models.py --json results.json      # also save the numbers
    python tools/bench_models.py --baseline               # [T] the same without the smart tracking layer (before / after)
    python tools/bench_models.py --fast                   # [T] geometric detector, no picture: seconds instead of minutes
    python tools/bench_models.py --race                   # [T] lap times on a closed circuit: normal vs race mode
    python tools/bench_models.py --e2e                    # [T2] the REAL car software on the simulated car (below)
    python tools/bench_models.py --e2e --tracks zigzag90,loop --setups calibrated --modes guide,race --gaze off,on

[T2] (round 5b) --e2e runs the end-to-end matrix: the whole CarCore (control tick, vision, start assist, map,
models, tracking, gaze, obstacles) driving car/simcar.py's simulated car in simulated time (tests/e2e_drive.py), on
the glossy floor, for every track x set-up (calibrated / fresh) x speed mode (guide at 0.30 m/s, normal, race) x
gaze (off / on). It prints whether the car finished (stopped at the real end, or completed the loop), false ends,
losses, the largest and rms cross-track error, the mean speed, how far it backed up and how many sharp-corner turns
it made. About 25 min for the whole matrix on 2 cores.

Since round 4 ([T]) the runs go through `sim_world.run_tracked`: the head obeys the tracking layer's requests, the
car may reverse a few cm when the line is lost, and the rear wheels are mixed by `drive.vector_torque`. The sharp
tracks (corner_r02, hairpin_r03, zigzag_120) were added for the sharp-corner manoeuvre.

--video DIR writes one mp4 per run: the camera image with the detected tape (green) and the line the model expects
(yellow: seen / remembered, orange: predicted), and a top view (true tape grey, the car's track blue, the map's
nodes coloured by confidence, the predicted line orange, the target magenta), so people can compare the models by eye.
What the simulator cannot tell: real motor dynamics, lens distortion, real lighting. Confirm on the track.
"""
import argparse
import json
import math
import os
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "tests")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import sim_world as W  # noqa: E402
from car.linemap import to_frame  # noqa: E402
from car.pilots import MODEL_NAMES, MODELS  # noqa: E402


def tracks():
    """name -> dict(path, start, seconds, glare, render_fn, overrides). Every track has a real end of line."""
    # (the S-bends end on a crest; the time limits leave room for the slowest model at safety 80, ~0.09 m/s)
    s1 = W.s_curve(amplitude=0.15, wavelength=1.6, length=2.81)
    s2 = W.s_curve(amplitude=0.12, wavelength=1.8, length=2.26)
    s3 = W.s_curve(amplitude=0.10, wavelength=2.0, length=2.51)
    s4 = W.s_curve(amplitude=0.12, wavelength=1.8, length=4.0)
    return {
        "straight_holes": dict(path=W.with_gaps(W.straight(3.2), [(1.0, 1.06), (1.8, 1.92)]), start=(0.03, 0.0, 0.0),
                               seconds=40.0),
        "s_curve": dict(path=s1, start=W.aligned_start(s1), seconds=45.0),
        "corner_r03": dict(path=W.corner(radius=0.3), start=(0.0, 0.0, 0.0), seconds=40.0),
        "zigzag_90": dict(path=W.zigzag(((1.0, 0.0), (0.7, 90.0), (1.0, -90.0))), start=(0.0, 0.0, 0.0), seconds=40.0),
        "glare": dict(path=s2, start=W.aligned_start(s2), seconds=45.0, glare=True),
        "distractor": dict(path=s3, start=W.aligned_start(s3), seconds=45.0, render_fn=W.with_distractor(0.15)),
        "fast": dict(path=s4, start=W.aligned_start(s4), seconds=20.0,
                     overrides={"car_speed_mps": 1.0, "auto_speed": 60}),
        # [T] sharp turns: tighter than the car's 24 cm turning radius, a U-turn, a 120 degree corner
        "corner_r02": dict(path=W.corner(radius=0.2), start=(0.0, 0.0, 0.0), seconds=40.0),
        "hairpin_r03": dict(path=W.hairpin(0.3), start=(0.0, 0.0, 0.0), seconds=50.0),
        "zigzag_120": dict(path=W.zigzag(((1.0, 0.0), (0.7, 120.0), (0.8, -60.0))), start=(0.0, 0.0, 0.0), seconds=40.0),
    }


BASELINE = {"track_smart": False, "recover_enabled": False, "corner_mode": "off", "torque_vector": 0.0,
            "recover_head": False}      # the autopilot as it was before the tracking layer ([T], round 4)


# ---------------------------------------------------------------------------------------------------- video
class Video:
    SCALE = 250.0          # px per metre in the top view (480 px = 1.9 m)

    def __init__(self, path, path_pts):
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (1120, 480))
        self.track = path_pts
        self.trail = []
        self.last_frame = None

    def add(self, info, model, safety):
        frame = info["frame"]
        self.trail.append(info["pose"][:2])
        if frame is None or frame is self.last_frame:
            return
        self.last_frame = frame
        pilot, out, res, cfg = info["pilot"], info["out"], info["res"], info["cfg"]
        m = pilot.map
        shift = m.shift
        prof = getattr(pilot, "prof", None)
        ref = m.ahead(info["t"], prof) if prof is not None else None
        cam = frame.copy()
        # detected tape (camera frame at capture)
        if res is not None and res.found and getattr(res, "path_m", None):
            self._poly(cam, np.asarray(res.path_m, float), (60, 220, 60), 3)
        if ref is not None:
            P = ref["P"] - np.array([0.0, shift])
            self._poly(cam, P[~ref["pred"]], (0, 230, 255), 2)
            self._poly(cam, P[ref["pred"]], (0, 140, 255), 2)
        top = self._top(info, m, ref, out, shift)
        img = np.hstack([cam, top])
        lines = [f"{model}  safety {safety}%  t {info['t']:.1f}s",
                 f"{out.state}  v {out.speed:.0f}%  limit {out.plan.get('limit', '-') if out.plan else '-'}",
                 f"err {W.cross_track(self.track, info['pose']) * 100:+.1f} cm  conf {pilot.confidence():.2f}"]
        for k, t in enumerate(lines):
            cv2.putText(img, t, (8, 20 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, t, (8, 20 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        self.writer.write(img)

    @staticmethod
    def _poly(img, P, colour, width):
        P = np.asarray(P, float).reshape(-1, 2)
        P = P[P[:, 1] > 0.06]
        if len(P) < 2:
            return
        uv = np.clip(W.CAMERA.ground_to_pixel(P[:, 0], P[:, 1]), -2000, 2000).astype(np.int32)
        cv2.polylines(img, [uv.reshape(-1, 1, 2)], False, colour, width, cv2.LINE_AA)

    def _top(self, info, m, ref, out, shift):
        img = np.full((480, 480, 3), 28, np.uint8)
        px, pz, psi = info["pose"]
        rx, rz = px - shift * math.sin(psi), pz - shift * math.cos(psi)      # the pilot frame origin (rear wheel)
        s, c = math.sin(psi), math.cos(psi)

        def to_px(W_):           # world -> image, centred on the car, world axes (Z up)
            W_ = np.asarray(W_, float).reshape(-1, 2)
            u = 240 + (W_[:, 0] - px) * self.SCALE
            v = 300 - (W_[:, 1] - pz) * self.SCALE
            return np.stack([u, v], 1).astype(np.int32)

        def car_to_world(P):     # pilot frame now -> world, with the TRUE pose (shows the map as the car believes it)
            P = np.asarray(P, float).reshape(-1, 2)
            return np.stack([rx + P[:, 0] * c + P[:, 1] * s, rz - P[:, 0] * s + P[:, 1] * c], 1)

        pts = self.track[0] if isinstance(self.track, tuple) else self.track
        keep = self.track[1] if isinstance(self.track, tuple) else np.ones(len(pts), bool)
        q = to_px(pts)
        for a, b, k in zip(q[:-1], q[1:], keep[:-1]):
            if k:
                cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (110, 110, 110), 12)
        if len(self.trail) > 1:
            cv2.polylines(img, [to_px(self.trail).reshape(-1, 1, 2)], False, (255, 160, 60), 1, cv2.LINE_AA)
        if len(m.P):
            Wm = car_to_world(to_frame(m.P, m.odo.pose))
            conf = np.clip(m.conf_now(info["t"]) / 0.6, 0, 1)
            for p, cf in zip(to_px(Wm), conf):
                cv2.circle(img, tuple(int(v) for v in p), 2, (0, int(120 + 135 * cf), int(255 * (1 - cf))), -1)
        if ref is not None and ref["pred"].any():
            cv2.polylines(img, [to_px(car_to_world(ref["P"][ref["pred"]])).reshape(-1, 1, 2)], False,
                          (0, 140, 255), 2, cv2.LINE_AA)
        if out.plan and out.plan.get("target"):
            t = to_px(car_to_world([out.plan["target"]]))[0]
            cv2.circle(img, (int(t[0]), int(t[1])), 6, (255, 80, 220), 2)
        # the car: rear wheel -> front axle
        body = to_px([(rx, rz), (px, pz)])
        cv2.line(img, tuple(int(v) for v in body[0]), tuple(int(v) for v in body[1]), (255, 255, 255), 3)
        cv2.circle(img, tuple(int(v) for v in body[1]), 4, (60, 220, 60), -1)
        cv2.putText(img, "top view (grey: tape, dots: map, orange: predicted)", (8, 470), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (200, 200, 200), 1, cv2.LINE_AA)
        return img

    def close(self):
        self.writer.release()


# ---------------------------------------------------------------------------------------------------- one run
def run_one(job):
    track_name, model, safety, detector, video_dir, baseline, fast = job
    spec = tracks()[track_name]
    overrides = {"vision_mode": detector, "steer_mode": "servo", "auto_safety": safety}
    overrides.update(spec.get("overrides", {}))
    if baseline:
        overrides.update(BASELINE)
    pilot = MODELS[model]()
    cpu = []
    video = None
    if video_dir:
        video = Video(Path(video_dir) / f"{track_name}-{model}-s{safety}.mp4", spec["path"])

    def hook(info):
        p = info["pilot"]
        cpu.append(getattr(p, "cpu_ms", 0.0))
        if video is not None:
            video.add(info, model, safety)

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        r = W.run_tracked(spec["path"], Path(tmp), start=spec["start"], seconds=spec["seconds"], overrides=overrides,
                          glare=spec.get("glare", False), render_fn=spec.get("render_fn"), pilot=pilot, hook=hook,
                          fast=fast)
    if video is not None:
        video.close()
    done, total = W.progress(spec["path"], r["pose"])
    err = np.abs(r["err"]) if len(r["err"]) else np.zeros(1)
    finished = r["states"][-1] == "end" and total - done < 0.6
    return {"track": track_name, "model": model, "safety": safety, "finished": bool(finished),
            "state": r["states"][-1], "progress_m": round(done, 2), "length_m": round(total, 2),
            "max_cm": round(float(err.max()) * 100, 1), "rms_cm": round(float(np.sqrt((err ** 2).mean())) * 100, 1),
            "v_mean": round(float(r["speed"].mean()), 3) if len(r["speed"]) else 0.0,
            "time_s": round(r["end_time"], 1) if r["end_time"] is not None else None,
            "cpu_ms": round(float(np.mean(cpu)), 2) if cpu else 0.0, "wall_s": round(time.time() - t0, 1),
            "recoveries": pilot.tracking.recovery.count, "corners": pilot.tracking.corner.count,
            "reversed_cm": round(r["reversed_m"] * 100, 1)}


def race_one(job):
    """[T] one lap of the closed circuit (sim_world.circuit) in a speed mode: lap time and how well it stayed on."""
    mode, model, safety, detector, fast = job
    path = W.circuit()
    over = {"vision_mode": detector, "drive_profile": mode, "auto_safety": safety, "auto_model": model,
            "car_speed_mps": 1.0}
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        r = W.run_tracked(path, Path(tmp), seconds=90.0, overrides=over, pilot=MODELS[model](), lap=True, fast=fast)
    err = np.abs(r["err"]) if len(r["err"]) else np.zeros(1)
    return {"mode": mode, "model": model, "safety": safety,
            "lap_s": None if r["lap_time"] is None else round(r["lap_time"], 1),
            "state": r["states"][-1], "max_cm": round(float(err.max()) * 100, 1),
            "rms_cm": round(float(np.sqrt((err ** 2).mean())) * 100, 1),
            "v_mean": round(float(r["speed"].mean()), 2), "v_max": round(float(r["speed"].max()), 2),
            "wall_s": round(time.time() - t0, 1)}


def race_table(rows):
    out = ["| mode | model | safety | lap (s) | max err (cm) | rms err (cm) | mean speed (m/s) | top speed (m/s) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lap = r["lap_s"] if r["lap_s"] is not None else f"NO ({r['state']})"
        out.append(f"| {r['mode']} | {r['model']} | {r['safety']} | {lap} | {r['max_cm']} | {r['rms_cm']} | "
                   f"{r['v_mean']} | {r['v_max']} |")
    return "\n".join(out)


def table(rows):
    out = ["| track | model | safety | finished | max err (cm) | rms err (cm) | mean speed (m/s) | time (s) | cpu/tick (ms) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        fin = "yes" if r["finished"] else f"NO ({r['state']} at {r['progress_m']}/{r['length_m']} m)"
        out.append(f"| {r['track']} | {r['model']} | {r['safety']} | {fin} | {r['max_cm']} | {r['rms_cm']} | "
                   f"{r['v_mean']:.3f} | {r['time_s'] if r['time_s'] is not None else '-'} | {r['cpu_ms']} |")
    return "\n".join(out)


def summary(rows):
    out = ["| model | safety | finished | worst max err (cm) | mean rms err (cm) | mean speed (m/s) | total time (s) |",
           "|---|---|---|---|---|---|---|"]
    keys = sorted({(r["model"], r["safety"]) for r in rows}, key=lambda k: (MODEL_NAMES.index(k[0]), k[1]))
    for model, safety in keys:
        rs = [r for r in rows if r["model"] == model and r["safety"] == safety]
        fin = sum(r["finished"] for r in rs)
        tt = sum(r["time_s"] or 0 for r in rs if r["finished"])
        out.append(f"| {model} | {safety} | {fin}/{len(rs)} | {max(r['max_cm'] for r in rs)} | "
                   f"{np.mean([r['rms_cm'] for r in rs]):.2f} | {np.mean([r['v_mean'] for r in rs]):.3f} | "
                   f"{tt:.1f} |")
    return "\n".join(out)


def e2e_one(job):
    """[T2] One end-to-end run (tests/e2e_drive.py): a summary without the core and the stepper."""
    import e2e_drive
    track, setup, mode, gaze = job
    t0 = time.time()
    s = e2e_drive.run_track(track, setup, mode, gaze)
    s = {k: v for k, v in s.items() if k not in ("core", "stepper")}
    s["line"], s["wall_s"] = e2e_drive.row(s), round(time.time() - t0)
    return s


def e2e_matrix(a):
    """[T2] Print the end-to-end matrix (see the module docstring)."""
    import e2e_drive
    names = [t for t in a.tracks.split(",") if t] if a.tracks != ",".join(tracks()) else list(e2e_drive.TRACKS)
    for t in names:
        if t not in e2e_drive.TRACKS:
            raise SystemExit(f"unknown end-to-end track {t} (choose from {', '.join(e2e_drive.TRACKS)})")
    jobs = [(t, s, m, g == "on") for t in names for s in a.setups.split(",") for m in a.modes.split(",")
            for g in a.gaze.split(",")]
    t0 = time.time()
    rows = []
    if a.jobs > 1 and len(jobs) > 1:
        with Pool(a.jobs) as pool:
            for r in pool.imap(e2e_one, jobs):
                rows.append(r)
                print(r["line"], flush=True)
    else:
        for j in jobs:
            rows.append(e2e_one(j))
            print(rows[-1]["line"], flush=True)
    ok = sum(1 for r in rows if r.get("finished"))
    print(f"\n{ok}/{len(rows)} runs finished, {sum(1 for r in rows if r.get('false_end'))} false ends, "
          f"{sum(r.get('losses', 0) for r in rows)} losses, in {time.time() - t0:.0f} s.")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1, default=str)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", default=",".join(MODEL_NAMES))
    ap.add_argument("--tracks", default=",".join(tracks()))
    ap.add_argument("--safety", default="20,50,80")
    ap.add_argument("--detector", default="tape", choices=("tape", "birdseye"))
    ap.add_argument("--video", default=None, help="folder for one mp4 per run")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--quick", action="store_true", help="bird's-eye detector, safety 50 only")
    ap.add_argument("--json", default=None, help="also save the results to this file")
    ap.add_argument("--baseline", action="store_true", help="[T] without the smart tracking layer (as before round 4)")
    ap.add_argument("--fast", action="store_true", help="[T] geometric detector instead of the rendered picture")
    ap.add_argument("--race", action="store_true", help="[T] lap times on the closed circuit: guide / normal / race")
    ap.add_argument("--e2e", action="store_true", help="[T2] end-to-end matrix: the real CarCore on the simulated car")
    ap.add_argument("--setups", default="calibrated,fresh", help="[T2] --e2e: calibrated, fresh")
    ap.add_argument("--modes", default="guide,normal,race", help="[T2] --e2e: guide, normal, race")
    ap.add_argument("--gaze", default="off,on", help="[T2] --e2e: off, on")
    a = ap.parse_args(argv)
    if a.e2e:
        return e2e_matrix(a)
    if a.quick:
        a.detector, a.safety = "birdseye", "50"
    models = [m for m in a.models.split(",") if m]
    for m in models:
        if m not in MODELS:
            ap.error(f"unknown model {m} (choose from {', '.join(MODELS)})")
    names = [t for t in a.tracks.split(",") if t]
    for t in names:
        if t not in tracks():
            ap.error(f"unknown track {t} (choose from {', '.join(tracks())})")
    if a.video:
        Path(a.video).mkdir(parents=True, exist_ok=True)
    if a.race:
        jobs = [(mode, m, s, a.detector, a.fast) for m in models
                for mode, s in (("guide", 50), ("normal", 50), ("race", 100), ("race", 50), ("race", 0))]
        if a.jobs > 1:
            with Pool(a.jobs) as pool:
                rows = pool.map(race_one, jobs)
        else:
            rows = [race_one(j) for j in jobs]
        print("\nOne lap of the closed circuit (two straights, two half circles of 45 cm radius, a chicane), "
              "car_speed_mps 1.0.\n")
        print(race_table(rows))
        if a.json:
            with open(a.json, "w", encoding="utf-8") as f:
                json.dump(rows, f, indent=1)
        return rows
    jobs = [(t, m, int(s), a.detector, a.video, a.baseline, a.fast) for t in names for s in a.safety.split(",")
            for m in models]
    t0 = time.time()
    rows = []
    if a.jobs > 1 and len(jobs) > 1:
        with Pool(a.jobs) as pool:
            for r in pool.imap_unordered(run_one, jobs):
                rows.append(r)
                print(f"  {r['track']:15s} {r['model']:10s} s{r['safety']:<3d} finished={r['finished']!s:5s} "
                      f"max {r['max_cm']:5.1f} cm  v {r['v_mean']:.3f}  ({r['wall_s']} s)", flush=True)
    else:
        for job in jobs:
            r = run_one(job)
            rows.append(r)
            print(f"  {r['track']:15s} {r['model']:10s} s{r['safety']:<3d} finished={r['finished']!s:5s} "
                  f"max {r['max_cm']:5.1f} cm  v {r['v_mean']:.3f}  ({r['wall_s']} s)", flush=True)
    order = {k: i for i, k in enumerate(tracks())}
    rows.sort(key=lambda r: (order[r["track"]], r["safety"], MODEL_NAMES.index(r["model"])))
    print(f"\nDetector: {a.detector}, servo steering. {len(rows)} runs in {time.time() - t0:.0f} s.\n")
    print(table(rows))
    print()
    print(summary(rows))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
    return rows


if __name__ == "__main__":
    main()
