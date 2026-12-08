#!/usr/bin/env python3
"""ATLAS closed-loop bench: drives the ATLAS autopilot on the simulator's tracks and checks the result.

For every track x seed x frame interval it runs the simulated car (USB camera: 60 deg wide, 9 cm above the floor)
with the ATLAS model and the three user knobs given here, then prints one line per run:

    rms / max cross-track error (cm, front axle to the tape), finished or not, metres left, "lost" events,
    mean speed, median engine cost per frame (ms) and pilot tick (ms)

and a summary with the WORST case over the seeds of every track. Exit status 1 when a limit is broken.

Limits (the acceptance of the ATLAS work, December 2026):
    careful  (top speed <= 50 %): finish (stop with < 0.3 m left; loop: 60 s), 0 losses, max <= 8 cm
                                  (zigzags <= 12 cm), rms <= 3.5 cm
    fast     (top speed  > 50 %): finish, <= 1 loss, max <= 12 cm (zigzags <= 18 cm)
    CPU: engine <= 9 ms median per frame, pilot tick <= 0.4 ms median

Examples (from pi/):
    python3 tools/atlas_bench.py                                   # all tracks, safety 50, top 40 %
    python3 tools/atlas_bench.py --safety 20 --max-speed 70 --seeds 0,1 --frame-dt 0.05,0.07
    python3 tools/atlas_bench.py --tracks zigzag120 --film /tmp/film   # contact sheets [camera | floor map]
    python3 tools/atlas_bench.py --tracks straight --start-side 0.10 --start-yaw 20   # cold start beside the tape
"""
import argparse
import math
import os
import shutil
import sys
import tempfile
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402

TRACKS = ("straight", "s_curve", "corner", "zigzag90", "zigzag120", "holes", "loop")
TRUTH = {"cam_hfov_deg": 60.0, "cam_height_cm": 9.0}


def run(track, safety=50, max_speed=40, min_speed=None, seed=0, frame_dt=0.05, seconds=60.0, refl=None,
        length=3.0, start_side=0.0, start_yaw=0.0, film=None, film_every=0.5, film_window=None, proc_s=0.03,
        workdir=None):
    """One closed-loop run. Returns a dict of results (see the module docstring)."""
    from car.simcar import SimStepper, apply_calibration, make_sim_core
    tmp = workdir or tempfile.mkdtemp(prefix="atlas_bench_")
    try:
        core = make_sim_core(os.path.join(tmp, "c.json"), track=track, truth=TRUTH, seed=seed,
                             sessions_root=os.path.join(tmp, "s"))
        c = core.cfg
        c.set("session_record", False)
        c.set("auto_model", "atlas")
        c.set("auto_safety", int(safety))
        c.set("atlas_max_speed", int(max_speed))
        if min_speed is not None:
            c.set("atlas_min_speed", int(min_speed))
        if refl is not None:
            c.set("sim_reflections", bool(refl))
        apply_calibration(c, truth=TRUTH)
        core.camera.sim.load_track(track, length)
        st = SimStepper(core, frame_dt=frame_dt, proc_s=proc_s)
        st.send({"t": "cam_preset", "name": "line"})
        st.run(1.0)
        if start_side or start_yaw:
            st.sim.reset(side_m=start_side, yaw_deg=start_yaw)
            st.run(0.3)
        st.send({"t": "autopilot", "on": True})
        t0 = st.t
        pilot = core.models.models["atlas"]
        eng = core.atlas
        rec = {"eng": [], "tick": [], "perr": [], "last": None, "shots": [], "next": 0.0}
        if film_window:
            rec["next"] = film_window[0]

        def hook(s):
            sn = eng.snap
            if sn is not None and sn is not rec["last"]:
                rec["last"] = sn
                rec["eng"].append(sum(sn.ms.values()))
                pe = _path_error(s.sim, sn)
                if pe is not None:
                    rec["perr"].append(pe)
            rec["tick"].append(pilot.cpu_ms)
            if film is not None:
                t = s.t - t0
                if t >= rec["next"] and (film_window is None or t <= film_window[1]):
                    rec["shots"].append(_shot(s, t))
                    rec["next"] = t + film_every
            return s.core.mode != "auto"

        st.run(seconds, until=hook)
        rows = [r for r in st.trace if r["t"] > t0 and r["mode"] == "auto"]
        err = np.array([r["err"] for r in rows]) if rows else np.zeros(1)
        kinds = [e["kind"] for e in st.log]
        t_run = st.t - t0
        sim = st.sim
        out = dict(track=track, seed=seed, frame_dt=frame_dt, rms=100 * float(np.sqrt((err ** 2).mean())),
                   max=100 * float(np.abs(err).max()), t=t_run, remaining=float(sim.remaining_m()),
                   end="end" in kinds, lost=kinds.count("lost"),
                   vmean=float(np.mean([r["v"] for r in rows])) if rows else 0.0,
                   eng_ms=float(np.median(rec["eng"])) if rec["eng"] else 0.0,
                   tick_ms=float(np.median(rec["tick"])) if rec["tick"] else 0.0,
                   width_cm=100 * float(eng.width_m or 0.0), reg=eng.reg["applied"],
                   perr=100 * float(np.percentile(rec["perr"], 95)) if rec["perr"] else 0.0,
                   perr_max=100 * float(np.max(rec["perr"])) if rec["perr"] else 0.0,
                   t_max=float(rows[int(np.argmax(np.abs(err)))]["t"] - t0) if rows else 0.0,
                   events=[(round(e["t"] - t0, 1), e["kind"], e["text"][:60]) for e in st.log
                           if e["kind"] in ("lost", "recover", "end")][:12])
        closed = sim.track.closed
        out["finished"] = (t_run >= seconds - 1.0 and closed and rows and rows[-1]["mode"] == "auto") or \
            (not closed and out["end"] and out["remaining"] < 0.3)
        if film is not None and rec["shots"]:
            os.makedirs(film, exist_ok=True)
            out["film"] = _sheets(rec["shots"], os.path.join(film, "%s_s%d_dt%02d" % (track, seed, round(frame_dt * 100))))
        return out
    finally:
        if workdir is None:
            shutil.rmtree(tmp, ignore_errors=True)


def _path_error(sim, snap, ahead_m=0.5):
    """How wrong the path is RELATIVE TO THE CAR (what the pilot steers on): the seen path points up to ahead_m
    in front of the car, placed with the true pose of the car at the frame's time instead of the map pose; the
    largest distance (m) to the real tape. None without a path."""
    from car.atlas.engine import CAM_DELAY_S, AtlasEngine
    path = snap.path
    if path is None or len(path) < 3:
        return None
    i0 = AtlasEngine.car_index(path, snap.pose, snap.shift)
    s = path.s - path.s[i0]
    m = (s >= 0) & (s <= ahead_m) & (path.kind == 0)
    if m.sum() < 2:
        return None
    P = path.pts[m]
    x, z, th = snap.pose
    sn, cs = math.sin(th), math.cos(th)
    dx, dz = P[:, 0] - x, P[:, 1] - z
    X, Z = dx * cs - dz * sn, dx * sn + dz * cs                          # car frame of the map
    rx, rz, psi = sim._state_at(snap.ts - CAM_DELAY_S)[:3]
    sp, cp = math.sin(psi), math.cos(psi)
    W = np.stack([rx + X * cp + Z * sp, rz - X * sp + Z * cp], 1)       # the same points in the world, truly
    T = sim.track.pts
    near = np.hypot(T[:, 0] - rx, T[:, 1] - rz) < ahead_m + 0.4
    T = T[near] if near.any() else T
    d = np.sqrt(((W[:, None, :] - T[None, :, :]) ** 2).sum(-1)).min(1)
    return float(d.max())


def _shot(st, t):
    import cv2
    from car.atlas import views
    core = st.core
    res = core.vision.result
    if res.debug.get("atlas") is None or core.vision.frame is None:
        return None
    a = cv2.resize(views.overlay(core.vision.frame, res, core.atlas), (400, 300))
    b = cv2.resize(views.topview(res, core.atlas), (300, 300))
    im = np.hstack([a, b])
    p = core.plan or {}
    txt = "t=%.1f %s v=%.2f err=%.1fcm" % (t, core.auto_state, st.sim.speed_mps(), 100 * st.sim.cross_track_m())
    cv2.putText(im, txt, (5, 16), 0, 0.5, (0, 0, 0), 3)
    cv2.putText(im, txt, (5, 16), 0, 0.5, (0, 255, 255), 1)
    txt2 = "%s | %s" % ((p.get("limit") or "")[:34], (p.get("head") or core.atlas.head.reason or "")[:30])
    cv2.putText(im, txt2, (5, 294), 0, 0.42, (0, 0, 0), 3)
    cv2.putText(im, txt2, (5, 294), 0, 0.42, (0, 255, 255), 1)
    return im


def _sheets(shots, stem, cols=3, rows=4):
    import cv2
    shots = [s for s in shots if s is not None]
    files = []
    per = cols * rows
    for k in range(0, len(shots), per):
        page = shots[k:k + per]
        while len(page) % cols:
            page.append(np.zeros_like(page[0]))
        img = np.vstack([np.hstack(page[i:i + cols]) for i in range(0, len(page), cols)])
        f = "%s_%02d.jpg" % (stem, k // per)
        cv2.imwrite(f, img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        files.append(f)
    return files


def limits(max_speed):
    if max_speed > 50:
        return {"lost": 1, "max": 12.0, "max_zz": 18.0, "rms": None}
    return {"lost": 0, "max": 8.0, "max_zz": 12.0, "rms": 3.5}


def verdict(o, lim):
    why = []
    if not o["finished"]:
        why.append("not finished")
    if o["lost"] > lim["lost"]:
        why.append("lost %d" % o["lost"])
    m = lim["max_zz"] if o["track"].startswith("zigzag") else lim["max"]
    if o["max"] > m:
        why.append("max %.1f > %.0f" % (o["max"], m))
    if lim["rms"] is not None and o["rms"] > lim["rms"]:
        why.append("rms %.1f > %.1f" % (o["rms"], lim["rms"]))
    return why


def _one(args):
    kw = args
    try:
        return run(**kw)
    except Exception:
        import traceback
        return {"track": kw["track"], "seed": kw["seed"], "frame_dt": kw["frame_dt"], "error": traceback.format_exc()[-900:]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", default="all", help="comma separated, or 'all' (%s)" % ",".join(TRACKS))
    ap.add_argument("--safety", type=int, default=50, help="auto_safety 0..100 (default 50)")
    ap.add_argument("--max-speed", type=int, default=40, help="atlas_max_speed %% (default 40)")
    ap.add_argument("--min-speed", type=int, default=None, help="atlas_min_speed %% (default: the setting's default)")
    ap.add_argument("--seeds", default="0", help="simulator seeds, comma separated (default 0)")
    ap.add_argument("--frame-dt", default="0.05", help="camera frame intervals (s), comma separated (default 0.05)")
    ap.add_argument("--seconds", type=float, default=60.0, help="time limit of a run (loop: must last this long)")
    ap.add_argument("--reflections", choices=("default", "on", "off"), default="default",
                    help="the simulator's glossy floor reflections (sim_reflections)")
    ap.add_argument("--start-side", type=float, default=0.0, help="start this far (m) right of the tape")
    ap.add_argument("--start-yaw", type=float, default=0.0, help="start turned this much (deg) right of the tape")
    ap.add_argument("--film", default=None, help="directory: write contact sheets [camera | floor map] of every run")
    ap.add_argument("--film-every", type=float, default=0.5, help="seconds between two pictures of a film")
    ap.add_argument("--film-window", default=None, help="t_from:t_to (s after engaging) to film only that window")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("-v", "--verbose", action="store_true", help="print the events of every run")
    a = ap.parse_args(argv)
    tracks = TRACKS if a.tracks == "all" else tuple(t.strip() for t in a.tracks.split(","))
    seeds = [int(s) for s in a.seeds.split(",")]
    dts = [float(x) for x in a.frame_dt.split(",")]
    refl = {"default": None, "on": True, "off": False}[a.reflections]
    win = tuple(float(x) for x in a.film_window.split(":")) if a.film_window else None
    jobs = [dict(track=t, safety=a.safety, max_speed=a.max_speed, min_speed=a.min_speed, seed=s, frame_dt=dt,
                 seconds=a.seconds, refl=refl, start_side=a.start_side, start_yaw=a.start_yaw, film=a.film,
                 film_every=a.film_every, film_window=win)
            for t in tracks for s in seeds for dt in dts]
    lim = limits(a.max_speed)
    print("ATLAS bench: safety %d, top speed %d %%, min speed %s, seeds %s, frame dt %s, reflections %s"
          % (a.safety, a.max_speed, a.min_speed if a.min_speed is not None else "default", seeds, dts, a.reflections))
    w0 = time.time()
    results = []
    with Pool(max(1, min(a.jobs, len(jobs)))) as pool:
        for o in pool.imap(_one, jobs):
            results.append(o)
            if "error" in o:
                print("%-10s seed %d dt %.2f ERROR\n%s" % (o["track"], o["seed"], o["frame_dt"], o["error"]))
                continue
            why = verdict(o, lim)
            print("%-10s s%d dt%.2f %-4s rms %4.1f max %5.1f cm (t %4.1f)  run %4.1f s  left %5.2f m  lost %d  "
                  "v %.2f  w %.1f cm  perr %.1f/%.1f  eng %.1f ms  tick %.2f ms  %s"
                  % (o["track"], o["seed"], o["frame_dt"], "OK" if not why else "FAIL", o["rms"], o["max"], o["t_max"],
                     o["t"], min(o["remaining"], 99), o["lost"], o["vmean"], o["width_cm"], o["perr"], o["perr_max"], o["eng_ms"],
                     o["tick_ms"], "; ".join(why)))
            if a.verbose and o["events"]:
                for e in o["events"]:
                    print("      ", e)
            for f in o.get("film", []):
                print("       film:", f)
    bad = False
    print("\nworst case per track:")
    print("%-10s %6s %6s %7s %5s %8s" % ("track", "rms", "max", "finish", "lost", "verdict"))
    eng, tick = [], []
    for t in tracks:
        rs = [o for o in results if o["track"] == t]
        if any("error" in o for o in rs):
            print("%-10s ERROR" % t)
            bad = True
            continue
        why = sorted({w for o in rs for w in verdict(o, lim)})
        bad |= bool(why)
        eng += [o["eng_ms"] for o in rs]
        tick += [o["tick_ms"] for o in rs]
        print("%-10s %6.1f %6.1f %4d/%-2d %5d  %s" % (t, max(o["rms"] for o in rs), max(o["max"] for o in rs),
                                                   sum(bool(o["finished"]) for o in rs), len(rs),
                                                   max(o["lost"] for o in rs), "OK" if not why else "; ".join(why)))
    if eng:
        e, k = float(np.median(eng)), float(np.median(tick))
        cpu_bad = e > 9.0 or k > 0.4
        bad |= cpu_bad
        print("CPU: engine %.1f ms / frame (median of runs), pilot tick %.2f ms %s" % (e, k, "FAIL" if cpu_bad else "OK"))
    print("%s in %.0f s" % ("FAIL" if bad else "ALL OK", time.time() - w0))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
