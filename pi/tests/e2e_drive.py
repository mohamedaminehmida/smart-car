"""End-to-end driving runs on the simulated car ([T2], round 5b): the REAL CarCore in simulated time (car/simcar.py
SimStepper) on one track, set-up, speed mode and gaze setting, engaged like the team does it, measured against the
ground truth. Shared by tests/test_end_to_end_driving.py and tools/bench_models.py --e2e.

    run_track("zigzag90", setup="calibrated", mode="guide", gaze=False) -> summary dict

set-ups: "calibrated" = the settings a good Smart calibration gives (simcar.calibrated_settings); "fresh" = a new
user's defaults (camera geometry guessed). `cfg` are Params set before the calibration (as a user would), `post`
Params set after it (e.g. a wrong servo lag on a calibrated car). Guide mode runs at `GUIDE_MPS` unless `cfg` says.
The floor is glossy (window / ceiling reflections) unless reflections=False.
"""
import os
import tempfile

import numpy as np

from car.simcar import SimStepper, apply_calibration, make_sim_core

TRACK_LENGTH = {"straight": 1.5, "s_curve": 2.0, "corner": 0.5, "zigzag90": 0.6, "zigzag120": 0.6, "holes": 2.0,
                "loop": None}
TRACKS = tuple(TRACK_LENGTH)
GUIDE_MPS = 0.30


def run_track(track, setup="calibrated", mode="normal", gaze=False, reflections=True, seconds=45.0, cfg=None,
              post=None, folder=None, frame_dt=0.1, seed=0):
    folder = folder or tempfile.mkdtemp(prefix="e2e_")
    core = make_sim_core(os.path.join(folder, "c.json"), track=track, sessions_root=os.path.join(folder, "sessions"),
                         seed=seed)
    c = core.cfg
    c.set("tape_width_cm", 3.0)            # (tests/conftest.py gives the other tests a 5 cm default)
    c.set("sim_reflections", bool(reflections))
    c.set("drive_profile", mode)
    c.set("auto_gaze", bool(gaze))
    if mode == "guide":
        c.set("guide_speed_mps", GUIDE_MPS)
    for k, v in (cfg or {}).items():
        c.set(k, v)
    if setup == "calibrated":
        apply_calibration(c)              # (after the overrides: the Auto view depends on the speed mode)
    for k, v in (post or {}).items():
        c.set(k, v)
    if TRACK_LENGTH.get(track) is not None:
        core.camera.sim.load_track(track, TRACK_LENGTH[track])
    st = SimStepper(core, frame_dt=frame_dt)
    st.send({"t": "cam_preset", "name": "line"})
    st.run(1.0)
    st.run(4.0, until=lambda s: s.core.line_ready)
    out = {"track": track, "setup": setup, "mode": mode, "gaze": bool(gaze), "ready": bool(core.line_ready)}
    if core.line_ready:
        st.send({"t": "autopilot", "on": True})
    if core.mode != "auto":
        out.update(engaged=False, finished=False, false_end=False, losses=0, max_err=float("nan"), rms=float("nan"),
                   mean_v=0.0, reverse_m=0.0, turns=0, texts=[e["text"] for e in st.log], core=core, stepper=st)
        return out
    t0, sim = st.t, st.sim
    if sim.track.closed:
        lap = sim.track.length
        st.run(seconds, until=lambda s: s.core.mode != "auto" or s.sim.travelled > lap + 0.3)
    else:
        st.run(seconds, until=lambda s: s.core.mode != "auto")
    rows = [r for r in st.trace if r["t"] > t0 and r["mode"] == "auto"]
    err = np.array([r["err"] for r in rows]) if rows else np.zeros(1)
    v = np.array([r["v"] for r in rows]) if rows else np.zeros(1)
    kinds = [e["kind"] for e in st.log]
    remaining = sim.remaining_m()
    ended = "end" in kinds
    if sim.track.closed:
        finished = sim.travelled > sim.track.length
    else:
        finished = ended and remaining < 0.5
    trk = getattr(core.pilot, "tracking", None)
    out.update(engaged=True, finished=bool(finished), false_end=bool(ended and not finished),
               losses=kinds.count("lost"), max_err=float(np.abs(err).max()), rms=float(np.sqrt((err ** 2).mean())),
               mean_v=float(v.mean()), max_v=float(v.max()), reverse_m=float(sum(-r["v"] * st.tick_s for r in rows
                                                                                  if r["v"] < 0)),
               turns=0 if trk is None else int(trk.corner.count), remaining=float(remaining),
               travelled=float(sim.travelled), t=float(st.t - t0), final_mode=core.mode,
               states=sorted({r["state"] for r in rows}), kinds=kinds, texts=[e["text"] for e in st.log],
               kicks=core.start_assist.kicks, core=core, stepper=st)
    return out


def row(s):
    """One line of the end-to-end matrix (tools/bench_models.py --e2e)."""
    if not s["engaged"]:
        return f"{s['track']:9s} {s['setup']:10s} {s['mode']:6s} {'on ' if s['gaze'] else 'off'}  not engaged"
    verdict = "OK" if s["finished"] else ("false end" if s["false_end"] else "not finished")
    return (f"{s['track']:9s} {s['setup']:10s} {s['mode']:6s} {'on ' if s['gaze'] else 'off'} {verdict:12s} "
            f"max {s['max_err'] * 100:5.1f} cm  rms {s['rms'] * 100:4.1f}  v {s['mean_v']:.2f} m/s  "
            f"losses {s['losses']}  reverse {s['reverse_m'] * 100:4.1f} cm  turns {s['turns']}  {s['t']:5.1f} s")
