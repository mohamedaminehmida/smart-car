import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE); _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_HERE)))
import sys, time, numpy as np, shutil, os
from car.simcar import SimStepper, apply_calibration, make_sim_core
def run(track="s_curve", length=3.0, seconds=40, safety=50, vmax=40, refl=None, frame_dt=0.05, proc_s=0.03, quiet=False, sets=None, hook=None):
    d = "/tmp/atl/%s" % track; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    TRUTH = {"cam_hfov_deg": 60.0, "cam_height_cm": 9.0}
    core = make_sim_core(d + "/c.json", track=track, truth=TRUTH, sessions_root=d + "/s")
    c = core.cfg
    c.set("session_record", False); c.set("tape_width_cm", 5.0); c.set("auto_model", "atlas")
    c.set("auto_safety", safety); c.set("atlas_max_speed", vmax)
    if refl is not None: c.set("sim_reflections", refl)
    for k, v in (sets or {}).items(): c.set(k, v)
    apply_calibration(c, truth=TRUTH)
    core.camera.sim.load_track(track, length)
    st = SimStepper(core, frame_dt=frame_dt, proc_s=proc_s)
    st.send({"t": "cam_preset", "name": "line"}); st.run(1.0)
    st.send({"t": "autopilot", "on": True}); t0 = st.t
    w0 = time.time()
    st.run(seconds, until=lambda s: s.core.mode != "auto")
    rows = [r for r in st.trace if r["t"] > t0 and r["mode"] == "auto"]
    err = np.array([r["err"] for r in rows]); kinds = [e["kind"] for e in st.log]
    mov = [r for r in rows if abs(r["v"]) > 0.02]
    out = dict(track=track, rms=100*np.sqrt((err**2).mean()), max=100*abs(err).max(), t=st.t - t0, remaining=st.sim.remaining_m(),
               end="end" in kinds, lost=kinds.count("lost"), vmean=np.mean([r["v"] for r in rows]), wall=time.time()-w0,
               states=sorted(set(r["state"] for r in rows)))
    if not quiet: print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items()})
    return out, st, core
if __name__ == "__main__":
    out, st, core = run(sys.argv[1] if len(sys.argv) > 1 else "s_curve")
    for e in st.log[-8:]: print(e)
