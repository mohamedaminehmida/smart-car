import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE); _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_HERE)))
import sys, numpy as np, cv2
import sim1
from car.atlas import views
def film(track, t_from, t_to, out, every=0.2, **kw):
    shots = []
    state = {"next": t_from, "t0": None}
    orig_run = sim1.SimStepper.run
    def hook(st):
        t = st.t - state["t0"] if state["t0"] is not None else -1
        if state["t0"] is not None and state["next"] <= t <= t_to:
            core = st.core; res = core.vision.result
            if res.debug.get("atlas") is not None:
                a = cv2.resize(views.overlay(core.vision.frame, res, core.atlas), (400, 300))
                b = cv2.resize(views.topview(res, core.atlas), (400, 300))
                im = np.hstack([a, b]); p = core.plan or {}
                cv2.putText(im, "t=%.1f %s v=%.2f %s err=%.1fcm" % (t, core.auto_state, core.models.map.odo.v_now, (p.get("limit") or "")[:30], 100 * st.sim.cross_track_m()), (5, 14), 0, 0.45, (0, 255, 255), 1)
                shots.append(im); state["next"] = t + every
        return False
    import types
    def run(track_, **kw2):
        return None
    # replicate sim1.run but with an until-hook
    import shutil, os, time
    from car.simcar import SimStepper, apply_calibration, make_sim_core
    d = "/tmp/atl/film"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    TRUTH = {"cam_hfov_deg": 60.0, "cam_height_cm": 9.0}
    core = make_sim_core(d + "/c.json", track=track, truth=TRUTH, sessions_root=d + "/s")
    c = core.cfg; c.set("session_record", False); c.set("tape_width_cm", 5.0); c.set("auto_model", "atlas")
    for k, v in kw.get("sets", {}).items(): c.set(k, v)
    apply_calibration(c, truth=TRUTH); core.camera.sim.load_track(track, kw.get("length", 3.0))
    st = SimStepper(core, frame_dt=0.05, proc_s=0.03)
    st.send({"t": "cam_preset", "name": "line"}); st.run(1.0)
    st.send({"t": "autopilot", "on": True}); state["t0"] = st.t
    st.run(t_to + 0.5, until=lambda s: hook(s) or s.core.mode != "auto")
    n = len(shots); cols = 3
    while len(shots) % cols: shots.append(np.zeros_like(shots[0]))
    cv2.imwrite(out, np.vstack([np.hstack(shots[i:i + cols]) for i in range(0, len(shots), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print("shots", n, [e["text"][:50] for e in st.log[-3:]])
    return st, core
if __name__ == "__main__":
    film(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], every=float(sys.argv[5]) if len(sys.argv) > 5 else 0.2)
