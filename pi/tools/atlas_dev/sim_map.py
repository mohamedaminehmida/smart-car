import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE); _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_HERE)))
# mapping accuracy against the simulator's ground truth
import sys, numpy as np, math
import shutil, os
from car.simcar import SimStepper, apply_calibration, make_sim_core
track = sys.argv[1]; T_END = float(sys.argv[2])
d = "/tmp/atl/map"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
TRUTH = {"cam_hfov_deg": 60.0, "cam_height_cm": 9.0}
core = make_sim_core(d + "/c.json", track=track, truth=TRUTH, sessions_root=d + "/s")
c = core.cfg; c.set("session_record", False); c.set("tape_width_cm", 5.0); c.set("auto_model", "atlas")
apply_calibration(c, truth=TRUTH); core.camera.sim.load_track(track, 3.0)
st = SimStepper(core, frame_dt=0.05, proc_s=0.03); sim = st.sim
st.send({"t": "cam_preset", "name": "line"}); st.run(1.0)
# sim world pose at engage vs odometry pose: odometry is reset at engage -> world = sim pose at that time
st.send({"t": "autopilot", "on": True}); t0 = st.t
sx, sz, sth = float(sim.rx), float(sim.rz), float(sim.psi)
print("sim pose attrs", [a for a in dir(sim) if a in ("x", "z", "th", "heading", "yaw")], sx, sz, sth)
P = np.asarray(sim.track.pts, float)
nxt = [0.5]
def chk(s):
    t = s.t - t0
    if t >= nxt[0]:
        nxt[0] += 0.5
        eng = core.atlas; mem = eng.mem; snap = eng.snap
        if snap is None: return False
        odo = core.atlas.map_pose()
        # where does the odometry think the car is, vs the simulator (rear axle?) -> report drift
        # truth tape points -> odometry frame assuming odo frame == sim frame at engage (pose sx,sz,sth)
        s0, c0 = math.sin(sth), math.cos(sth)
        dx, dz = P[:, 0] - sx, P[:, 1] - sz
        Q = np.stack([dx * c0 - dz * s0, dx * s0 + dz * c0], 1)        # in the engage frame (X right, Z ahead) of the sim reference point
        C = mem.to_cell(Q); L = mem.sample(mem.L, C); w = mem.sample(mem.seen_w, C)
        car = np.array(odo[:2]); dist = np.hypot(*(Q - car).T)
        near = (dist < 1.0)
        seen = near & (w > 0.3)
        print("t=%.1f odo(%.2f,%.2f,%.0fdeg) sim(%.2f,%.2f,%.0fdeg) | truth tape cells within 1 m: seen %d, L>1: %d, L<-1 (WRONG free): %d | state %s pan %.0f tilt %.0f" % (
            t, odo[0], odo[1], math.degrees(odo[2]), *( (lambda a, b: (a * c0 - b * s0, a * s0 + b * c0))(sim.rx - sx, sim.rz - sz)), math.degrees(sim.psi - sth),
            seen.sum(), (seen & (L > 1)).sum(), (seen & (L < -1)).sum(), core.auto_state, core.pan, core.tilt))
    return s.core.mode != "auto"
st.run(T_END, until=chk)
