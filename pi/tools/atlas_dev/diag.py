"""Map vs ground truth: python3 tools/atlas_dev/diag.py <track> <t1,t2,...> out_prefix [json kwargs for run()]
At each time (s after engaging): prints map pose vs true pose (engage frame), path end, and writes
out_prefix_<t>.png: evidence map (grey), truth tape (red dots), path (green seen / orange hole / blue predicted),
true car (yellow), map car (cyan). 3 px per 2 cm cell, 2 m x 2 m window around the car, up = +z."""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.dirname(HERE))

import cv2  # noqa
import numpy as np  # noqa

import atlas_bench as B  # noqa


def main():
    track = sys.argv[1]
    times = [float(x) for x in sys.argv[2].split(",")]
    prefix = sys.argv[3]
    kw = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
    if os.environ.get("ATLAS_PATCH"):          # experiments: python code run before the drive
        exec(os.environ["ATLAS_PATCH"], {})
    from car.simcar import SimStepper
    orig_run = SimStepper.run
    state = {"t0": None, "i": 0, "eng0": None}

    def run(self, seconds, until=None):
        if state["t0"] is None and self.core.mode == "auto":
            state["t0"] = self.t
            sim = self.sim
            state["eng0"] = (sim.rx, sim.rz, sim.psi)

            def until2(s):
                t = s.t - state["t0"]
                if state["i"] < len(times) and t >= times[state["i"]]:
                    dump(s, t, prefix, state)
                    state["i"] += 1
                return until(s) if until else False
            return orig_run(self, seconds, until2)
        return orig_run(self, seconds, until)

    SimStepper.run = run
    o = B.run(track, **kw)
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in o.items()})


def dump(st, t, prefix, state):
    core, sim = st.core, st.sim
    eng = core.atlas
    mem = eng.mem
    x0, z0, p0 = state["eng0"]
    s0, c0 = math.sin(p0), math.cos(p0)

    def w2o(P):
        dx, dz = P[:, 0] - x0, P[:, 1] - z0
        return np.stack([dx * c0 - dz * s0, dx * s0 + dz * c0], 1)
    true = w2o(np.array([[sim.rx, sim.rz]]))[0]
    tpsi = sim.psi - p0
    mp = eng.map_pose()
    op = eng.odo.pose
    snap = eng.snap
    path = snap.path if snap else None
    print("t=%.1f true (%.3f,%.3f,%.1f) map (%.3f,%.3f,%.1f) odo (%.3f,%.3f,%.1f) | err map %.1f cm %.1f deg | "
          "end %s | head %s | w %.1f cm | state %s %s" % (
              t, true[0], true[1], math.degrees(tpsi), mp[0], mp[1], math.degrees(mp[2]), op[0], op[1],
              math.degrees(op[2]), 100 * math.hypot(mp[0] - true[0], mp[1] - true[1]), math.degrees(mp[2] - tpsi),
              path.end if path else None, snap.head_reason if snap else "", 100 * (eng.width_m or 0), core.auto_state,
              (core.plan or {}).get("limit")))
    from car.camera_pose import servo_to_pose
    print("      head: target %s  core (%.1f,%.1f)  sim (%.1f,%.1f) -> yaw/pitch core %s sim %s | reason %s | reg %s" % (
        snap.head if snap else None, core.pan, core.tilt, sim.pan, sim.tilt,
        servo_to_pose(core.cfg, core.pan, core.tilt),
        servo_to_pose(core.cfg, sim.pan, sim.tilt), snap.head_reason if snap else "",
        eng.reg.get("last")))
    n = 100
    cc = mem.to_cell(np.array([mp[:2]]))[0]
    c0_, r0_ = int(cc[0]) - n // 2, int(cc[1]) - n // 2
    E = mem.evidence()
    img = np.zeros((n, n, 3), np.uint8)
    for r in range(n):
        rr = r0_ + r
        if 0 <= rr < mem.n:
            lo, hi = max(c0_, 0), min(c0_ + n, mem.n)
            img[r, lo - c0_:hi - c0_, :] = (E[rr, lo:hi] * 255).astype(np.uint8)[:, None]
            seen = mem.seen_w[rr, lo:hi] > 0.35
            img[r, lo - c0_:hi - c0_, 0] = np.maximum(img[r, lo - c0_:hi - c0_, 0], (seen * 60).astype(np.uint8))
    k = 3
    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)

    def px(P):
        C = mem.to_cell(P)
        return [(int((c[0] - c0_ + 0.5) * k), int((c[1] - r0_ + 0.5) * k)) for c in C]
    # truth tape RELATIVE TO THE CAR, placed at the map pose: lies on the map's tape when the map and the
    # map pose agree with each other near the car (what matters for driving)
    Tw = sim.track.pts[sim.track.keep]
    sp, cp = math.sin(sim.psi), math.cos(sim.psi)
    dx, dz = Tw[:, 0] - sim.rx, Tw[:, 1] - sim.rz
    Xc, Zc = dx * cp - dz * sp, dx * sp + dz * cp
    sm, cm = math.sin(mp[2]), math.cos(mp[2])
    T = np.stack([mp[0] + Xc * cm + Zc * sm, mp[1] - Xc * sm + Zc * cm], 1)
    true = np.array(mp[:2]) * 0 + true
    dT = np.hypot(T[:, 0] - mp[0], T[:, 1] - mp[1])
    ahead = (Xc * 0 + Zc > 0.1) & (dT < 1.0)
    idx = np.flatnonzero(ahead)[::6]
    print("      truth ahead (dist m: L / seen_w / E):", " ".join("%.2f:%.1f/%.2f/%.2f" % (dT[i], v, w_, e) for i, v, w_, e in zip(
        idx, mem.sample(mem.L, mem.to_cell(T[idx])), mem.sample(mem.seen_w, mem.to_cell(T[idx])), mem.sample(E, mem.to_cell(T[idx])))))
    for q in px(T[::2]):
        if 0 <= q[0] < n * k and 0 <= q[1] < n * k:
            img[q[1], q[0]] = (0, 0, 255)
    if path is not None:
        for q, kd in zip(px(path.pts), path.kind):
            cv2.circle(img, q, 1, [(0, 255, 0), (0, 160, 255), (255, 80, 0)][int(kd)], -1)
    for P, th, col in ((true, tpsi, (0, 255, 255)), (np.array(mp[:2]), mp[2], (255, 255, 0))):
        a = px(np.array([P]))[0]
        b = px(np.array([P + 0.17 * np.array([math.sin(th), math.cos(th)])]))[0]
        cv2.line(img, a, b, col, 1)
    img = img[::-1].copy()
    cv2.putText(img, "t=%.1f end=%s" % (t, path.end if path else None), (4, 14), 0, 0.45, (255, 255, 255), 1)
    cv2.imwrite("%s_%04.1f.png" % (prefix, t), img)


if __name__ == "__main__":
    main()
