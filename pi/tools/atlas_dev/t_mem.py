import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE); _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_HERE)))
import sys, time, math, numpy as np, cv2
from car.geometry import CameraModel
from car.atlas.memory import LineMemory
from car.atlas.path import PathTracer
from car.atlas.vision import PW, PH

def track_pts():
    # straight 0.6 m, then a 90 deg right bend radius 0.4, then straight 0.8
    P = [(0.0, z) for z in np.arange(-0.3, 0.6, 0.01)]
    for a in np.arange(0, math.pi / 2, 0.01 / 0.4):
        P.append((0.4 - 0.4 * math.cos(a), 0.6 + 0.4 * math.sin(a)))
    P += [(0.4 + x, 1.0) for x in np.arange(0, 0.8, 0.01)]
    return np.array(P)
T = track_pts()
def render(cam, pose, tape=0.05):
    us, vs = np.meshgrid(np.arange(PW) + 0.5, np.arange(PH) + 0.5)
    X, Z = cam.pixel_to_ground(us, vs)
    th = pose[2]; s, c = math.sin(th), math.cos(th)
    wx = pose[0] + X * c + Z * s; wz = pose[1] - X * s + Z * c
    ok = np.isfinite(wx) & (np.hypot(X, Z) < 3)
    p = np.zeros((PH, PW), np.float32)
    W = np.stack([wx[ok], wz[ok]], 1)
    d = np.full(len(W), 9.0)
    for i in range(0, len(T), 2):
        d = np.minimum(d, np.hypot(W[:, 0] - T[i, 0], W[:, 1] - T[i, 1]))
    p[ok] = (d < tape / 2).astype(np.float32)
    return p
mem = LineMemory(); tr = PathTracer(mem)
# drive along the track exactly, head: alternating far / near, yaw towards the bend
ts = []; errs = []
s_idx = 30; t = 0.0
for step in range(60):
    i = s_idx + step * 2
    p0, p1 = T[i], T[i + 3]
    th = math.atan2(p1[0] - p0[0], p1[1] - p0[1])
    pose = (p0[0], p0[1], th)
    pitch = 20.0 if step % 4 < 2 else 38.0
    yaw = 0.0 if step < 15 else 20.0
    cam = CameraModel(width=PW, height=PH, hfov_deg=60, height_m=0.09, pitch_deg=pitch, yaw_deg=yaw, lens_z_m=0.0)
    p = render(cam, pose)
    a = time.time()
    mem.recenter(pose); mem.fade(t, step * 0.02)
    mem.integrate(p, cam, pose, t, v_top=max(0, cam.horizon_v() + 6))
    path = tr.trace(pose, t, tape_m=0.05)
    ts.append(time.time() - a); t += 0.1
    if path is not None:
        seen = path.pts[path.kind < 2]
        e = [np.min(np.hypot(T[:, 0] - q[0], T[:, 1] - q[1])) for q in seen]
        pe = [np.min(np.hypot(T[:, 0] - q[0], T[:, 1] - q[1])) for q in path.pts[path.kind == 2]]
        errs.append((max(e), path.seen_len, max(pe) if pe else 0, path.end))
    else: errs.append(None)
print("ms/frame median %.2f max %.2f" % (1000 * np.median(ts), 1000 * max(ts)))
for k in (0, 5, 10, 20, 30, 40, 59): print(k, errs[k])
E = (mem.evidence() * 255).astype(np.uint8); img = cv2.cvtColor(E, cv2.COLOR_GRAY2BGR)
for q, kd in zip(mem.to_cell(path.pts), path.kind): cv2.circle(img, (int(q[0]), int(q[1])), 1, (0, 255, 0) if kd == 0 else (0, 0, 255), -1)
cv2.imwrite("/home/claude/an/mem.png", cv2.resize(img[::-1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
