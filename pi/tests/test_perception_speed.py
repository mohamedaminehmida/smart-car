"""[P3] round 5b: a faster, more robust perception.

* The faster code computes the same numbers as before where it claims to (percentiles from histograms, the
  thickness profile, the row-by-row trace, the camera of one frame, the floor point grid): checked against the
  former implementations, kept here as references.
* vision_fast on / off: the same detections on the real recordings.
* A tape running between two window reflections is followed with the reflection-proof floor level (Param
  tape_floor_jump = 35; off by default for now), in the end-to-end simulator.
* A box cut by the top of the picture (the steep Auto view) is an obstacle; a flat brown sheet is not; with the
  Auto view the car waits in front of a box on the line and drives on when it is taken away.
* tools/bench_cpu.py runs (smoke test) and every vision frame carries its stage timings (res.debug["ms"]).
"""
import math
import os
import pathlib
import sys

import numpy as np
import pytest

from car.geometry import CameraModel
from car.tape_detector import TapeDetector, _FrameCamera, _PointGrid

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(os.path.dirname(HERE), "tools")


# ---------------------------------------------------------------------------------- the same numbers as before
def test_block_percentiles_are_numpys():
    rng = np.random.default_rng(1)
    for trial in range(120):
        H, W = int(rng.integers(8, 120)), int(rng.integers(16, 140))
        L = rng.integers(0, 256, (H, W)).astype(np.uint8)
        if trial % 3 == 0:
            L = (L // 40 * 40).astype(np.uint8)              # many equal values
        ys, xs = np.linspace(0, H, 7).astype(int), np.linspace(0, W, 9).astype(int)
        ref = np.zeros((6, 8), np.float32)
        for i in range(6):
            for j in range(8):
                ref[i, j] = np.percentile(L[ys[i]:ys[i + 1], xs[max(j - 1, 0)]:xs[min(j + 2, 8)]], 25)
        assert np.array_equal(ref, TapeDetector._block_percentiles(L, ys, xs, 25))


def _profile_before(ys, xs, nb=8):
    """TapeDetector._profile of round 5 (np.cov + lexsort)."""
    P = np.stack([xs, ys], 1).astype(np.float64)
    m = P.mean(0)
    cov = np.cov((P - m).T) + 1e-6 * np.eye(2)
    ev, evec = np.linalg.eigh(cov)
    ax = evec[:, 1]
    perp = np.array([-ax[1], ax[0]])
    a, p = (P - m) @ ax, (P - m) @ perp
    span = a.max() - a.min() + 1e-9
    bi = np.clip(((a - a.min()) / span * nb).astype(int), 0, nb - 1)
    ps = p[np.lexsort((p, bi))]
    counts = np.bincount(bi, minlength=nb)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    sy, sx = np.bincount(bi, weights=P[:, 1], minlength=nb), np.bincount(bi, weights=P[:, 0], minlength=nb)
    rows, thick = [], []
    for i in range(nb):
        cnt = counts[i]
        if cnt < 8:
            continue
        st = starts[i]
        rows.append(sy[i] / cnt)
        thick.append(ps[st + int(0.95 * (cnt - 1))] - ps[st + int(0.05 * (cnt - 1))] + 1)
    return np.array(rows), np.array(thick), a.max() - a.min()


def test_thickness_profile_is_the_same():
    rng = np.random.default_rng(2)
    for n in (40, 500, 5000, 20000):
        ys = rng.integers(0, 300, n)
        xs = (ys * rng.uniform(-0.6, 0.6) + rng.integers(0, 25, n)).astype(np.int64)
        r0, t0, l0 = _profile_before(ys, xs)
        r1, t1, _, l1, _ = TapeDetector._profile(ys, xs)
        assert np.allclose(r0, r1, atol=1e-9) and np.allclose(t0, t1, atol=1e-6) and abs(l0 - l1) < 1e-6


def _trace_before(comp, hv, g_peak, min_rows=12):
    """TapeDetector._trace_from_bottom of round 5 (numpy on every row)."""
    ys = np.nonzero(comp.any(1))[0]
    if ys.size < min_rows:
        return None
    out = np.zeros_like(comp)
    prev_c, k, widths, misses = None, None, [], 0
    for v in range(ys.max(), ys.min() - 1, -1):
        on = np.r_[0, comp[v].astype(np.int8), 0]
        st, en = np.nonzero(np.diff(on) == 1)[0], np.nonzero(np.diff(on) == -1)[0]
        if st.size == 0:
            misses += 1
            if misses > 4:
                break
            continue
        centres = (st + en) / 2
        i = int(np.argmin(np.abs(centres - prev_c))) if prev_c is not None else int(np.argmax(en - st))
        a, b = int(st[i]), int(en[i])
        dist = max(v - hv, 1.0)
        if k is None:
            widths.append((b - a) / dist)
            if len(widths) >= 8:
                k = float(np.median(widths))
        else:
            exp = k * dist
            if b - a > 1.6 * exp:
                e = int(round(exp))
                if g_peak[v, a] >= g_peak[v, b - 1]:
                    b = a + e
                else:
                    a = b - e
            elif b - a < 0.35 * exp:
                misses += 1
                if misses > 4:
                    break
                continue
        if prev_c is not None and abs((a + b) / 2 - prev_c) > max(6, 0.6 * (b - a)):
            misses += 1
            if misses > 4:
                break
            continue
        misses = 0
        out[v, a:b] = True
        prev_c = (a + b) / 2
    return out if out.sum() > 0 else None


def test_row_by_row_trace_is_the_same():
    rng = np.random.default_rng(3)
    for trial in range(40):
        H, W = 120, 160
        comp = np.zeros((H, W), bool)
        hv = -40.0
        x = 80.0
        for v in range(H - 1, 10, -1):           # a tape narrowing upwards, a glow attached on some rows, holes
            w = 0.25 * (v - hv)
            x += rng.normal(0, 0.8)
            if rng.random() < 0.05:
                continue
            a, b = int(x - w / 2), int(x + w / 2)
            if 40 < v < 70 and trial % 2:
                b += int(rng.integers(5, 30))
            comp[v, max(a, 0):min(b, W)] = True
            if rng.random() < 0.1:
                comp[v, int(rng.integers(0, W)):int(rng.integers(0, W))] = True
        g = rng.random((H, W)).astype(np.float32)
        ref, new = _trace_before(comp, hv, g), TapeDetector._trace_from_bottom(comp, hv, g)
        assert (ref is None) == (new is None) and (ref is None or np.array_equal(ref, new))


def test_frame_camera_is_the_camera_model():
    cam = CameraModel(width=400, height=300, hfov_deg=54, height_m=0.08, pitch_deg=33, yaw_deg=7, roll_deg=1.5,
                      lens_x_m=0.01, lens_z_m=0.02)
    fast = _FrameCamera(cam)
    u, v = np.meshgrid(np.linspace(0, 399, 21), np.linspace(0, 299, 17))
    X0, Z0 = cam.pixel_to_ground(u, v)
    X1, Z1 = fast.pixel_to_ground(u, v)
    assert np.array_equal(np.isnan(X0), np.isnan(X1)) and np.allclose(X0, X1, equal_nan=True) \
        and np.allclose(Z0, Z1, equal_nan=True)
    X, Z = np.linspace(-0.3, 0.3, 50), np.linspace(0.1, 1.2, 50)
    assert np.allclose(cam.ground_to_pixel(X, Z), fast.ground_to_pixel(X, Z))
    assert fast.horizon_v() == cam.horizon_v() and fast.height_m == cam.height_m


def test_point_grid_finds_every_close_point():
    rng = np.random.default_rng(4)
    pts = rng.uniform(-0.5, 0.5, (3000, 2))
    grid = _PointGrid(pts, 0.03)
    for q in rng.uniform(-0.55, 0.55, (200, 2)):
        near = grid.near(q)
        assert np.all(np.diff(near) > 0)                       # ascending, no repeats: the same order as before
        close = np.flatnonzero(np.hypot(*(pts - q).T) < 0.03)
        assert set(close) <= set(near.tolist())


# ---------------------------------------------------------------------------------- real recordings
@pytest.fixture(scope="module")
def real_sessions():
    sys.path.insert(0, TOOLS)
    import replay
    folders = replay.session_folders()
    if not folders:
        pytest.skip("real test data not present")
    return replay, [replay.load_session(f) for f in folders[:3]]


def test_fast_and_slow_paths_find_the_same_tape(real_sessions):
    replay, sessions = real_sessions
    labels = replay.load_labels()
    for s in sessions:
        lab = ((labels.get("sessions") or {}).get(s["name"]) or {}).get("frames")
        on = {}
        for fast in (True, False):
            cfg = replay.make_config(s["meta"].get("config"), {"vision_fast": fast}, "tape")
            rows, _, _ = replay.replay_frames(s["frames"], replay.session_times(s), cfg, "tape", s, lab)
            on[fast] = sum(1 for r in rows if (r.get("judge") or {}).get("on_tape"))
        assert on[True] >= 10 and abs(on[True] - on[False]) <= 1, (s["name"], on)


def test_every_frame_carries_its_stage_timings(real_sessions):
    replay, sessions = real_sessions
    s = sessions[0]
    cfg = replay.make_config(s["meta"].get("config"), {}, "tape")
    rows, results, per = replay.replay_frames(s["frames"][:5], replay.session_times(s)[:5], cfg, "tape", s,
                                              keep_results=True)
    ms = results[-1][2].debug["ms"]
    assert {"floor_model", "tape.prep", "tape.score", "tape.trace"} <= set(ms)
    assert all(v >= 0.0 for v in ms.values())


# ---------------------------------------------------------------------------------- end to end (simulator)
sys.path.insert(0, HERE)


def _e2e():
    import test_end_to_end as e2e
    return e2e


def test_tape_between_two_window_reflections(tmp_path):
    """Round 5: "two windows framing the tape straight ahead hide it completely in their reflections" (the
    simulator moved one window away). The windows are put back on either side of the tape: the tape between their
    reflections is followed to the end, without a loss."""
    e2e = _e2e()
    core, st = e2e.make(pathlib.Path(tmp_path), "straight", length=3.0, view_look_min_cm=70, tape_floor_jump=35)
    sim = core.camera.sim
    z1 = sim.room[3]
    sim.windows = [np.array([(-1.0, 0.5, z1), (-0.25, 0.5, z1), (-0.25, 2.2, z1), (-1.0, 2.2, z1)]),
                   np.array([(0.25, 0.5, z1), (1.0, 0.5, z1), (1.0, 2.2, z1), (0.25, 2.2, z1)])]
    missed = []
    step = core.vision.step

    def vision_step(frame, ts, fid):
        res = step(frame, ts, fid)
        if core.mode == "auto" and not res.found:
            missed.append(fid)
        return res
    core.vision.step = vision_step
    e2e.engage(st)
    s = e2e.drive(st, 14.0)
    assert "lost" not in s["kinds"], s["texts"]
    assert s["travelled"] > 2.2 and s["max_err"] < 0.03, (s["travelled"], s["max_err"])
    assert not missed, missed               # (without the reflection-proof floor level: 4 frames without the tape)


def _sim_camera_frame(tmp_path, ahead, **box):
    """A frame of the simulated car standing at the start of a straight tape, head at its (steep) Auto view, with a
    box `ahead` metres in front of the front axle."""
    from car.simcar import SimStepper, apply_calibration, make_sim_core
    core = make_sim_core(str(tmp_path / "c.json"), track="straight", sessions_root=str(tmp_path / "s"))
    core.cfg.set("tape_width_cm", 3.0)
    apply_calibration(core.cfg)
    core.camera.sim.load_track("straight", 2.0)
    st = SimStepper(core, frame_dt=0.1)
    core.camera.sim.place_box(ahead, **box)
    st.send({"t": "cam_preset", "name": "line"})
    st.run(1.5)
    return core


def test_a_box_cut_by_the_top_of_the_picture_is_an_obstacle(tmp_path):
    core = _sim_camera_frame(tmp_path / "box", 0.40)
    per, frame = core.vision.perception, core.vision.frame
    found = per._obs.detect(frame, 0.0)
    assert found and "top_cut" in found[0].flags and "height_lower_bound" in found[0].flags
    assert 0.25 < found[0].distance_m < 0.4
    flat = _sim_camera_frame(tmp_path / "flat", 0.55, d=0.4, height=0.004)       # a brown sheet on the floor
    assert flat.vision.perception._obs.detect(flat.vision.frame, 0.0) == []


def test_waits_for_a_box_with_the_steep_auto_view(tmp_path):
    """test_end_to_end's box, with the Auto view (the "open issue" of round 5: the camera did not see the box)."""
    e2e = _e2e()
    core, st = e2e.make(pathlib.Path(tmp_path), "straight", length=2.0)
    st.sim.place_box(0.7)
    e2e.engage(st)
    st.run(8.0)
    assert core.mode == "auto" and core.blocked, [e["text"] for e in st.log]
    x0 = st.sim.travelled
    assert 0.12 < 0.7 - 0.075 - x0 < 0.45
    st.sim.clear_boxes()
    s = e2e.drive(st, 8.0, until=lambda s: s.sim.travelled > x0 + 0.25)
    assert st.sim.travelled > x0 + 0.25, s["texts"]


# ---------------------------------------------------------------------------------- the benchmark tool
def test_bench_cpu_runs(tmp_path):
    sys.path.insert(0, TOOLS)
    import bench_cpu
    sessions = sorted(bench_cpu.glob.glob(os.path.join(HERE, "data", "real", "sessions", "*")))
    args = ["--frames", "4", "--sim-seconds", "1", "--json", str(tmp_path / "b.json")]
    args += ["--video", sessions[0]] if sessions else ["--sessions", str(tmp_path)]
    line = bench_cpu.main(args)
    assert line.startswith("BENCH") and "tick" in line and (not sessions or "video vision" in line)
    assert math.isfinite(float(line.split("tick ")[1].split("/")[0]))
