"""[C2] round 5b: the whole-head calibration on a GLOSSY floor.

What the end-to-end simulator showed (docs/CONTRACTS_ROUND5B.md): on the glossy floor the Smart calibration of the
real core fell back to ONE view (quality 60): whenever the head looked up a little, the picture's best straight
bright band was a window (on the wall, or its mirror image in the floor) instead of the tape, those wrong views were
a large share of the sweep, and the whole-head fit bent to half-fit them (edges 52 px off, roll 20 deg). So the servo
gains, the straight-ahead pan, the lever arms and the servo lag were never measured on the real (glossy) floor.

Now: a band that cannot lie flat on the floor is not taken for the tape (tapecal.floor_shape), every straight band of
each view is kept (tapecal.measure_bands) and the tape is TRACKED through the sweep with the known head motion
(calib_solve.select_tape); the final check looks for the tape where the new calibration puts it; the servo lag is
measured with a correlation that the sensor's noise pattern cannot fool.
"""
import os

import numpy as np
import pytest

import sim_world as W
from car import calib_solve, tapecal
from car.calibration import SMART_POSES, image_shift
from car.config import SPEC
from car.simcar import SimStepper, make_sim_core

CAR = W.CAR5
CM3 = (54.0, 1.5, "camera sensor", 54.0)


# ---- the band in one picture ----------------------------------------------------------------------------------------
def test_a_window_is_not_taken_for_the_tape():
    """A bright window with vertical sides, bigger and brighter than the tape: its sides do not meet above it (it
    cannot lie on the floor), so the tape is the band measured; both are listed as candidates."""
    cam = W.head_camera(CAR, 88, 75)
    img = W.RealTape(blobs=0).render(cam, np.random.default_rng(0))
    img[20:200, 400:560] = (245, 245, 242)                    # the window: 160 px wide on every row
    for robust in (False, True):
        b = tapecal.measure_band(img, robust=robust)
        assert b is not None and tapecal.band_width_m(cam, b) * 100 == pytest.approx(3.0, abs=0.15), robust
    bands = tapecal.measure_bands(img)
    assert len(bands) >= 2 and bands[0].score > bands[1].score
    assert any(abs(b.centre(100.0) - 480.0) < 20 for b in bands[1:])          # the window, ranked lower
    assert tapecal.floor_shape(30.0, 30.0, 0.0) < 0.1 and tapecal.floor_shape(10.0, 60.0, 0.2) == 1.0
    assert tapecal.floor_shape(70.0, 50.0, -0.1) < 0.1                         # wider upwards: a mirror image


# ---- tracking the tape through the sweep (no car: fast) ------------------------------------------------------------
def _views_with_decoys(share, seed=0):
    """The sweep's views where, in `share` of them, the best band is a decoy: a tape-like bright streak on the
    floor that is NOT at the same place in every view (a reflection moves with the camera); the real tape is then
    only one of the view's candidate bands."""
    rng = np.random.default_rng(seed)
    tape = W.RealTape()
    out = []
    for k, (dp, dt) in enumerate(SMART_POSES):
        cam = W.head_camera(CAR, 88.0 + dp, 75.0 + dt)
        real = tapecal.measure_band(tape.render(cam, rng), robust=True)
        if real is None or real.n < 30:
            continue
        decoy = None
        if k and (3 * k + seed) % 10 < 10 * share:
            fake = W.RealTape(tape_x=float(rng.choice([-1, 1])) * rng.uniform(0.05, 0.09), tape=0.04)
            decoy = tapecal.measure_band(fake.render(cam, rng), robust=True)
        if decoy is not None and decoy.n >= 30:
            out.append(tapecal.View(88.0 + dp, 75.0 + dt, decoy, None, (640, 480), decoy, [decoy, real]))
        else:
            out.append(tapecal.View(88.0 + dp, 75.0 + dt, real, None, (640, 480), real, [real]))
    return out


def _solve(views, track=True):
    cfg = {k: p.default for k, p in SPEC.items()}
    base = dict(tapecal.chain_params(cfg), cam_calib_pan=88.0, cam_calib_tilt=75.0)
    inputs = {"kind": "smart", "tape_cm": 3.0, "ruler_cm": None, "ruler_pose": [88.0, 75.0], "p0": 88.0, "t0": 75.0,
              "track": track}
    return calib_solve.solve_all(views, inputs, base, CM3)


@pytest.mark.parametrize("seed", [0, 1])
def test_the_tape_is_tracked_when_reflections_win_most_views(seed):
    views = _views_with_decoys(0.6, seed)
    assert sum(v.band is not v.cands[-1] for v in views) >= 5
    blind = _solve(views, track=False)
    assert not (blind["ok"] and blind["level"] == "chain")                  # the round-5 solver: bent by the decoys
    rep = _solve(views)
    assert rep["ok"] and rep["level"] == "chain" and rep["quality"] >= 85, rep["explain"]
    P = rep["params"]
    for k, tol in (("cam_height_cm", 0.2), ("cam_hfov_deg", 1.5), ("cam_roll_deg", 0.3), ("cam_pan_gain", 0.03),
                   ("cam_tilt_gain", 0.04)):
        assert P[k] == pytest.approx(CAR[k], abs=tol), k
    assert P["cam_pitch_deg"] == pytest.approx(CAR["cam_pitch_deg"], abs=0.5)
    tr = rep["tracking"]
    assert tr["used"] and len(tr["changed"]) >= 5 and tr["signs"] == [-1.0, 1.0]
    assert any("Tape tracked" in e for e in rep["explain"])


def test_tracking_changes_nothing_on_a_clean_sweep():
    views = _views_with_decoys(0.0)
    rep = _solve(views)
    assert rep["ok"] and rep["level"] == "chain" and not rep["tracking"]["changed"] and not rep["tracking"]["left_out"]


def test_image_shift_ignores_a_repeating_noise_pattern():
    """The camera's own noise pattern repeats (fixed-pattern noise; the simulator cycles 6 noise frames): phase
    correlation locked onto it ("the picture did not move") and the servo lag came out 0.3-0.5 s."""
    rng = np.random.default_rng(0)
    scene = np.clip(100 + 25 * np.sin(np.arange(240)[None, :] / 9.0) + rng.normal(0, 6, (120, 240)), 0, 255)
    noise = rng.normal(0, 4, (120, 160))
    ref = (scene[:, 40:200] + noise).astype(np.float32)
    img = (scene[:, 71:231] + noise).astype(np.float32)                    # same noise, scene 31 px to the left
    dx, dy, resp = image_shift(ref, img)
    assert dx == pytest.approx(-31.0, abs=0.5) and abs(dy) < 0.5 and resp > 0.5


# ---- the whole flow on the end-to-end simulated car -----------------------------------------------------------------
def _layout_b(sim):
    """Another room: a big window in the far wall right of the track (its mirror image lies against the tape in
    the line view) and one in the left wall, a shinier floor."""
    x0, x1, z0, z1 = sim.room
    cx = 0.5 * (x0 + x1)
    sim.windows = [np.array([(cx + 0.3, 0.5, z1), (cx + 1.4, 0.5, z1), (cx + 1.4, 2.0, z1), (cx + 0.3, 2.0, z1)]),
                   np.array([(x0, 0.6, z0 + 0.8), (x0, 0.6, z0 + 2.4), (x0, 2.0, z0 + 2.4), (x0, 2.0, z0 + 0.8)])]
    sim.truth["gloss"] = 0.8


def _smart_on_sim(tmp_path, glossy, seed, layout="A"):
    """E's repro: fresh settings, straight 1.5 m tape (3 cm), Line view, open the dialog, Smart calibration."""
    core = make_sim_core(str(tmp_path / "c.json"), track="straight", sessions_root=str(tmp_path / "s"), seed=seed)
    core.cfg.set("tape_width_cm", 3.0)
    core.cfg.set("sim_reflections", glossy)
    core.camera.sim.load_track("straight", 1.5)
    if layout == "B":
        _layout_b(core.camera.sim)
    st = SimStepper(core, frame_dt=0.1)
    st.send({"t": "cam_preset", "name": "line"})
    st.run(1.5)
    st.send({"t": "calib_open"})
    st.run(1.0)
    st.send({"t": "calib_run", "step": "smart", "tape_cm": 3.0})
    st.run(300.0, until=lambda s: not s.core.calib.running and s.t > 1.0)
    assert not core.calib.running
    return core, st, core.calib.results.get("smart") or {}


@pytest.mark.parametrize("glossy, seed, layout", [(True, 0, "A"), (True, 1, "B"), (False, 0, "A")])
def test_whole_head_calibration_on_the_simulated_floor(tmp_path, glossy, seed, layout):
    core, st, r = _smart_on_sim(tmp_path, glossy, seed, layout)
    assert r.get("ok") and r["level"] == "chain" and r["quality"] >= 85, (core.calib.error, r.get("explain"))
    cfg, tr = core.cfg, core.camera.sim.truth
    assert cfg["cam_calib_tilt"] == 120 and cfg["cam_calibrated"]
    # (the simulator draws the tape ~1.5 px too wide: that alone puts the camera angle 0.4 deg high)
    assert cfg["cam_pitch_deg"] == pytest.approx(tr["cam_pitch_deg"], abs=0.5)
    assert cfg["cam_height_cm"] == pytest.approx(tr["cam_height_cm"], abs=0.3)
    assert cfg["cam_hfov_deg"] == pytest.approx(tr["cam_hfov_deg"], abs=1.5)
    assert cfg["cam_pan_gain"] == pytest.approx(tr["cam_pan_gain"], abs=0.03)
    assert cfg["cam_tilt_gain"] == pytest.approx(tr["cam_tilt_gain"], abs=0.03)
    assert cfg["cam_calib_pan"] == pytest.approx(tr["cam_calib_pan"], abs=0.5)
    assert abs(cfg["cam_roll_deg"]) < 0.3
    for k in ("cam_pan_arm_cm", "cam_lens_arm_cm", "cam_lens_up_cm"):
        assert cfg[k] == pytest.approx(tr[k], abs=0.3), k
    # the servo lag as the frames see it: servo 80 ms + slew + camera 50 ms + half the exposure (about 0.146 s)
    assert cfg["cam_servo_lag_s"] == pytest.approx(tr["cam_servo_lag_s"] + tr["latency_s"] + 0.015, abs=0.025)
    assert r["final_width_cm"] == pytest.approx(3.0, abs=0.15)
    if not glossy:
        return
    # after this calibration the driving self-check must not cry wolf on the glossy floor at guide speed
    st.send({"t": "calib_close"})
    st.run(0.5)
    core.cfg.set("drive_profile", "guide")
    core.camera.sim.load_track("straight", 2.5)
    if layout == "B":
        _layout_b(core.camera.sim)
    st.send({"t": "cam_preset", "name": "line"})
    st.run(1.0)
    st.run(4.0, until=lambda s: s.core.line_ready)
    st.send({"t": "autopilot", "on": True})
    assert core.mode == "auto"
    st.run(30.0, until=lambda s: s.core.mode != "auto")
    texts = [e["text"] for e in st.log]
    assert not any("Calibration looks wrong" in t for t in texts), texts
    w = core.calib.watch.snapshot()
    assert w["state"] in ("ok", "unknown") and (w["ratio"] is None or abs(w["ratio"] - 1.0) < 0.1), w
    assert core.camera.sim.travelled > 1.5
