"""[C] round 5: robust, self-explaining calibration and the "Check my setup" self-test.

Every real-world pitfall we could think of is simulated with the REAL tape (tests/sim_world.py RealTape: 3 cm,
wrinkled with crease lines, glossy grey-green floor, reflections, short / curved / misaligned tape, dark or blurred
pictures) and must either calibrate within tolerance or fail with the RIGHT explanation. Plus: the review
(Accept / Reject), the calibration log and its offline replay, the pre-check, the presets and the self-test."""
import json
import os
import time
import zipfile

import cv2
import numpy as np
import pytest

import sim_world as W
from car import calib_guide, calib_log, calib_solve, session_log, tapecal
from car.calibration import SMART_POSES
from car.config import SPEC
from car.core import CarCore
from car.hardware import NullHardware
from car.selftest import judge_shift

CAR = W.CAR5                                   # the team's car of round 5: CM3 (54 deg), lens 8 cm, 3 cm tape
CM3 = {"model": "imx708", "hfov_deg": 54.0, "crop_fraction": 1.0}
OLD_CFG = dict(cam_height_cm=9.0, cam_pitch_deg=19.96, cam_hfov_deg=60.26, cam_calib_tilt=70, line_pan=87,
               line_tilt=62, cam_calibrated=True,            # a wrong saved geometry, as on the first real runs
               cam_servo_lag_s=0.08)                         # = W.HeadSim's true lag (these runs do not measure it)
TRUTH = ("cam_height_cm", "cam_hfov_deg", "cam_roll_deg", "cam_pan_gain", "cam_tilt_gain")


# ---- helpers --------------------------------------------------------------------------------------------------------
def _core(tmp_path, head, scene, pan=88.0, tilt=75.0, info=None, **cfg):
    core = CarCore(str(tmp_path / "c.json"), NullHardware(), "synthetic")
    for k, v in dict(OLD_CFG, **cfg).items():
        core.cfg.set(k, v)
    if info:
        core.camera.info = dict(info)
    sim = W.HeadSim(core, head, scene)
    core.pan_t, core.tilt_t = pan, tilt
    sim.run(1.0)
    return core, sim


def _calibrate(core, sim, step="smart", limit=120.0, **msg):
    core.handle(dict(dict(tape_cm=3.0, lag=False), t="calib_run", step=step, **msg), core.driver)
    assert core.calib.running, core.calib.error
    sim.run(until=lambda: not core.calib.running, limit=limit)
    assert not core.calib.running
    return core.calib.results.get(step) or {}


def _close_to_truth(cfg, head, tol=None):
    tol = dict({"cam_height_cm": 0.2, "cam_hfov_deg": 1.5, "cam_roll_deg": 0.3, "cam_pan_gain": 0.03,
                "cam_tilt_gain": 0.04}, **(tol or {}))
    for k in TRUTH:
        assert cfg[k] == pytest.approx(head[k], abs=tol[k]), k


def _views(head, tape, offsets=SMART_POSES, p0=88.0, t0=75.0, seed=0):
    """What the sweep measures, without the car: one rendered frame per pose, both band measurements."""
    rng = np.random.default_rng(seed)
    out = []
    for dp, dt in offsets:
        cam = W.head_camera(head, p0 + dp, t0 + dt)
        img = tape.render(cam, rng)
        b, br = tapecal.measure_band(img), tapecal.measure_band(img, robust=True)
        ok = lambda x: x if x is not None and x.n >= 30 and x.frac >= 0.5 else None  # noqa: E731
        if ok(b) or ok(br):
            out.append(tapecal.View(p0 + dp, t0 + dt, ok(b), None, (640, 480), ok(br)))
    return out


def _solve(views, tape_cm=3.0, ruler=None, info=CM3, head=CAR, p0=88.0, t0=75.0, cfg=None):
    base = dict(tapecal.chain_params(dict(OLD_CFG, **(cfg or {}))), cam_calib_pan=p0, cam_calib_tilt=t0)
    fov = calib_solve.fov_prior(dict(dict((k, p.default) for k, p in SPEC.items()), **(cfg or {})), info)
    inputs = {"kind": "smart", "tape_cm": tape_cm, "ruler_cm": ruler, "ruler_pose": [p0, t0], "p0": p0, "t0": t0}
    return calib_solve.solve_all(views, inputs, base, fov)


# ---- the tape band on the real tape -----------------------------------------------------------------------------------
@pytest.mark.parametrize("name, kw", [
    ("creases", {}), ("reflection beside", dict(reflections=[(0.05, 0.03, 215)], blobs=8)),
    ("two reflections, one brighter than the tape", dict(reflections=[(-0.04, 0.02, 235), (0.07, 0.05, 200)], blobs=15)),
    ("harsh wrinkles", dict(wrinkle=3.0, creases=60)), ("dark and blurred", dict(light=0.5, blur_px=1.5))])
def test_robust_band_finds_the_real_tape(name, kw):
    """Crease lines cut the tape's rows into pieces and a reflection may merge with it far away: the round-4
    measurement then misses the tape or measures the reflection; the robust one traces the tape."""
    tape = W.RealTape(**kw)
    for pan, tilt in ((88, 75), (88, 60), (98, 85)):
        cam = W.head_camera(CAR, pan, tilt)
        img = tape.render(cam, np.random.default_rng(1))
        b = tapecal.measure_band(img, robust=True)
        assert b is not None and b.n >= 60, (name, pan, tilt)
        assert tapecal.band_width_m(cam, b) * 100 == pytest.approx(3.0, abs=0.12), (name, pan, tilt)
        assert b.sharp > tapecal.SOFT_EDGE and b.mode == "robust"
        d = tapecal.Band.from_dict(json.loads(json.dumps(b.as_dict())))
        assert d.edges(300.0) == pytest.approx(b.edges(300.0), abs=0.01) and d.sharp == pytest.approx(b.sharp, abs=1e-3)


# ---- the solver's levels on the pitfalls (no car: fast) --------------------------------------------------------------
@pytest.mark.parametrize("name, kw, tol", [
    ("short tape (40 cm)", dict(length=0.4), None),
    ("curved after 35 cm", dict(curve_radius=0.6, straight_m=0.35), None),
    ("dark, blurred", dict(light=0.5, blur_px=1.5), None),
    ("crumpled: looks 8 % narrower", dict(width_scale=0.92), {"cam_height_cm": 0.8})])
def test_solver_copes_with_the_pitfalls(name, kw, tol):
    rep = _solve(_views(CAR, W.RealTape(**kw)))
    assert rep["ok"] and rep["level"] == "chain", (name, rep["explain"])
    P = rep["params"]
    _close_to_truth(P, CAR, tol)


def test_misaligned_tape_defines_straight_ahead_and_the_rest_stays_right():
    """The car stands 4 deg off the tape: nothing in the pictures can tell it from a turned head, so 'straight
    ahead' follows the tape (README) - every other value stays right."""
    rep = _solve(_views(CAR, W.RealTape(tape_psi_deg=4.0, tape_x=0.02)))
    assert rep["ok"]
    assert rep["params"]["cam_calib_pan"] == pytest.approx(88.0 - 4.0, abs=0.4)
    _close_to_truth(rep["params"], CAR)


def test_few_views_fall_back_to_fewer_unknowns_then_one_view():
    tape = W.RealTape()
    few = _views(CAR, tape, ((0, 0), (0, 7), (6, 0), (-6, 0)))
    rep = _solve(few, info=CM3)
    assert rep["ok"] and rep["level"] == "fov_fixed"
    assert rep["params"]["cam_hfov_deg"] == 54.0                     # the sensor's value, fixed
    assert any("Not tried: the whole head" in e for e in rep["explain"])
    assert rep["params"]["cam_height_cm"] == pytest.approx(8.0, abs=0.2)
    one = _views(CAR, tape, ((0, 0),))
    rep = _solve(one, info=CM3)
    assert rep["ok"] and rep["level"] == "single" and rep["quality"] <= calib_solve.LEVEL_CAP["single"]
    assert rep["params"]["cam_height_cm"] == pytest.approx(8.0, abs=0.25)
    assert any("Kept from before" in e for e in rep["explain"])
    rep = _solve([], info=CM3)                                       # nothing at all: manual numbers, nothing saved
    assert not rep["ok"] and rep["level"] == "manual" and rep["params"] is None


def test_soft_reflections_are_left_out_before_the_fit():
    views = _views(CAR, W.RealTape(reflections=[(-0.04, 0.02, 235), (0.07, 0.05, 200)], blobs=15))
    rep = _solve(views)
    assert rep["ok"] and rep["dropped_views"]
    _close_to_truth(rep["params"], CAR)
    assert any("left out" in e for e in rep["explain"])


def test_ruler_diagnosis():
    d = calib_solve.diagnose_ruler(8.1, 8.0, 0.05, 3.0)
    assert d["ok"] and d["kind"] == "agree"
    d = calib_solve.diagnose_ruler(9.3, 8.0, 0.05, 3.0)               # measured to the top of the camera
    assert not d["ok"] and not d["hard"] and d["kind"] == "camera_top" and "TOP of the camera" in d["fix"]
    assert d["suggest_cm"] == 8.0
    d = calib_solve.diagnose_ruler(8.0, 13.3, 0.05, 5.0)              # typed 5 cm for the 3 cm tape
    assert d["hard"] and "tape width" in d["fix"] and d["implied_tape_cm"] == pytest.approx(3.0, abs=0.05)


def test_fov_prior_sources(tmp_path):
    from car.config import Config
    cfg = Config(str(tmp_path / "c.json"))
    v, s, src, sensor = calib_solve.fov_prior(cfg, CM3)
    assert (v, s, sensor) == (54.0, 1.5, 54.0) and "sensor" in src
    cfg.set("calib_expect_camera", "cm2")
    assert calib_solve.fov_prior(cfg, {})[:2] == (62.2, 3.0)
    cfg.set("calib_fov_prior", "free")
    assert calib_solve.fov_prior(cfg, CM3)[1] == 15.0


# ---- the whole flow on the simulated car -------------------------------------------------------------------------------
def test_review_accept_reject_log_and_replay(tmp_path):
    """From the console: the result WAITS (nothing saved), the picture shows before / after; Reject keeps the old
    calibration; Accept saves it. Each run leaves a log that tools/calib_replay.py solves again identically."""
    head = dict(CAR)
    core, sim = _core(tmp_path, head, W.real_scene(), info=CM3)
    cfg = core.cfg
    core.handle({"t": "calib_open"}, core.driver)
    sim.run(1.0)
    pre = core.snapshot()["calib"]["precheck"]
    assert pre["verdict"] in ("green", "amber") and pre["items"][0]["text"] == "I see the tape: yes"
    before = {k: cfg[k] for k in TRUTH}
    home = (core.pan_t, core.tilt_t)
    r = _calibrate(core, sim, review=True, height_cm=8.0)
    assert r["ok"] and r["decision"] == "waiting" and core.calib.pending is not None
    assert {k: cfg[k] for k in TRUTH} == before and cfg["cam_calib_quality"] == 0      # nothing saved yet
    snap = core.snapshot()
    json.dumps(snap)
    assert snap["calib"]["pending"]["quality"] == r["quality"]
    # ([T2] round 5b: from the 70 cm Auto view the old, wrong geometry may not measure the band at all - its far part
    # lies above that geometry's horizon: None is "wrong" too)
    assert r["final_width_cm"] == pytest.approx(3.0, abs=0.1)
    assert r["final_width_before_cm"] is None or abs(r["final_width_before_cm"] - 3.0) > 0.3
    img = core.vision.perception.render("raw", core.vision.frame, core.vision.result)
    assert np.abs(img.astype(int) - core.vision.frame.astype(int)).sum() > 0          # rings drawn
    core.handle({"t": "calib_reject"}, core.driver)
    assert core.calib.pending is None and {k: cfg[k] for k in TRUTH} == before
    assert (core.pan_t, core.tilt_t) == home
    r = _calibrate(core, sim, review=True)
    core.handle({"t": "calib_accept"}, core.driver)
    assert r["decision"] == "accepted" and cfg["cam_calibrated"] and cfg["cam_calib_quality"] == r["quality"]
    assert abs(cfg["cam_calib_time"] - time.time()) < 60
    _close_to_truth(cfg, head)
    sim.run(1.0)
    assert core.tilt_t == cfg["line_tilt"]                                                # in the (auto) line view

    # the logs: two runs (rejected, accepted), with pictures, measurements and the solver
    assert core.calib.log.flush(5.0)
    root = core.calib.log.root
    assert root.startswith(str(tmp_path))
    names = calib_log.list_logs(root)
    assert len(names) == 2 and all(n.endswith("_smart") for n in names)
    folder = calib_log.log_dir(root, names[0])
    files = set(os.listdir(folder))
    assert {"meta.json", "views.json", "solve.json", "result.json", "precheck.json", "view_00.jpg"} <= files
    log = calib_log.load_log(folder)
    assert log["result"]["decision"] == "accepted" and log["meta"]["camera_info"]["hfov_deg"] == 54.0
    assert calib_log.load_log(calib_log.log_dir(root, names[1]))["result"]["decision"] == "rejected"
    assert len(log["views"]["views"]) >= 10 and cv2.imread(os.path.join(folder, "view_00.jpg")).shape == (480, 640, 3)
    # zipped as the console downloads it, then replayed offline
    zpath = tmp_path / "log.zip"
    with open(zpath, "wb") as f:
        for chunk in session_log.iter_zip([folder]):
            f.write(chunk)
    assert zipfile.ZipFile(zpath).testzip() is None
    from tools.calib_replay import find_log, replay
    out = replay(find_log(str(zpath), workdir=str(tmp_path / "x")))
    rep = out["replayed"][-1]
    assert rep["ok"] and rep["level"] == log["result"]["level"]
    assert rep["quality"] == pytest.approx(log["result"]["quality"], abs=1)
    for k, v in log["result"]["values"].items():
        assert rep["values"][k] == pytest.approx(v, abs=2e-3), k
    again = replay(folder, remeasure=True)["replayed"][-1]                              # from the JPEG pictures
    assert again["ok"] and again["values"]["cam_height_cm"] == pytest.approx(8.0, abs=0.25)
    wrong = replay(folder, tape_cm=5.0, ruler_cm=8.0)["replayed"][-1]                   # "what if" from the desk
    assert not wrong["ok"] and next(c for c in wrong["checks"] if c["name"] == "ruler")["level"] == "bad"


def test_reflections_reversed_servos_and_the_ruler_top(tmp_path):
    """Two soft reflections beside the tape (one brighter than it), the servos mounted the other way, and the
    lens height measured to the top of the camera: calibrated right, and the ruler explained, not used."""
    head = dict(CAR, cam_pan_gain=0.97, cam_tilt_gain=-1.02)
    core, sim = _core(tmp_path, head, W.real_scene(reflections=[(-0.04, 0.02, 235), (0.07, 0.05, 200)], blobs=15),
                      info=CM3)
    r = _calibrate(core, sim, height_cm=9.3)
    assert r["ok"] and r["decision"] == "automatic", core.calib.error
    _close_to_truth(core.cfg, head)
    ruler = next(c for c in r["checks"] if c["name"] == "ruler")
    assert ruler["level"] == "warn" and "TOP of the camera" in ruler["fix"]
    assert r["final_width_cm"] == pytest.approx(3.0, abs=0.1)


def test_wrong_tape_width_is_explained_and_nothing_saved(tmp_path):
    core, sim = _core(tmp_path, dict(CAR), W.real_scene(), info=CM3)
    before = core.cfg.as_dict()
    r = _calibrate(core, sim, tape_cm=5.0, height_cm=8.0)
    assert not r["ok"] and "tape width" in core.calib.error and "3.0 cm wide" in core.calib.error
    after = core.cfg.as_dict()
    assert all(after[k] == before[k] for k in tapecal.FULL_FREE + ("cam_calib_quality", "tape_width_cm"))
    assert r["manual"]["best_guess"]["cam_height_cm"] > 12.0                          # numbers for a human
    assert core.calib.log.flush(5.0)
    log = calib_log.load_log(calib_log.log_dir(core.calib.log.root, core.calib.log.last))
    assert log["result"]["decision"] == "failed" and "tape width" in log["result"]["error"]


def test_cropped_camera_adaptive_sweep_and_the_unknown_field_of_view(tmp_path):
    """The old cropped picture (22 deg): the fixed 15 poses of round 4 lose the tape in most of them. With the
    sensor's report the adaptive sweep keeps the tape in view and the result is right within the final check, with
    a warning to un-crop; without any field-of-view knowledge nothing wrong is saved and the dialog says why."""
    head = dict(CAR, cam_hfov_deg=22.0)
    info = {"model": "imx708", "hfov_deg": 22.0, "crop_fraction": 0.41}
    core, sim = _core(tmp_path / "a", head, W.real_scene(), info=info, view_look_min_cm=45)   # (cropped 22 deg: from the 70 cm view the far, thin band reads 2.6 cm; the check still passes within 15 %)
    r = _calibrate(core, sim)
    assert r["ok"], core.calib.error
    assert sum(v["tape"] for v in r["views"]) >= 8
    assert r["final_width_cm"] == pytest.approx(3.0, abs=0.3)
    assert any(c["name"] == "cropped" for c in r["checks"])
    assert core.cfg["cam_hfov_deg"] == pytest.approx(22.0, abs=3.5)
    core, sim = _core(tmp_path / "b", head, W.real_scene())                     # no sensor report, no ruler
    r = _calibrate(core, sim)
    assert not r["ok"] and not core.cfg["cam_calib_quality"]
    assert "did not report its field of view" in core.calib.error


def test_no_tape_says_what_to_do_and_puts_the_head_back(tmp_path):
    core, sim = _core(tmp_path, dict(CAR), lambda cam, rng: W.RealTape(length=0.0).render(cam, rng))
    core.handle({"t": "calib_open"}, core.driver)
    sim.run(1.0)
    pre = core.snapshot()["calib"]["precheck"]
    assert pre["verdict"] == "red" and "Put the car on the tape" in pre["todo"]
    home = (core.pan_t, core.tilt_t)
    _calibrate(core, sim)
    assert "cannot see a straight tape" in core.calib.error and (core.pan_t, core.tilt_t) == home


def test_precheck_items():
    cfg = {"tape_width_cm": 3.0}
    cam = W.head_camera(CAR, 88, 75)
    good = calib_guide.precheck(W.RealTape().render(cam, np.random.default_rng(0)), cfg, cam, calibrated=True)
    assert good["verdict"] == "green" and good["width_cm"] == pytest.approx(3.0, abs=0.1)
    assert good["todo"].startswith("Ready")
    off = calib_guide.precheck(W.RealTape(tape_x=0.05).render(cam, np.random.default_rng(0)), cfg, cam)
    assert off["verdict"] == "amber" and "Move the car right" in off["todo"]
    img = W.RealTape(blobs=0).render(cam, np.random.default_rng(0))
    img[300:420, 420:600] = 255                                                   # a burnt-out window reflection
    glare = calib_guide.precheck(img, cfg, cam)
    assert next(i for i in glare["items"] if i["id"] == "glare")["level"] != "ok"
    dark = calib_guide.precheck((W.RealTape().render(cam, np.random.default_rng(0)) * 0.25).astype(np.uint8), cfg, cam)
    assert dark["verdict"] == "red" and "dark" in dark["todo"].lower()


# ---- presets ([U]'s format, group "Calibration") ------------------------------------------------------------------------
def test_calibration_presets_are_valid():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "presets", "calibration.json")
    data = json.load(open(path, encoding="utf-8"))
    assert data["group"] == "Calibration" and len(data["presets"]) >= 3
    ids = [p["id"] for p in data["presets"]]
    assert len(set(ids)) == len(ids)
    for p in data["presets"]:
        assert p["name"] and p["description"] and p["params"]
        for k, v in p["params"].items():
            # only calibration behaviour / expectations: [U] refuses presets that touch measured values
            assert k.startswith("calib_") and k in SPEC, k
            spec = SPEC[k]
            if spec.kind == "bool":
                assert isinstance(v, bool)
            elif spec.kind == "choice":
                assert v in spec.choices
            else:
                assert spec.lo <= v <= spec.hi
    names = " ".join(p["name"] for p in data["presets"])
    assert "Camera Module 3" in names and "Camera Module 2" in names and "18 cm" in names


# ---- "Check my setup" ---------------------------------------------------------------------------------------------------
def _self_test(core, sim, **msg):
    core.handle(dict(msg, t="self_test"), core.driver)
    assert core.selftest.running
    sim.run(until=lambda: not core.selftest.running, limit=30.0)
    r = core.snapshot()["self_test"]
    json.dumps(r)
    return r, {i["id"]: i for i in r["items"]}


def test_self_test_checks_and_what_to_fix(tmp_path):
    head = dict(CAR)
    truth = {k: head[k] for k in tapecal.CHAIN_DEFAULTS if k in head}
    core, sim = _core(tmp_path, head, W.real_scene(), info=CM3, **dict(truth, cam_calibrated=True, cam_calib_done=127,
                                                                        cam_calib_quality=90, tape_width_cm=3.0,
                                                                        cam_calib_time=int(time.time()) - 3600))
    home = (core.pan_t, core.tilt_t)
    r, it = _self_test(core, sim)
    assert not r["running"] and r["summary"]["fail"] == 0, r["verdict"]
    assert it["tape"]["state"] == "ok" and "3.0 cm" in it["tape"]["text"]
    assert it["calib"]["state"] == "ok" and "today" in it["calib"]["text"]
    assert it["pan"]["state"] == "ok" and it["tilt"]["state"] == "ok" and it["motors"]["state"] == "skip"
    assert (core.pan_t, core.tilt_t) == home
    assert any(e["text"].startswith("Check my setup") for e in core.events)
    # the pan horn put back the other way, the camera knocked (tape measures wrong), motors with confirmation
    head["cam_pan_gain"] = 1.0
    head["cam_pitch_deg"] -= 8.0
    seen = []
    core.hw.drive = lambda l, r: seen.append((l, r))
    r, it = _self_test(core, sim, motors=True, wheels_off=True)
    assert it["pan"]["state"] == "fail" and "other way" in it["pan"]["text"] and "Calibrate camera" in it["pan"]["fix"]
    assert it["tilt"]["state"] == "ok"
    assert it["tape"]["state"] in ("warn", "fail") and "Recalibrate" in it["tape"]["fix"]
    assert it["motors"]["state"] == "ask" and "Reverse motor direction" in it["motors"]["fix"]
    assert any(l > 0 and rr > 0 for l, rr in seen) and seen[-1] == (0, 0)                # kicked, then stopped
    # the motors are never kicked without the confirmation; the result goes into the next session's meta
    seen.clear()
    r, it = _self_test(core, sim, motors=True)
    assert it["motors"]["state"] == "skip" and not any(l or rr for l, rr in seen)
    core.sessions.root = str(tmp_path / "sessions")
    core.sessions.start(time.time())
    assert core.sessions._cur.meta["self_test"]["summary"] == r["summary"]
    core.sessions.end("user")
    core.sessions.close()


def test_self_test_on_a_cropped_uncalibrated_camera(tmp_path):
    head = dict(CAR, cam_hfov_deg=22.0)
    core, sim = _core(tmp_path, head, W.real_scene(light=0.3), info={"model": "imx708", "hfov_deg": 22.0,
                                                                          "crop_fraction": 0.41},
                      cam_calibrated=False, cam_calib_done=0)
    r, it = _self_test(core, sim)
    assert it["camera"]["state"] == "warn" and "CROPPED" in it["camera"]["text"]
    assert it["calib"]["state"] == "fail" and it["light"]["state"] in ("warn", "fail")
    assert it["tape"]["state"] == "info"                    # a width before any calibration means nothing
    # nothing runs with the autopilot on, and the test stops if it is switched on
    core.mode = "auto"
    core.handle({"t": "self_test"}, core.driver)
    assert not core.selftest.running and any("autopilot off" in e["text"] for e in core.events)


def test_servo_direction_judgement():
    assert judge_shift("pan", (16.0, 0.5), (15.0, 0.3), 0.4)[0] == "ok"
    s, text, fix = judge_shift("pan", (16.0, 0.5), (-15.0, 0.3), 0.4)
    assert s == "fail" and "other way" in text
    s, text, fix = judge_shift("pan", (16.0, 0.5), (0.4, 15.0), 0.4)
    assert s == "fail" and "swapped" in fix
    assert judge_shift("tilt", (0.2, -15.0), (0.1, -0.2), 0.4)[0] == "fail"           # did not move
    assert judge_shift("tilt", (0.2, -15.0), (3.0, 4.0), 0.01)[0] == "warn"           # no texture: cannot tell
