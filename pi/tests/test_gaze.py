"""Active camera (gaze, car/gaze.py) and the image-quality measures (car/image_quality.py) - engineer C2, Nov 2026."""
import math
import time

import numpy as np
import pytest

import sim_world as W
from car import gaze as G
from car.config import Config
from car.controller import AutoOutput, PathFollower
from car.core import CarCore
from car.hardware import NullHardware
from car.perception import Perception
from car.tracker import TrackResult

NEEDS_POSE = pytest.mark.skipif(not getattr(Perception, "POSE_AWARE", False),
                                reason="needs pose-aware perception (engineer B): frames measured with the head angles")


# ---- helpers -------------------------------------------------------------------------------------------------
class FakePilot:
    """The pilot interface the gaze uses (C1's models): expected_line(), confidence(), v_now, v_limit."""

    def __init__(self, line=(), conf=0.9, v=0.2):
        self.line, self.conf, self.v_now = list(line), conf, v
        self.v_limit, self.limit_reason, self.last_sign = None, "", 0

    def expected_line(self):
        return self.line

    def confidence(self):
        return self.conf

    # (for core: the PathFollower API)
    def reset(self):
        pass

    def observe(self, *a):
        pass

    def update(self, res, cfg, now, dt, nitro=False):
        return AutoOutput(0.0, 30.0, "follow", plan={})


def line(fn, z_max=1.2):
    return [(fn(z), z) for z in np.arange(0.12, z_max, 0.02)]


RIGHT_BEND = line(lambda z: max(z - 0.3, 0.0))              # straight, then 45 deg to the right
SHARP_RIGHT = line(lambda z: 4.0 * max(z - 0.2, 0.0))       # a corner much sharper than the head can follow
LEFT_BEND = [(-x, z) for x, z in RIGHT_BEND]
STRAIGHT = line(lambda z: 0.03)                             # car 3 cm beside the line


@pytest.fixture
def cfg(tmp_path):
    c = Config(str(tmp_path / "gaze.json"))
    c.set("auto_gaze", True)
    return c


@pytest.fixture
def pose_aware(monkeypatch):
    monkeypatch.setattr(Perception, "POSE_AWARE", True, raising=False)


class Drive:
    """Calls GazeController.update at 50 Hz with a new vision frame every 50 ms, like core._tick."""

    def __init__(self, cfg, pilot=None):
        self.cfg, self.g, self.pilot = cfg, G.GazeController(), pilot or FakePilot()
        self.t, self.fid, self.aim = 0.0, 0, None
        self.pan, self.tilt = float(cfg["line_pan"]), float(cfg["line_tilt"])
        self.trace = []

    def run(self, seconds, clutter=0.0, glare=0.0, found=True, state="follow", looking=False, auto=True):
        end = self.t + seconds
        while self.t < end - 1e-9:
            if round(self.t / 0.02) % 3 == 0:
                self.fid += 1
            res = TrackResult(found=found, frame_id=self.fid, ts=self.t, conf=0.9 if found else 0.0,
                              clutter=clutter, glare_frac=glare)
            self.aim = self.g.update(self.t, 0.02, self.cfg, auto=auto, pilot=self.pilot, res=res, state=state,
                                     looking=looking)
            if self.aim is not None:
                self.pan, self.tilt = self.aim
            self.trace.append((self.t, self.pan, self.tilt, self.g.state))
            self.t += 0.02
        return self


# ---- looking into bends ----------------------------------------------------------------------------------------
def test_a_bend_to_the_right_turns_the_head_right(cfg, pose_aware):
    d = Drive(cfg, FakePilot(RIGHT_BEND)).run(3.0)
    assert d.pan < float(cfg["line_pan"]) - 3          # cam_pan_gain -1: looking right = smaller pan angle
    assert d.tilt == pytest.approx(float(cfg["line_tilt"]))
    assert d.g.state == "look-into-bend" and d.g.yaw > 3


def test_a_bend_to_the_left_turns_the_head_left(cfg, pose_aware):
    d = Drive(cfg, FakePilot(LEFT_BEND)).run(3.0)
    assert d.pan > float(cfg["line_pan"]) + 3 and d.g.yaw < -3


def test_the_head_turn_is_limited_and_follows_the_calibrated_gain(cfg, pose_aware):
    d = Drive(cfg, FakePilot(SHARP_RIGHT)).run(3.0)
    assert d.g.yaw == pytest.approx(float(cfg["gaze_max_deg"]), abs=0.2)
    assert d.pan == pytest.approx(float(cfg["line_pan"]) - float(cfg["gaze_max_deg"]), abs=0.3)
    cfg.set("cam_pan_gain", -0.5)                      # one servo degree = half a degree of camera yaw
    d = Drive(cfg, FakePilot(SHARP_RIGHT)).run(3.0)
    assert d.pan == pytest.approx(float(cfg["line_pan"]) - 2 * float(cfg["gaze_max_deg"]), abs=0.6)
    cfg.set("cam_pan_min", 70)                         # and never beyond the servo limits
    d = Drive(cfg, FakePilot(SHARP_RIGHT)).run(3.0)
    assert d.pan >= 70


def test_the_head_moves_smoothly_without_jumps(cfg, pose_aware):
    d = Drive(cfg, FakePilot(SHARP_RIGHT)).run(2.0)
    pans = np.array([p for _, p, _, _ in d.trace])
    assert np.abs(np.diff(pans)).max() <= G.RATE_DEG_S * 0.02 + 1e-6   # rate-limited
    assert np.all(np.diff(pans) <= 1e-9)                                   # monotonic: no overshoot / oscillation


def test_straight_line_keeps_the_head_centred(cfg, pose_aware):
    d = Drive(cfg, FakePilot(STRAIGHT)).run(3.0)
    assert d.pan == pytest.approx(float(cfg["line_pan"]), abs=0.1) and d.g.state == "follow"


def test_back_to_the_centre_after_the_bend(cfg, pose_aware):
    p = FakePilot(SHARP_RIGHT)
    d = Drive(cfg, p).run(2.0)
    assert d.pan < 70
    p.line = STRAIGHT
    d.run(3.0)
    assert d.pan == pytest.approx(float(cfg["line_pan"]), abs=0.5)


def test_looks_further_when_faster(cfg, pose_aware):
    slow = Drive(cfg, FakePilot(RIGHT_BEND, v=0.0)).run(3.0)
    fast = Drive(cfg, FakePilot(RIGHT_BEND, v=0.6)).run(3.0)
    assert fast.g.aim[1] > slow.g.aim[1] + 0.2
    assert fast.g.yaw > slow.g.yaw                      # further along this bend = more to the right


# ---- close-up in glare -------------------------------------------------------------------------------------------
def test_clutter_tilts_down_and_slows_down_with_hysteresis(cfg, pose_aware):
    p = FakePilot(STRAIGHT)
    d = Drive(cfg, p)
    base, down = float(cfg["line_tilt"]), float(cfg["line_tilt"]) + float(cfg["gaze_closeup_deg"])
    d.run(1.0, clutter=0.7)
    assert d.tilt == pytest.approx(down) and d.g.state == "close-up (glare)"
    assert d.g.speed_factor == pytest.approx(float(cfg["gaze_glare_speed"]))
    d.g.limit_speed(p, cfg)
    cruise = float(cfg["auto_speed"]) / 100 * float(cfg["car_speed_mps"])
    assert p.v_limit == pytest.approx(float(cfg["gaze_glare_speed"]) * cruise) and "glare" in p.limit_reason
    p.v_limit, p.limit_reason = 0.05, "obstacle 20 cm"  # a closer obstacle limit wins (minimum of the two)
    d.g.limit_speed(p, cfg)
    assert p.v_limit == 0.05 and p.limit_reason == "obstacle 20 cm"
    d.run(1.0, clutter=0.4)                           # below "on" but not clean: stays down (hysteresis)
    assert d.tilt == pytest.approx(down)
    d.run(G.CLEAN_HOLD_S - 0.2, clutter=0.0)          # clean, but not for long enough yet
    assert d.tilt == pytest.approx(down, abs=0.5)
    d.run(1.2, clutter=0.0)                           # then it comes back up progressively ...
    assert base < d.tilt < down
    d.run(G.CLOSE_OUT_S, clutter=0.0)                 # ... to the line view, at full speed
    assert d.tilt == pytest.approx(base) and d.g.speed_factor == 1.0 and d.g.state == "follow"


def test_a_single_cluttered_frame_does_not_move_the_head(cfg, pose_aware):
    d = Drive(cfg, FakePilot(STRAIGHT)).run(0.5)
    d.run(0.05, clutter=1.0)
    d.run(1.0)
    assert d.tilt == pytest.approx(float(cfg["line_tilt"]))


def test_burnt_out_floor_or_an_unsure_line_also_trigger_the_close_up(cfg, pose_aware):
    d = Drive(cfg, FakePilot(STRAIGHT)).run(1.5, glare=0.3)
    assert d.g.state == "close-up (glare)" and d.tilt > float(cfg["line_tilt"])
    d = Drive(cfg, FakePilot(STRAIGHT, conf=0.3)).run(1.5)
    assert d.g.state == "close-up (glare)"


def test_the_close_up_tilt_follows_the_tilt_gain(cfg, pose_aware):
    cfg.set("cam_tilt_gain", -1.0)                     # a head mounted the other way round: tilt down = smaller angle
    d = Drive(cfg, FakePilot(STRAIGHT)).run(1.5, clutter=0.8)
    assert d.tilt == pytest.approx(float(cfg["line_tilt"]) - float(cfg["gaze_closeup_deg"]))


# ---- lost line: scan ------------------------------------------------------------------------------------------
def test_lost_line_sweeps_the_head_towards_the_expected_side_first(cfg, pose_aware):
    p = FakePilot(LEFT_BEND)
    d = Drive(cfg, p).run(1.0)                          # the line was going left
    n0 = len(d.trace)
    p.line = []
    d.run(3.0, found=False, state="search")
    pans = np.array([pan for _, pan, _, _ in d.trace[n0:]])
    centre, mx = float(cfg["line_pan"]), float(cfg["gaze_max_deg"])
    first = next(x for x in pans if abs(x - centre) > 5)
    assert first > centre                               # left first (pan gain -1)
    assert pans.max() == pytest.approx(centre + mx, abs=0.5) and pans.min() == pytest.approx(centre - mx, abs=0.5)
    assert d.g.state == "scan"
    p.line = STRAIGHT                                   # found again: back to following
    d.run(3.0)
    assert d.pan == pytest.approx(centre, abs=0.5)


# ---- the gaze leaves the head alone -----------------------------------------------------------------------------
def test_no_head_move_while_the_obstacle_check_holds_the_head(cfg, pose_aware):
    d = Drive(cfg, FakePilot(SHARP_RIGHT)).run(1.0)
    d.run(1.0, looking=True)
    assert d.aim is None and d.g.state == "checking"


def test_a_manual_camera_command_pauses_the_gaze(cfg, pose_aware):
    d = Drive(cfg, FakePilot(SHARP_RIGHT)).run(0.5)
    d.g.manual(d.t)
    d.run(G.PAUSE_S - 0.1)
    assert d.aim is None and d.g.state == "paused"
    d.run(0.5)
    assert d.aim is not None and d.g.state == "look-into-bend"


def test_back_to_the_line_view_when_the_autopilot_stops(cfg, pose_aware):
    d = Drive(cfg, FakePilot(SHARP_RIGHT)).run(1.5)
    assert d.pan < 80
    d.run(0.02, auto=False)
    assert d.aim == (float(cfg["line_pan"]), float(cfg["line_tilt"])) and d.g.state == "off"
    d.run(0.5, auto=False)
    assert d.aim is None                               # only once: the user has the head in manual mode


def test_switched_off_or_simple_detector_does_nothing(cfg, pose_aware):
    cfg.set("auto_gaze", False)
    d = Drive(cfg, FakePilot(SHARP_RIGHT)).run(1.0, clutter=0.9)
    assert d.aim is None and d.g.state == "off" and d.g.speed_factor == 1.0
    cfg.set("auto_gaze", True)
    cfg.set("vision_mode", "simple")                   # image-based steering: a turned head would fool it
    d = Drive(cfg, FakePilot(SHARP_RIGHT)).run(1.0)
    assert d.aim is None and d.g.state == "off"


def test_without_pose_aware_perception_the_head_stays_still_but_glare_still_slows(cfg, monkeypatch):
    monkeypatch.setattr(Perception, "POSE_AWARE", False, raising=False)
    d = Drive(cfg, FakePilot(SHARP_RIGHT)).run(1.5, clutter=0.8)
    assert d.aim is None and d.g.state == "slow (glare)"
    assert d.g.speed_factor < 0.7


# ---- expected line from the existing PathFollower (before C1's models) --------------------------------------
def test_expected_line_falls_back_on_the_path_followers_memory(cfg):
    cfg.set("steer_mode", "servo")
    pf = PathFollower()
    path = [(0.0, 0.20), (0.0, 0.30), (0.03, 0.40), (0.08, 0.50), (0.15, 0.60)]
    res = TrackResult(found=True, metric=True, coef=(0.5, -0.2, 0.02), z_span=(0.2, 0.6), conf=0.9, frame_id=1,
                      ts=0.0, path_m=path, end_in_view=False)
    pf.update(res, cfg, 0.0, 0.02)
    pts = G.expected_line(pf, res)
    assert not hasattr(pf, "expected_line") or callable(pf.expected_line)
    if not hasattr(pf, "expected_line"):           # the trail is kept relative to the rear wheel: camera frame here
        assert pts[0][1] == pytest.approx(0.20, abs=0.01) and pts[0][0] == pytest.approx(0.0, abs=0.01)
        assert max(z for _, z in pts) > 0.6        # extended: the tape left the picture
    assert G.expected_line(FakePilot(), res) == path    # no memory at all: the last detection


# ---- core integration ---------------------------------------------------------------------------------------------
def _auto_core(tmp_path, pilot):
    core = CarCore(str(tmp_path / "c.json"), NullHardware(), "synthetic")
    core.cfg.set("auto_gaze", True)
    now = time.time()
    core.link_ok, core.last_client, core._link_was_ok = True, now, True
    core.pilot = pilot
    core.mode = "auto"
    return core, now


def test_core_ticks_drive_the_head_and_report_the_gaze(tmp_path, pose_aware):
    core, now = _auto_core(tmp_path, FakePilot(SHARP_RIGHT))
    for i in range(100):
        core.last_client = now + i * 0.02
        core.vision.result = TrackResult(found=True, metric=True, frame_id=i // 3, ts=now + i * 0.02, conf=0.9)
        core._tick(now + i * 0.02, 0.02)
    assert core.pan_t < float(core.cfg["line_pan"]) - 10
    snap = core.snapshot()["gaze"]
    assert snap["on"] and snap["state"] == "look-into-bend" and snap["target"] is not None


def test_core_glare_limit_reaches_the_pilot(tmp_path, pose_aware):
    p = FakePilot(STRAIGHT)
    seen = []
    p.update = lambda res, cfg, now, dt, nitro=False: (seen.append((p.v_limit, p.limit_reason)),
                                                       AutoOutput(0.0, 30.0, "follow", plan={}))[1]
    core, now = _auto_core(tmp_path, p)
    for i in range(80):
        core.last_client = now + i * 0.02
        core.vision.result = TrackResult(found=True, metric=True, frame_id=i // 3, ts=now + i * 0.02, conf=0.9,
                                         clutter=0.9)
        core._tick(now + i * 0.02, 0.02)
    assert seen[-1][0] is not None and seen[-1][1] == G.SPEED_REASON


def test_core_obstacle_check_and_manual_camera_keep_the_gaze_away(tmp_path, pose_aware):
    core, now = _auto_core(tmp_path, FakePilot(SHARP_RIGHT))
    core._look = {"t0": now, "pan": 90.0, "tilt": 120.0, "d": 0.15}
    core.pan_t = 90.0
    core.vision.result = TrackResult(found=True, metric=True, frame_id=1, ts=now, conf=0.9)
    core._tick(now, 0.02)
    assert core.pan_t == 90.0 and core.gaze.state == "checking"
    cid = core.client_connected()
    core.handle({"t": "cam_preset", "name": "line"}, cid)
    assert core.gaze.paused_until > time.time() + 1.0
    assert "gaze" in core.snapshot()


# ---- image quality measures on simulated scenes --------------------------------------------------------------
def _quality(tmp_path, img):
    p = Perception(Config(str(tmp_path / "q.json")))
    p.process(img, 0.0, 0)
    return p.process(img, 0.05, 1)                      # (second frame: tracking memory as when driving)


def _scattered(seed, n=30, burnt=0):
    rng = np.random.default_rng(seed)
    return W.scattered_reflections(W.render(W.straight(), (0.0, 0.0, 0.0), False, rng), rng, n=n, burnt=burnt)


def test_clean_floor_has_no_clutter_and_scattered_reflections_have_a_lot(tmp_path):
    cfg = Config(str(tmp_path / "x.json"))
    rng = np.random.default_rng(0)
    clean = [_quality(tmp_path, W.render(W.straight(), (0.0, 0.0, 0.0), False, rng)),
             _quality(tmp_path, W.render(W.corner(0.5), (0.0, 0.6, 0.0), False, rng))]
    soft = _quality(tmp_path, W.render(W.s_curve(), (0.03, 0.0, 0.0), True, rng))
    scattered = [_quality(tmp_path, _scattered(seed)) for seed in (10, 11, 12)]
    assert all(r.found for r in clean + scattered + [soft])
    assert max(r.clutter for r in clean) < 0.15
    assert soft.clutter < float(cfg["gaze_clutter_on"])          # soft ceiling reflections: the detector copes
    assert min(r.clutter for r in scattered) > float(cfg["gaze_clutter_on"])
    assert max(r.clutter for r in clean) < min(r.clutter for r in scattered)


def test_another_line_or_a_shoe_on_the_floor_is_not_clutter(tmp_path):
    for i in (1, 2, 4, 5, 7, 8):                    # distractor scenes without the soft reflections (i % 3 == 0)
        img, _ = W.distractor_scene(i, np.random.default_rng(i))
        assert _quality(tmp_path, img).clutter < 0.4


def test_glare_fraction_counts_burnt_out_floor_but_not_the_white_tape(tmp_path):
    clean = _quality(tmp_path, W.render(W.straight(), (0.0, 0.0, 0.0), False, np.random.default_rng(0)))
    burnt = _quality(tmp_path, _scattered(5, n=0, burnt=3))
    assert clean.glare_frac < 0.005                              # the (white, 235) sim tape is not counted
    assert burnt.glare_frac > 5 * max(clean.glare_frac, 0.002)


def test_quality_measures_are_cheap(tmp_path):
    import car.tape_detector as TD
    p = Perception(Config(str(tmp_path / "t.json")))
    frames = [_scattered(20 + i) for i in range(3)] + [W.render(W.corner(0.5), (0.0, 0.5, 0.0), False, None)]
    orig, spent = TD.measure_quality, []

    def timed(*a, **k):
        t0 = time.perf_counter()
        out = orig(*a, **k)
        spent.append(time.perf_counter() - t0)
        return out

    TD.measure_quality = timed
    try:
        for i in range(24):
            p.process(frames[i % len(frames)], i * 0.05, i)
    finally:
        TD.measure_quality = orig
    ms = float(np.median(spent)) * 1000
    print(f"quality measure: median {ms:.2f} ms per frame")
    assert ms < 2.5                     # about 0.6 ms on the dev container; the budget asks < ~1 ms


# ---- closed loop with the head moving ----------------------------------------------------------------------------
def _progress(path, pose):
    s = W.arc_length(path)
    return float(s[int(np.argmin(np.hypot(path[:, 0] - pose[0], path[:, 1] - pose[1])))]), float(s[-1])


def test_closed_loop_without_pose_aware_perception_keeps_the_head_still(tmp_path, monkeypatch):
    monkeypatch.setattr(Perception, "POSE_AWARE", False, raising=False)
    r = W.run_with_head(W.corner(radius=0.5), tmp_path, seconds=6.0, gaze=True)
    assert np.all(r["pan"] == r["pan"][0]) and np.all(r["tilt"] == r["tilt"][0])
    assert np.abs(r["err"]).max() < 0.05


@NEEDS_POSE
def test_closed_loop_the_head_looks_into_a_tight_corner_and_the_car_follows_it(tmp_path):
    path = W.corner(radius=0.2, angle_deg=120)
    r = W.run_with_head(path, tmp_path, seconds=16.0, gaze=True)
    done, total = _progress(path, r["pose"])
    assert r["pan"].min() < 80                                    # looked right into the corner
    assert r["pan"].min() >= 90 - 25 - 0.5                        # within gaze_max_deg
    assert total - done < 0.6 and np.abs(r["err"]).max() < 0.10


@NEEDS_POSE
def test_closed_loop_the_head_comes_back_on_a_straight_line(tmp_path):
    r = W.run_with_head(W.straight(3.0), tmp_path, seconds=4.0, gaze=True)
    assert np.abs(r["pan"][-50:] - 90).max() < 3 and np.abs(r["err"]).max() < 0.03


@NEEDS_POSE
def test_closed_loop_scattered_reflections_bring_the_camera_closer_and_slow_down(tmp_path):
    refl = lambda img, rng: W.scattered_reflections(img, rng, n=35)   # noqa: E731
    path = W.s_curve(0.12, 1.8, 4.0)
    on = W.run_with_head(path, tmp_path, seconds=8.0, gaze=True, reflections=refl)
    off = W.run_with_head(path, tmp_path, seconds=8.0, gaze=False, reflections=refl)
    assert "close-up (glare)" in on["gaze"]
    assert on["tilt"].max() == pytest.approx(120 + 10, abs=0.5)
    assert on["speed"][-100:].mean() < 0.8 * off["speed"][-100:].mean()
    assert np.abs(on["err"]).max() < 0.05
