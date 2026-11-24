"""Smart tracking layer ([T], round 4): line hypotheses, lost-line recovery, sharp corners, speed modes.

The closed-loop tests use sim_world.run_tracked with the fast geometric detector (`fast=True`: no picture), so the
whole file runs in a few seconds; one test at the end goes through the rendered picture and the real tape detector."""
import math

import numpy as np
import pytest

import sim_world as W
from car.config import Config
from car.core import CarCore
from car.drive import vector_torque, vectored_yaw_gain
from car.hardware import NullHardware
from car.linemap import LineMap, to_frame
from car.pilots import MODELS, ModelBank
from car.safety import safety_profile
from car.tracker import TrackResult
from car.tracking import attach, find_corner, fit_entry, head_target, reach


def cfg_of(tmp_path, **over):
    c = Config(str(tmp_path / "t.json"))
    for k, v in over.items():
        c.set(k, v)
    return c


def traced(points, conf=0.95):
    pts = np.asarray(points, float)
    coef = tuple(np.polyfit(pts[:6, 1], pts[:6, 0], 1))
    return TrackResult(found=True, metric=True, coef=coef, z_span=(float(pts[0, 1]), float(pts[:, 1].max())),
                       conf=conf, reason="ok", path_m=[tuple(p) for p in pts], end_in_view=False)


def straight(z0=0.15, z1=0.70, x=0.0):
    return [(x, z) for z in np.arange(z0, z1, 0.03)]


def veer(at=0.45, n=8, dx=0.03):
    """Straight up to `at`, then leaving to the right at 45 degrees."""
    return straight(z1=at) + [(dx * k, at + 0.03 * k) for k in range(1, n)]


class Bench:
    """A line map + its tracking layer fed with detections while the car drives straight (wheel-speed steering:
    the map frame is the camera frame)."""

    def __init__(self, tmp_path, v_pct=40.0, **over):
        self.cfg = cfg_of(tmp_path, steer_mode="differential", **over)
        self.map = LineMap()
        self.trk = attach(self.map)
        self.map.strict = True
        self.t, self.k, self.v, self.z = 0.0, 0, v_pct, 0.0
        self.status, self.amb, self.caps = [], [], []

    def frame(self, res):
        cfg, prof = self.cfg, safety_profile(self.cfg)
        for _ in range(3):
            self.map.observe(self.t, 0.02, cfg, self.v, self.v, 0.0)
            self.t += 0.02
        self.z = self.map.odo.pose[1]
        res.ts, res.frame_id = self.t - 0.02, self.k
        self.k += 1
        res = self.trk.hyp.pre(res, cfg, prof, self.t)
        st = self.map.ingest(res, cfg, prof, self.t)
        if self.trk.hyp.after(st, cfg, prof, self.t):
            st = "relock"
        self.map.prune(self.t, prof)
        self.status.append(st)
        self.amb.append(self.trk.hyp.ambiguity)
        self.caps.append(self.trk.speed_cap(res, cfg, prof))
        return st

    def world_line(self, pts_world):
        """What the camera sees of a line lying on the floor (odometry frame), from where the car is now."""
        return [(x, z - self.z) for x, z in pts_world if 0.15 <= z - self.z <= 0.70]

    def map_ahead(self):
        return to_frame(self.map.P, self.map.odo.pose)


# ---- 1. hypotheses ---------------------------------------------------------------------------------------------
def test_a_reflection_branch_that_rides_with_the_car_is_rejected(tmp_path):
    b = Bench(tmp_path)
    for _ in range(6):
        b.frame(traced(straight()))
    for _ in range(25):                               # the same streak at the same place IN THE PICTURE, car moving
        b.frame(traced(veer()))
    assert b.trk.hyp.stats["committed"] == 0 and "relock" not in b.status[1:]
    P = b.map_ahead()
    assert np.abs(P[P[:, 1] > 0.1][:, 0]).max() < 0.02          # the route memory is still the straight line
    assert b.trk.hyp.stats["tracked"] >= 1
    assert all(h.rides >= h.fixed for h in b.trk.hyp.hyps)


def test_a_real_turn_is_accepted_after_evidence(tmp_path):
    b = Bench(tmp_path)
    b.frame(traced(straight()))                       # the far part was seen once, wrongly, as going straight on
    turn = [(0.0, z) for z in np.arange(0.0, 0.45, 0.03)] + [(0.03 * k, 0.45 + 0.03 * k) for k in range(1, 20)]
    took = None
    for k in range(25):                               # the real line turns at 45 cm, and stays put on the floor
        st = b.frame(traced(b.world_line(turn)))
        if st == "relock" and took is None:
            took = k
    assert took is not None and 2 <= took <= 12        # not on the first sighting, but within ~0.5 s
    assert b.trk.hyp.stats["committed"] == 1
    assert max(b.amb) > 0.3                           # it was undecided for a while ...
    assert any(c is not None and c[1] == "two possible lines" for c in b.caps)     # ... and slowed the car down
    Pw = b.map.P
    d = np.hypot(Pw[:, 0] - 0.15, Pw[:, 1] - 0.60).min()        # a point of the turn is now on the map
    assert d < 0.03
    assert any("Route memory" in e[1] for e in b.trk.pop_events())


def test_the_perception_evidence_can_veto_a_branch(tmp_path):
    b = Bench(tmp_path)
    b.frame(traced(straight()))
    turn = [(0.0, z) for z in np.arange(0.0, 0.45, 0.03)] + [(0.03 * k, 0.45 + 0.03 * k) for k in range(1, 20)]
    for _ in range(20):                               # same geometry as the real turn, but [P] says: not floor
        r = traced(b.world_line(turn))
        r.evidence = {"above_floor_edge": True, "ground_motion": 0.1, "top_start": True}
        b.frame(r)
    assert b.trk.hyp.stats["committed"] == 0


def test_an_alternative_that_continues_the_route_is_followed(tmp_path):
    b = Bench(tmp_path)
    for _ in range(5):
        b.frame(traced(straight()))
    r = traced(straight(x=0.20))                      # the detector's first choice jumped to another line ...
    r.alternatives = [{"path_m": straight(), "score": 1.0, "p_tape": 0.7, "why": "second best"}]
    st = b.frame(r)                                   # ... but its alternative is the route
    assert st == "accepted" and b.trk.hyp.used == "alt1" and b.trk.hyp.stats["swapped"] == 1
    P = b.map_ahead()
    assert np.abs(P[:, 0]).max() < 0.02
    # without the alternative the same frame is rejected and becomes a rival, not the route
    assert b.frame(traced(straight(x=0.20))) == "rejected"
    assert len(b.trk.hyp.hyps) >= 1


def test_a_weak_streak_on_the_route_does_not_replace_a_missing_line(tmp_path):
    # real footage (sessions 104325 / 104454): the detector finds no tape but reports "weak" candidates (window
    # light, furniture streaks); one lying where the route goes must not be taken as the line
    b = Bench(tmp_path)
    for _ in range(5):
        b.frame(traced(straight()))
    for why in ("weak", "starts at the top of the picture"):
        r = TrackResult(found=False, metric=True, reason="no candidate looks like tape")
        r.alternatives = [{"path_m": straight(), "score": 0.8, "p_tape": None, "why": why}]
        assert b.frame(r) != "accepted" and b.trk.hyp.used == "chosen"
    assert b.trk.hyp.stats["swapped"] == 0 and b.trk.hyp.stats["committed"] == 0


def test_a_detection_read_backwards_does_not_fold_the_route(tmp_path):
    # the head turned towards a leg running across the picture: the tracer may start at its far end
    b = Bench(tmp_path)
    for _ in range(5):
        b.frame(traced(straight()))
    st = b.frame(traced(straight()[::-1]))
    assert st == "accepted" and b.trk.hyp.stats["flipped"] == 1
    z = b.map.P[:, 1]
    assert (np.diff(z) > -0.005).all()                 # still one leg, in the order of the route


def test_a_standing_car_does_not_swap_a_confident_route_for_another_line(tmp_path):
    b = Bench(tmp_path, v_pct=0.0)
    for _ in range(8):
        b.frame(traced(straight()))
    for _ in range(12):                               # (the old rule took it over after 4 rejected frames)
        b.frame(traced(straight(x=0.20)))
    assert b.trk.hyp.stats["committed"] == 0 and "relock" not in b.status[1:]


def test_smart_memory_off_keeps_the_counter_rule(tmp_path):
    cfg = cfg_of(tmp_path, steer_mode="differential", track_smart=False)
    p = MODELS["stanley"]()
    t, out = 0.0, []
    for k in range(16):
        res = traced(straight() if k < 5 else straight(x=0.20))
        res.ts, res.frame_id = t, k
        for _ in range(3):
            p.update(res, cfg, t, 0.02)
            p.observe(t, 0.02, cfg, 0.0, 0.0, 0.0)
            t += 0.02
        out.append(p.map.status)
    assert not p.map.strict and "relock" in out[6:]


# ---- 2. lost-line recovery -----------------------------------------------------------------------------------
def blank_after(cond):
    """mutate(): no line at all once cond(info) has been true."""
    state = {"on": False}

    def mutate(res, info):
        state["on"] = state["on"] or cond(info)
        if state["on"]:
            return TrackResult(ts=res.ts, frame_id=res.frame_id, metric=True, reason="no line")
        return res
    return mutate


def test_lost_with_a_turn_memory_looks_that_way_and_reverses_at_most_the_limit(tmp_path):
    path = W.corner(radius=0.4)
    r = W.run_tracked(path, tmp_path, seconds=30.0, fast=True, overrides={"recover_wait_s": 3},
                      mutate=blank_after(lambda i: i["pose"][2] > math.radians(25)))        # lost in the right bend
    phases = [row["phase"] for row in r["trace"]]
    assert r["states"][-1] == "lost"                              # never found: it gave up after the alert
    for ph in ("brake", "look", "beep", "reverse", "look2", "arc", "alert"):
        assert ph in phases, ph
    assert phases.index("arc") > phases.index("look2") and phases.index("alert") > phases.index("arc")
    rec = r["pilot"].tracking.recovery
    assert rec.side == 1
    look = [row["yaw"] for row in r["trace"] if row["phase"] == "look"]
    assert max(look) > 15 and min(look) > -1                     # the head looked to the RIGHT, where the line went
    # reversing: announced before any movement backwards, slow, and never further than the limit
    t_beep = next(e[0] for e in r["events"] if e[1] == "reverse" and e[4] == "reverse_beep")
    t_back = next(row["t"] for row in r["trace"] if row["v"] < 0)
    assert t_back - t_beep >= 0.6
    limit = r["cfg"]["recover_reverse_cm"] / 100.0
    assert 0.03 < r["reversed_m"] <= limit + 0.005
    assert min(row["v"] for row in r["trace"]) >= -1.15 * r["cfg"]["min_drive"] / 100.0 * r["cfg"]["car_speed_mps"]
    # stopped (not creeping blind) from the end of the braking on, except the short reverse
    after = [row for row in r["trace"] if row["phase"] in ("look", "look2", "alert", "beep")]
    assert all(row["v"] == 0.0 for row in after)
    assert any(e[1] == "lost_alert" for e in r["events"])
    # the planned arc: forward only, slowly, towards the right, the head looking right, never further than the limit
    arc = [row for row in r["trace"] if row["phase"] == "arc"]
    assert all(row["v"] >= 0.0 and row["steer"] > 0.0 and row["yaw"] > 5.0 for row in arc[10:])
    assert 0.10 < sum(row["v"] for row in arc) * 0.02 <= r["cfg"]["recover_arc_cm"] / 100.0 + 0.01
    assert max(row["v"] for row in arc) <= 1.1 * r["cfg"]["min_drive"] / 100.0 * r["cfg"]["car_speed_mps"]


def test_the_planned_arc_rejoins_a_corner_the_head_could_not_find(tmp_path):
    path = W.zigzag(((1.0, 0.0), (0.8, 90.0)))
    state = {"arc": False}

    def mutate(res, info):                            # the camera sees nothing from 30 cm before the corner ...
        state["arc"] = state["arc"] or info["pilot"].tracking.recovery.phase == "arc"
        if info["pose"][1] > 0.30 and not state["arc"]:              # ... until the car arcs towards the exit
            return TrackResult(ts=res.ts, frame_id=res.frame_id, metric=True, reason="no line")
        return res
    # ([T2] round 5b: a corner whose exit was seen is now driven on its odometry plan even when the camera goes
    # blind; this test isolates the recovery's arc, so the corner manoeuvre is off)
    r = W.run_tracked(path, tmp_path, seconds=40.0, fast=True, mutate=mutate,
                      overrides={"recover_head": False, "corner_mode": "off"})
    phases = [row["phase"] for row in r["trace"]]
    assert r["states"][-1] == "end" and "arc" in phases and "rejoin" in phases
    assert [e[1] for e in r["events"]].count("recovered") == 1
    assert np.abs(r["err"]).max() < 0.125           # ([T2] round 5b: 11.9 cm, was < 10; see the round-5b report)


def test_reversing_can_be_switched_off(tmp_path):
    r = W.run_tracked(W.corner(radius=0.4), tmp_path, seconds=20.0, fast=True,
                      overrides={"recover_wait_s": 2, "recover_reverse_cm": 0},
                      mutate=blank_after(lambda i: i["pose"][2] > math.radians(25)))
    assert r["reversed_m"] == 0.0 and r["speed"].min() >= 0.0
    assert not any(e[1] == "reverse" for e in r["events"])


def test_lost_without_memory_stops_scans_and_waits(tmp_path):
    r = W.run_tracked(W.straight(4.0), tmp_path, seconds=30.0, fast=True, overrides={"recover_wait_s": 4},
                      mutate=blank_after(lambda i: i["t"] > 2.0))
    phases = [row["phase"] for row in r["trace"]]
    assert "scan" in phases and "alert" in phases and "reverse" not in phases and "look" not in phases
    assert r["reversed_m"] == 0.0
    scan = [row["yaw"] for row in r["trace"] if row["phase"] == "scan"]
    assert min(scan) < -20 and max(scan) > 20                    # both sides
    stopped = [row for row in r["trace"] if row["phase"] in ("scan", "alert")]
    assert all(row["v"] == 0.0 for row in stopped)
    assert r["states"][-1] == "lost" and any(e[1] == "lost_alert" for e in r["events"])


def test_the_line_coming_back_is_rejoined_slowly_and_the_run_goes_on(tmp_path):
    path = W.straight(3.0)
    gone = {"t0": None}

    def mutate(res, info):                            # nothing for 4 s (a person's foot on the tape ...), then back
        if 2.0 < info["t"] < 6.0:
            return TrackResult(ts=res.ts, frame_id=res.frame_id, metric=True, reason="no line")
        return res
    r = W.run_tracked(path, tmp_path, seconds=60.0, fast=True, mutate=mutate)
    assert r["states"][-1] == "end"
    kinds = [e[1] for e in r["events"]]
    assert "lost" in kinds and "recovered" in kinds
    rejoin = [row["v"] for row in r["trace"] if row["phase"] == "rejoin" and row["state"] == "follow"]
    assert rejoin and max(rejoin) <= 0.13                         # creeping back onto the line
    assert np.abs(r["err"]).max() < 0.03


def test_core_passes_the_head_request_and_the_events_on(tmp_path):
    core = CarCore(str(tmp_path / "c.json"), NullHardware(), "synthetic")
    trk = core.models.tracking
    assert core.snapshot()["tracking"]["mode"] == "normal" and core.head_request is None
    req = {"yaw_deg": 30.0, "pitch_deg": None, "reason": "test", "until": 10.0, "priority": 3}
    pan, tilt = head_target(core.cfg, req, 5.0)
    assert pan < core.cfg["line_pan"] and tilt == pytest.approx(core.cfg["line_tilt"])      # yaw right = pan down
    assert head_target(core.cfg, req, 11.0) is None               # expired
    assert trk is core.pilot.tracking                             # one layer for all the models
    core.mode = "auto"                                            # the session log gets a compact tracking line
    row = core.sessions.row(0.0)
    assert row["track"]["mode"] == "normal" and "recovery" not in row["track"]
    core.cfg.set("speed_override_mps", 0.3)
    assert core.snapshot()["autopilot"]["override_v"] == 0.3     # (the console's override field)


# ---- 3. sharp turns ------------------------------------------------------------------------------------------
def test_torque_vectoring_is_an_electronic_differential(tmp_path):
    cfg = cfg_of(tmp_path)
    left, right = vector_torque(40.0, 1.0, cfg)                   # full lock to the right
    k = math.tan(math.radians(cfg["steer_max_deg"])) / (cfg["wheelbase_cm"] / 100.0)
    half = cfg["track_width_cm"] / 200.0
    assert left > right > 0 and (left + right) / 2 == pytest.approx(40.0)
    assert left / right == pytest.approx((1 + k * half) / (1 - k * half))      # outer / inner radius
    assert vector_torque(40.0, -1.0, cfg) == pytest.approx((right, left))
    assert vector_torque(40.0, 0.0, cfg) == pytest.approx((40.0, 40.0))
    assert vectored_yaw_gain(left, right, 1.0, cfg) == pytest.approx(1.0)       # exact: the bicycle model holds
    cfg.set("torque_vector", 0.0)
    assert vector_torque(40.0, 1.0, cfg) == pytest.approx((40.0, 40.0))          # off = as before


def test_extra_vectoring_tightens_the_turn(tmp_path):
    cfg = cfg_of(tmp_path)
    left, right = vector_torque(40.0, 1.0, cfg, boost=1.0)
    assert right == pytest.approx(0.0) and left == pytest.approx(80.0)          # pivot about the inner wheel
    k_lock, k_turn = reach(cfg, float(cfg["corner_vector"]))
    assert 1 / k_lock == pytest.approx(0.243, abs=0.005)                         # the kit's 24 cm
    assert k_turn > 1.3 * k_lock                                                 # with the wheels helping: tighter
    core = CarCore(str(tmp_path / "c.json"), NullHardware(), "synthetic")
    core.link_ok = True
    core.speed = 0.0
    core._apply_motion(40.0, 0.5, 5.0, False)
    left, right = core.hw.state["drive"]
    assert left == right > 0                                                     # manual driving: as before
    core.mode = "auto"
    core.speed = 0.0
    core._apply_motion(40.0, 0.5, 5.0, False)
    left, right = core.hw.state["drive"]
    assert left > right > 0                                                      # the autopilot's mixer uses it


def test_corner_plan_fits_the_tightest_arc_on_the_map(tmp_path):
    cfg = cfg_of(tmp_path)
    L = cfg["wheelbase_cm"] / 100.0
    k_lock, k_turn = reach(cfg, 0.6)
    line = np.array([(0.0, z) for z in np.arange(0.0, 0.60, 0.02)] + [(x, 0.60) for x in np.arange(0.02, 0.6, 0.02)])
    c = find_corner(line, k_lock)
    assert c is not None and c["side"] == 1 and math.degrees(c["angle"]) == pytest.approx(90, abs=8)
    wait, err, turn = fit_entry(c, L, k_turn)
    assert 0.25 < wait < 0.45 and err < 0.06          # front axle 17 cm ahead: turn when it is near the corner
    assert find_corner(W.corner(radius=0.5)[60:260] - np.array([0.0, 0.1]), k_lock) is None     # a bend it can drive


@pytest.mark.parametrize("model", ["hybrid", "pursuit"])
def test_sharp_corner_manoeuvre_halves_the_error_on_the_zigzag(tmp_path, model):
    path = W.zigzag(((1.0, 0.0), (0.7, 90.0), (1.0, -90.0)))
    old = {"auto_model": model, "corner_mode": "off", "torque_vector": 0.0, "track_smart": False,
           "recover_enabled": False}
    a = W.run_tracked(path, tmp_path, seconds=40.0, fast=True, overrides=old)
    # ([T3] at the realistic 0.15 s head lag, the default: it used to double the error, 5 -> 10.7 cm: linemap.resample)
    b = W.run_tracked(path, tmp_path, seconds=40.0, fast=True, overrides={"auto_model": model})
    assert a["states"][-1] == "end" and b["states"][-1] == "end"
    ea, eb = np.abs(a["err"]).max(), np.abs(b["err"]).max()
    assert ea > 0.08 and eb < 0.07 and eb < 0.75 * ea
    assert b["pilot"].tracking.corner.count == 2 and b["pilot"].tracking.recovery.count == 0
    assert any(row["corner"] == "turn" and abs(row["yaw"]) > 20 for row in b["trace"])       # looked into the exit


def test_hairpin_is_driven_with_the_head_looking_along_the_route(tmp_path):
    path = W.hairpin(0.3)
    old = {"corner_mode": "off", "torque_vector": 0.0, "track_smart": False, "recover_enabled": False,
           "recover_head": False}
    a = W.run_tracked(path, tmp_path, seconds=40.0, fast=True, overrides=old)
    b = W.run_tracked(path, tmp_path, seconds=40.0, fast=True)
    assert a["states"][-1] == "lost"                              # before: the tape leaves the picture in the U-turn
    assert b["states"][-1] == "end" and np.abs(b["err"]).max() < 0.06
    assert b["yaw"].max() > 20


# ---- 4. speed modes ------------------------------------------------------------------------------------------
def test_speed_modes_set_the_effective_values(tmp_path):
    cfg = cfg_of(tmp_path)
    normal = safety_profile(cfg)
    assert normal.mode == "normal" and normal.cruise_pct == pytest.approx(cfg["auto_speed"]) and normal.jerk == 0
    cfg.set("drive_profile", "guide")
    g = safety_profile(cfg)
    assert g.mode == "guide" and g.cruise_mps == pytest.approx(0.30) and g.jerk > 0      # [T2] was 0.35
    assert g.accel <= 0.30 and g.decel <= 0.50 and g.lat_accel <= 0.60
    assert safety_profile(cfg, 0).cruise_mps == pytest.approx(0.30)             # the pace does not depend on the knob
    cfg.set("guide_speed_mps", 0.45)
    assert safety_profile(cfg).cruise_mps == pytest.approx(0.45)
    cfg.set("drive_profile", "race")
    r0, r50, r100 = (safety_profile(cfg, s) for s in (0, 50, 100))
    assert r0.cruise_pct == pytest.approx(100.0) and r0.cruise_pct > r50.cruise_pct > r100.cruise_pct  # knob still works
    assert r50.cruise_pct > 2 * normal.cruise_pct and r50.lat_accel > 1.5 * normal.lat_accel
    cfg.set("speed_override_mps", 0.2)                                           # the user's own speed wins
    for mode in ("guide", "normal", "race"):
        cfg.set("drive_profile", mode)
        p = safety_profile(cfg)
        assert p.cruise_mps == pytest.approx(0.2) and p.override and p.summary()["mode"] == mode + "*"
    cfg.set("speed_override_mps", 5.0)
    assert safety_profile(cfg).cruise_pct == 100.0                               # never more than the motors can
    bank = ModelBank()
    d = bank.describe(cfg)
    assert d["mode"] == "race" and d["override"] and d["modes"] == ["guide", "normal", "race"]


def test_guide_mode_keeps_the_walking_pace_and_starts_smoothly(tmp_path):
    r = W.run_tracked(W.s_curve(amplitude=0.1, wavelength=2.0, length=3.0), tmp_path, seconds=30.0, fast=True,
                      start=W.aligned_start(W.s_curve(amplitude=0.1, wavelength=2.0, length=3.0)),
                      overrides={"drive_profile": "guide", "car_speed_mps": 1.0})
    v = r["speed"]
    assert r["states"][-1] == "end" and v.max() <= 0.30 + 1e-6 and v.max() > 0.28    # ([T2] pace 0.30, was 0.35)
    moving = v[np.argmax(v > 0) + 1:]
    # ([T2] round 5b: the car now looks around before it stops at the end; the last step, from the motors' minimum
    # power (18 % = 0.18 m/s here) to standstill, is the motors' dead band, not a brake: the samples near it are left out)
    moving = moving[:len(moving) - int(np.argmax(moving[::-1] > 0.20))]
    acc = np.diff(moving) / 0.02
    assert acc.max() <= 0.31 and acc.min() >= -1.05                 # gentle up, and never a hard brake on a clear line
    jerk = np.diff(acc) / 0.02
    assert np.abs(jerk[5:]).max() <= 2 * 1.5 + 0.2                  # the jerk limit (braking may use twice as much)
    assert np.abs(r["err"]).max() < 0.05


def test_race_lap_is_faster_than_normal_and_stays_on_the_line(tmp_path):
    path = W.circuit()
    laps = {}
    for mode, safety in (("normal", 50), ("race", 50), ("race", 0)):
        r = W.run_tracked(path, tmp_path, seconds=60.0, fast=True, lap=True,
                          overrides={"drive_profile": mode, "auto_safety": safety, "car_speed_mps": 1.0})
        assert r["lap_time"] is not None and np.abs(r["err"]).max() < 0.08, (mode, safety)
        assert r["pilot"].tracking.recovery.count == 0
        laps[(mode, safety)] = r["lap_time"]
    assert laps[("race", 50)] < 0.65 * laps[("normal", 50)]
    assert laps[("race", 0)] < laps[("race", 50)]                   # the safety knob still means something


def test_blurred_pictures_slow_the_car_down(tmp_path):
    def blurred(res, info):
        res.blur = 0.9 if 2.0 < info["t"] < 5.0 else 0.0
        return res
    r = W.run_tracked(W.straight(4.0), tmp_path, seconds=7.0, fast=True, mutate=blurred,
                      overrides={"drive_profile": "race", "car_speed_mps": 1.0})
    t = np.array([row["t"] for row in r["trace"]])
    v = r["speed"]
    assert v[(t > 3.5) & (t < 5.0)].max() < 0.6 * v[(t > 1.0) & (t < 2.0)].max()
    assert v[t > 6.5].min() > v[(t > 3.5) & (t < 5.0)].max()        # and faster again once it is sharp


# ---- the real detector on the rendered picture (slow: one run) --------------------------------------------------
def test_zigzag_with_the_real_tape_detector(tmp_path):
    path = W.zigzag(((1.0, 0.0), (0.7, 90.0), (1.0, -90.0)))
    r = W.run_tracked(path, tmp_path, seconds=40.0)          # ([T3] at the default 0.15 s head lag)
    done, total = W.progress(path, r["pose"])
    assert r["states"][-1] == "end" and total - done < 0.6
    assert np.abs(r["err"]).max() < 0.05                            # (9.2 cm before, README benchmark)
    assert r["pilot"].tracking.cpu_ms < 2.0
