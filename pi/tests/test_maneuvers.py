"""[M] Manoeuvres on top of the autopilot (car/maneuvers.py, car/arrows.py): going around an obstacle that stands on
the tape (arrow sign on it -> that side, else the default side) and "Join a line".

Unit tests of the pieces, then the REAL core driving the simulated car (car/simcar.py) as in test_end_to_end.py.
The simulator knows where the car's body really is: `sim.min_clear_m` is the closest it came to the box.
"""
import math

import cv2
import numpy as np
import pytest

from car.arrows import ArrowVote, find_arrow
from car.maneuvers import CAR_HALF_W, AxleOdometry, body_side, swing_path
from test_end_to_end import engage, make


# ---- arrow sign --------------------------------------------------------------------------------------------------
def _sign(direction, dark_on_light=True, size=1.0, shift=(0, 0)):
    img = np.full((240, 320, 3), 110, np.uint8)
    paper, ink = ((235, 235, 235), (25, 25, 25)) if dark_on_light else ((25, 25, 25), (235, 235, 235))
    cx, cy = 160 + shift[0], 110 + shift[1]
    cv2.rectangle(img, (int(cx - 80 * size), int(cy - 55 * size)), (int(cx + 80 * size), int(cy + 55 * size)), paper, -1)
    pts = np.array([(-50, -12), (5, -12), (5, -30), (50, 0), (5, 30), (5, 12), (-50, 12)], np.float64) * size
    if direction == "left":
        pts[:, 0] *= -1
    cv2.fillPoly(img, [(pts + (cx, cy)).astype(np.int32)], ink)
    return img


@pytest.mark.parametrize("direction", ["left", "right"])
@pytest.mark.parametrize("dark_on_light", [True, False])
def test_arrow_direction_is_read_in_both_tones_and_sizes(direction, dark_on_light):
    for size, shift in ((1.0, (0, 0)), (0.6, (40, 30)), (1.3, (-10, 5))):
        got = find_arrow(_sign(direction, dark_on_light, size, shift))
        assert got is not None and got["dir"] == direction, (size, got)
        assert got["polarity"] == ("dark" if dark_on_light else "bright")


def test_other_shapes_are_not_arrows():
    def canvas():
        return np.full((240, 320, 3), 235, np.uint8)
    ink = (20, 20, 20)
    shapes = {}
    c = canvas(); cv2.rectangle(c, (100, 90), (220, 150), ink, -1); shapes["bar"] = c
    c = canvas(); cv2.rectangle(c, (120, 80), (200, 160), ink, -1); shapes["square"] = c
    c = canvas(); cv2.fillPoly(c, [np.array([(100, 80), (220, 120), (100, 160)])], ink); shapes["triangle"] = c
    c = canvas(); cv2.circle(c, (160, 120), 45, ink, -1); shapes["disc"] = c
    c = canvas(); cv2.ellipse(c, (160, 120), (70, 35), 0, 0, 360, ink, -1); shapes["ellipse"] = c
    c = canvas(); cv2.rectangle(c, (100, 105), (220, 135), ink, -1); cv2.rectangle(c, (145, 60), (175, 180), ink, -1)
    shapes["cross"] = c
    c = canvas(); cv2.putText(c, "STOP", (70, 140), 0, 2.2, ink, 8); shapes["text"] = c
    shapes["empty"] = canvas()
    for name, img in shapes.items():
        assert find_arrow(img) is None, name


def test_an_arrow_cut_by_the_picture_edge_is_not_trusted():
    img = _sign("right")
    assert find_arrow(img[:, :200]) is None            # the head is outside the picture


def test_arrow_vote_needs_a_clear_majority():
    v = ArrowVote()
    v.add({"dir": "left", "score": 0.8})
    assert v.decision() is None                         # one frame is never enough
    v.add({"dir": "left", "score": 0.9})
    v.add(None)
    assert v.decision() == "left" and v.as_dict()["frames"] == 3
    v.add({"dir": "right", "score": 0.7})
    v.add({"dir": "right", "score": 0.7})
    assert v.decision() is None                         # 2 against 2: no decision -> the default side


# ---- geometry of the swing ---------------------------------------------------------------------------------------
def test_swing_path_reaches_the_lane_and_backs_up_only_when_needed():
    P, rev, deg = swing_path(lane_m=0.30, edge_m=0.10, gap_m=0.60, radius_m=0.19, reverse_max_m=0.20)
    assert rev == 0.0 and 40 <= deg <= 46                # plenty of room: the gentlest swing, no reversing
    assert abs(P[-1, 0] - 0.30) < 0.01 and P[0, 0] == 0.0 and np.all(np.diff(P[:, 0]) >= -1e-9)
    _, rev_near, _ = swing_path(0.30, 0.10, 0.30, 0.19, 0.30)
    assert rev_near is not None and rev_near > 0.0       # closer: the car must back up first
    _, rev_none, _ = swing_path(0.30, 0.10, 0.10, 0.19, 0.0)
    assert rev_none is None                              # touching distance and no reversing allowed: impossible
    _, rev_wide, _ = swing_path(0.45, 0.25, 0.30, 0.19, 0.60)
    assert rev_wide > rev_near                           # a wider obstacle needs more room


def test_the_rear_of_the_car_is_dragged_behind_the_front():
    P, _, _ = swing_path(0.30, 0.10, 0.60, 0.19, 0.0)
    side = body_side(P, 0.17)
    assert side.shape == (len(P), 5, 2)
    assert abs(side[0, 0, 0] + CAR_HALF_W) < 1e-6        # at the start the inner side is half a car left of the tape
    k = len(P) - 1                                       # front on the lane: the rear is not there yet
    assert side[k, 4, 0] < side[k, 0, 0] - 0.03


def test_axle_odometry_moves_the_front_axle_sideways_in_a_turn():
    cfg = {"car_speed_mps": 0.5, "wheelbase_cm": 17.0, "steer_max_deg": 35.0, "track_width_cm": 15.0,
           "axle_yaw_share": 0.3}
    odo = AxleOdometry()
    for k in range(100):                                 # 2 s straight at 30 %: 0.30 m
        odo.step(k * 0.02, 0.02, 30.0, 30.0, 0.0, cfg, 1.0)
    assert abs(odo.pose[1] - 0.30) < 1e-6 and abs(odo.pose[0]) < 1e-9
    odo.reset(0.0)
    for k in range(50):                                  # 1 s at full right lock
        odo.step(k * 0.02, 0.02, 30.0, 30.0, 1.0, cfg, 1.0)
    x, z, th = odo.pose
    omega = 0.15 * math.tan(math.radians(35.0)) / 0.17
    assert abs(th - omega) < 1e-6
    # the front axle is one wheelbase ahead of the rear axle, which runs on a circle of radius v / omega
    r = 0.15 / omega
    assert abs(x - (r * (1 - math.cos(th)) + 0.17 * math.sin(th))) < 0.005
    odo.reset(0.0)
    for k in range(50):                                  # the start-up kick (90 %) is cut back to what was asked
        odo.step(k * 0.02, 0.02, 90.0, 90.0, 0.0, cfg, 0.2)
    assert abs(odo.pose[1] - 0.2) < 1e-6


# ---- obstacle on the line: the real core on the simulated car ------------------------------------------------------
def _bypass(tmp_path, arrow=None, reflections=True, box=0.9, seconds=45.0, **cfg):
    core, st = make(tmp_path, "straight", length=4.0, reflections=reflections, drive_profile="guide",
                    obstacle_action="bypass", **cfg)
    events = []
    core.maneuvers.listeners.append(events.append)
    st.sim.place_box(box, arrow=arrow)
    z_box = st.sim.boxes[0][3]
    engage(st)
    st.run(seconds, until=lambda s: s.core.mode != "auto" or (
        not s.core.maneuvers.active and s.core.maneuvers.last is not None and s.sim.pose()[1] > z_box + 0.9))
    if core.mode == "auto" and core.maneuvers.last and core.maneuvers.last["ok"]:
        st.run(1.5, until=lambda s: s.core.mode != "auto")       # ... and a moment of plain line following
    return core, st, events, z_box


def test_default_is_still_to_wait_in_front_of_the_obstacle(tmp_path):
    core, st = make(tmp_path, "straight", length=3.0, drive_profile="guide")
    assert core.cfg["obstacle_action"] == "wait"
    st.sim.place_box(0.8)
    engage(st)
    st.run(8.0)
    assert core.mode == "auto" and core.blocked and core.auto_state in ("blocked", "checking")
    assert not core.maneuvers.active and core.maneuvers.last is None
    assert st.sim.min_clear_m > 0.05 and abs(st.sim.speed_mps()) < 0.01
    assert not [e for e in st.log if e["kind"] in ("maneuver", "end", "lost")], [e["text"] for e in st.log]
    st.sim.clear_boxes()                                 # taken away: it drives on, as before
    x0 = st.sim.travelled
    st.run(8.0, until=lambda s: s.sim.travelled > x0 + 0.3)
    assert st.sim.travelled > x0 + 0.3 and core.mode == "auto"


def test_goes_around_on_the_default_side_and_merges_back_smoothly(tmp_path):
    core, st, events, z_box = _bypass(tmp_path)
    texts = [e["text"] for e in st.log]
    last = core.maneuvers.last
    assert last and last["ok"] and last["kind"] == "bypass", texts
    assert last["side"] == "right" and last["side_source"] == "default"
    assert any("checked 3 times" in t for t in texts) and any("no arrow" in t for t in texts), texts
    what = [e["what"] for e in events]
    assert what.index("obstacle_confirmed") < what.index("side_decided") < what.index("swing_planned") \
        < what.index("line_locked") < what.index("finished")
    assert st.sim.min_clear_m > 0.02                     # never touched the box
    assert core.mode == "auto" and st.sim.pose()[1] > z_box + 0.5
    assert abs(st.sim.cross_track_m()) < 0.03            # back ON the tape
    # it passed on the right, and came back in one curve: once the car is back near the tape it stays there
    rows = [r for r in st.trace if r["state"].startswith("bypass")]
    assert max(r["err"] for r in rows) > 0.20 and min(r["err"] for r in rows) > -0.05
    err = np.array([r["err"] for r in st.trace])
    back = int(np.argmax(err)) + int(np.argmax(np.abs(err[int(np.argmax(err)):]) < 0.04))
    assert np.all(np.abs(err[back:]) < 0.06)             # (no swinging across the tape, no second excursion)
    assert "bypass:swing" in {r["state"] for r in rows} and "bypass:approach" in {r["state"] for r in rows}
    # after the hand-over the following model keeps the tape
    tail = [r for r in st.trace if r["t"] > st.t - 1.0]
    assert all(r["mode"] == "auto" and ":" not in r["state"] for r in tail) and max(abs(r["err"]) for r in tail) < 0.03


@pytest.mark.parametrize("arrow,reflections", [("left", True), ("right", False)])
def test_the_arrow_on_the_obstacle_chooses_the_side(tmp_path, arrow, reflections):
    core, st, events, z_box = _bypass(tmp_path, arrow=arrow, reflections=reflections)
    texts = [e["text"] for e in st.log]
    last = core.maneuvers.last
    assert last and last["ok"] and last["side"] == arrow and last["side_source"] == "arrow", texts
    decided = [e for e in events if e["what"] == "side_decided"][0]
    assert decided["votes"][arrow] >= 2 and decided["votes"]["left" if arrow == "right" else "right"] == 0
    rows = [r["err"] for r in st.trace if r["state"].startswith("bypass")]
    assert (min(rows) < -0.20) if arrow == "left" else (max(rows) > 0.20)
    assert st.sim.min_clear_m > 0.02 and abs(st.sim.cross_track_m()) < 0.03 and core.mode == "auto"
    assert not core.vision.arrow_scan                    # the arrow search is switched off again


def test_without_room_it_says_so_and_waits(tmp_path):
    """Reversing forbidden and the car stopped close to the box: no blind attempt."""
    core, st, events, _ = _bypass(tmp_path, seconds=14.0, bypass_reverse_max_cm=0, bypass_gap_cm=10)
    texts = [e["text"] for e in st.log]
    assert any("Not enough room" in t for t in texts), texts
    assert core.maneuvers.last["result"] == "no room" and not core.maneuvers.active
    assert core.mode == "auto" and core.blocked and st.sim.min_clear_m > 0.05
    assert "swing_planned" not in [e["what"] for e in events]


def test_no_going_around_with_an_uncalibrated_camera(tmp_path):
    """Distances from a guessed camera geometry are up to 1.5 x off (the car touched the box in the simulator):
    the car waits, as in the default mode, and says why."""
    core, st = make(tmp_path, "straight", setup="fresh", length=4.0, drive_profile="guide", obstacle_action="bypass")
    assert not core.cfg["cam_calib_done"]
    st.sim.place_box(0.9)
    engage(st)
    st.run(12.0)
    assert core.mode == "auto" and core.blocked and not core.maneuvers.active and core.maneuvers.last is None
    assert any("needs a calibrated camera" in e["text"] for e in st.log), [e["text"] for e in st.log]
    assert st.sim.min_clear_m > 0.05


def test_autopilot_off_and_emergency_stop_end_a_manoeuvre(tmp_path):
    core, st = make(tmp_path, "straight", length=4.0, drive_profile="guide", obstacle_action="bypass")
    st.sim.place_box(0.9)
    engage(st)
    st.run(20.0, until=lambda s: s.core.auto_state == "bypass:swing")
    assert core.maneuvers.active and core.maneuvers.snapshot()["phase"] == "swing"
    st.send({"t": "autopilot", "on": False})
    st.run(0.5)
    assert core.mode == "manual" and not core.maneuvers.active and abs(core.speed) < 1.0
    st.send({"t": "join_line"})
    st.run(0.3)
    assert core.maneuvers.active and core.maneuvers.kind == "join" and core.mode == "auto"
    st.send({"t": "estop"})
    st.run(0.3)
    assert core.estop and core.mode == "manual" and not core.maneuvers.active
    st.send({"t": "join_line"})                          # refused until the emergency stop is reset
    st.run(0.1)
    assert not core.maneuvers.active


# ---- join a line ---------------------------------------------------------------------------------------------------
def _join(tmp_path, side_cm, yaw_deg, seconds=70.0, reflections=True):
    core, st = make(tmp_path, "straight", length=4.0, reflections=reflections, drive_profile="guide")
    st.sim.reset(s=st.sim.track.start_s + 0.9, side_m=side_cm / 100.0, yaw_deg=yaw_deg)
    st.run(0.5)
    st.send({"t": "join_line"})
    assert core.mode == "auto" and core.maneuvers.kind == "join"
    st.run(seconds, until=lambda s: not s.core.maneuvers.active)
    t_join = st.t
    st.run(2.0, until=lambda s: s.core.mode != "auto")
    return core, st, t_join


@pytest.mark.parametrize("side_cm,yaw_deg,reflections", [(30, 0, True), (-25, 0, False), (15, 20, True)])
def test_join_a_line_beside_the_car(tmp_path, side_cm, yaw_deg, reflections):
    core, st, t_join = _join(tmp_path, side_cm, yaw_deg, reflections=reflections)
    last = core.maneuvers.last
    assert last and last["ok"] and last["kind"] == "join", [e["text"] for e in st.log]
    after = [r for r in st.trace if r["t"] > t_join]
    assert max(abs(r["err"]) for r in after) < 0.04      # on the tape at the hand-over, and it stays on it
    assert {r["state"] for r in st.trace} >= {"join:look", "join:approach"}
    # one curve onto the tape: the car comes nearer all the time and does not swing across it
    err = np.array([r["err"] for r in st.trace if r["state"] == "join:approach"])
    sign = 1.0 if side_cm > 0 else -1.0
    assert (sign * err).min() > -0.04 and np.all(np.diff(np.abs(err)) < 0.01)


def test_join_a_line_turns_round_when_the_tape_is_behind(tmp_path):
    core, st, t_join = _join(tmp_path, -35, -120)
    texts = [e["text"] for e in st.log]
    last = core.maneuvers.last
    assert last and last["ok"], texts
    assert any("turning to look elsewhere" in t for t in texts), texts
    assert abs(st.sim.cross_track_m()) < 0.04


def test_join_a_line_gives_up_cleanly_far_from_any_tape(tmp_path):
    core, st = make(tmp_path, "straight", length=2.0, reflections=False, drive_profile="guide")
    st.sim.reset(s=st.sim.track.start_s + 0.5, side_m=2.5)         # 2.5 m beside the tape: nothing to find
    st.run(0.5)
    st.send({"t": "join_line"})
    st.run(150.0, until=lambda s: s.core.mode != "auto")
    assert core.mode == "manual" and not core.maneuvers.active
    assert core.maneuvers.last["ok"] is False and "No tape found" in core.maneuvers.last["result"]
    assert abs(st.sim.speed_mps()) < 0.02
    assert [e for e in st.log if e["kind"] == "maneuver" and e["level"] == "danger"]


def test_snapshot_and_session_carry_the_manoeuvre(tmp_path):
    import json
    import os
    core, st = make(tmp_path, "straight", length=4.0, drive_profile="guide")
    assert core.snapshot()["maneuver"] == {"active": None, "last": None}
    st.sim.reset(s=st.sim.track.start_s + 0.9, side_m=0.25)
    st.run(0.5)
    st.send({"t": "join_line"})
    st.run(1.0)
    snap = core.snapshot()["maneuver"]
    assert snap["active"] == "join" and snap["phase"] in ("look", "approach") and "note" in snap
    json.dumps(core.snapshot())                           # the console's state message stays serialisable
    st.run(40.0, until=lambda s: not s.core.maneuvers.active)
    st.send({"t": "autopilot", "on": False})
    st.run(0.5)
    core.sessions.flush()
    root = str(tmp_path / "sessions")
    name = sorted(os.listdir(root))[-1]
    rows = [json.loads(l) for l in open(os.path.join(root, name, "telemetry.jsonl"))]
    assert any(str(r.get("state", "")).startswith("join:") and "maneuver" in r for r in rows)
