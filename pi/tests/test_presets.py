"""Test presets (car/presets.py, pi/presets/*.json): loading and validation, apply / "Back to my settings" exactness,
stacking across groups, the user's own presets, session tagging, test plans, the report's comparison by preset."""
import json
import os
import time

import pytest

from car import presets as P
from car import session_log
from car.config import PARAMS, SPEC
from car.controller import AutoOutput
from car.core import CarCore
from car.hardware import NullHardware
from car.tracker import TrackResult


class FakePilot:
    """Follows for `run_s` seconds, then stops with `final` ("end" / "lost")."""
    v_limit = None
    limit_reason = ""

    def __init__(self, run_s=1.0, final="end"):
        self.run_s, self.final, self.t = run_s, final, 0.0

    def reset(self):
        self.t = 0.0

    def observe(self, *a):
        pass

    def update(self, res, cfg, now, dt, nitro):
        self.t += dt
        if self.t > self.run_s:
            return AutoOutput(0.0, 0.0, self.final, stop=True)
        return AutoOutput(0.1, 30.0, "follow", plan={"v": 0.15, "limit": "cruise"})


def make_core(tmp_path, pilot=None):
    core = CarCore(str(tmp_path / "c.json"), NullHardware(), "synthetic")
    core.sessions.root = str(tmp_path / "sessions")
    core.presets.user_path = str(tmp_path / "user.json")     # never write into the repository's pi/presets
    core.cfg.set("session_video", "none")
    core.cfg.set("session_preroll_s", 0)
    core.last_client = time.time() + 1e6
    core.pilot = pilot or FakePilot()
    return core


def run(core, seconds, t0, tick=0.02):
    now = t0
    for i in range(int(seconds / tick)):
        now = t0 + i * tick
        core.vision.result = TrackResult(ts=now, frame_id=i, found=True, conf=0.9, err=0.0, reason="ok")
        core._tick(now, tick)
    return now + tick


def drive_once(core, t0, seconds=1.5, stop_by_user_after=None):
    """Engage, drive until the pilot stops (or the user stops after N s); returns the time after the run."""
    core.line_ready = True
    core.set_autopilot(True)
    assert core.mode == "auto"
    if stop_by_user_after is None:
        now = run(core, seconds, t0)
    else:
        now = run(core, stop_by_user_after, t0)
        core.set_autopilot(False)
        now = run(core, 0.1, now)
    assert core.mode == "manual"
    return now


def events(core):
    return [e["text"] for e in core.events]


# -- the files ---------------------------------------------------------------------------------------------------
def test_builtin_presets_are_valid_and_well_described():
    presets, groups, errors = P.load_presets()
    assert errors == []
    names = [g["name"] for g in groups]
    for g in ("Tape detection", "Autopilot model", "Speed", "Steering", "Camera", "Recovery"):
        assert g in names
    assert names[-1] == P.USER_GROUP
    for g in groups[:-1]:
        members = [p for p in presets if p["group"] == g["name"]]
        assert 4 <= len(members) <= 10, (g["name"], len(members))
        assert g["about"]
    shorts = set()
    for p in presets:
        assert 20 <= len(p["description"]) <= 220, p["id"]
        assert not set(p["params"]) & P.PROTECTED
        assert p["short"] not in shorts, p["short"]
        shorts.add(p["short"])
        if p["id"].endswith("_default"):           # a group's reference = the shipped values
            assert all(SPEC[k].default == v for k, v in p["params"].items()), p["id"]
    # the models are compared at one and the same safe speed
    models = [p for p in presets if p["group"] == "Autopilot model"]
    assert {p["params"]["auto_model"] for p in models} == {"hybrid", "pursuit", "predictive", "stanley", "cautious"}
    speed = {tuple(sorted((k, v) for k, v in p["params"].items() if k != "auto_model")) for p in models}
    assert len(speed) == 1
    # the start kick is at least what the motors need from rest (about 30 %) unless it is the "off" diagnostic
    for p in presets:
        if p["params"].get("start_mode") in ("kick", "shimmy"):
            assert p["params"].get("start_kick_pct", 45) >= 30


def test_invalid_presets_are_skipped_and_reported(tmp_path):
    good = {"id": "ok", "name": "OK", "description": "fine", "params": {"tape_min_score": 0.7}}
    data = {"group": "G", "presets": [
        good,
        {"id": "unknown", "params": {"no_such_key": 1}},
        {"id": "range", "params": {"tape_min_score": 9.0}},
        {"id": "type", "params": {"check_tape_width": 1}},
        {"id": "choice", "params": {"auto_model": "magic"}},
        {"id": "protected", "params": {"cam_pitch_deg": 30.0}},
        {"id": "whole", "params": {"auto_speed": 33.5}},
        {"id": "bad id!", "params": {"kp": 1.0}},
        {"id": "empty", "params": {}},
        dict(good, name="duplicate"),
    ]}
    (tmp_path / "g.json").write_text(json.dumps(data))
    (tmp_path / "broken.json").write_text("{not json")
    (tmp_path / "list.json").write_text(json.dumps([{"id": "listed", "group": "Other group", "params": {"kd": 0.4}}]))
    presets, groups, errors = P.load_presets(str(tmp_path))
    assert [p["id"] for p in presets] == ["listed", "ok"] or [p["id"] for p in presets] == ["ok", "listed"]
    text = "\n".join(errors)
    for word in ("no_such_key", "outside", "true or false", "magic", "measured on the car", "whole number",
                 "bad or missing id", "no \"params\"", "used twice", "broken.json"):
        assert word in text, word
    assert {"G", "Other group", P.USER_GROUP} <= {g["name"] for g in groups}


# -- applying and restoring -----------------------------------------------------------------------------------
def test_apply_stack_replace_and_restore_exactly(tmp_path):
    core = make_core(tmp_path)
    cfg, pm = core.cfg, core.presets
    # the team's own tuning, some of it on keys the presets touch
    mine = {"tape_min_score": 1.1, "tape_contrast": 30, "auto_model": "stanley", "drive_profile": "race",
            "cam_ev": -0.25}
    for k, v in mine.items():
        cfg.set(k, v)
    before = cfg.as_dict()

    assert pm.apply("tape_loose")
    assert cfg["tape_min_score"] == 0.6 and cfg["check_tape_width"] is False
    act = core.active_preset
    assert act["id"] == "tape_loose" and act["changed"]["tape_min_score"] == [1.1, 0.6]
    assert act["tag"] == "tape-loose"

    assert pm.apply("model_pursuit")                 # another group: stacks
    assert cfg["auto_model"] == "pursuit" and cfg["tape_min_score"] == 0.6
    assert core.active_preset["id"] == "tape_loose+model_pursuit"
    assert core.active_preset["tag"] == "tape-loose.pursuit"

    assert pm.apply("tape_no_model")                 # same group: replaces "Looser", its leftovers go back to mine
    assert cfg["tape_learned"] is False
    assert cfg["tape_min_score"] == 1.1 and cfg["tape_contrast"] == 30 and cfg["check_tape_width"] is True
    assert [p["id"] for p in core.active_preset["presets"]] == ["model_pursuit", "tape_no_model"]

    cfg.set("kd", 0.77)                              # a manual change to a setting no preset touches: kept
    assert pm.remove("model_pursuit")
    assert cfg["auto_model"] == "stanley" and cfg["drive_profile"] == "race"
    assert pm.restore()
    after = cfg.as_dict()
    assert after.pop("kd") == 0.77
    before.pop("kd")
    assert after == before                           # exactly the user's values
    assert core.active_preset is None and pm.saved == {}
    assert "Back to your own settings" in events(core)[-1]


def test_presets_wait_for_the_autopilot_but_restore_does_not(tmp_path):
    core = make_core(tmp_path, FakePilot(run_s=30))
    core.line_ready = True
    core.set_autopilot(True)
    assert not core.presets.apply("speed_race")
    assert "Stop the autopilot first" in events(core)[-1]
    core.set_autopilot(False)
    assert core.presets.apply("speed_race")
    core.line_ready = True
    core.set_autopilot(True)
    assert core.presets.restore() and core.cfg["drive_profile"] == "normal"     # the way out, any time


def test_messages_snapshot_and_hello(tmp_path):
    core = make_core(tmp_path)
    cid = core.client_connected()
    core.handle({"t": "preset_apply", "id": "steer_calm"}, cid)
    snap = core.snapshot()
    json.dumps(snap)
    assert snap["presets"]["active"]["id"] == "steer_calm"
    assert snap["presets"]["active"]["changed"]["pursuit_gain"] == [1.6, 1.25]
    hello = core.hello(cid)
    json.dumps(hello)
    assert any(p["id"] == "steer_calm" for p in hello["presets"]["presets"])
    core.handle({"t": "preset_apply", "id": "nope"}, cid)
    assert "Unknown preset" in events(core)[-1]
    core.handle({"t": "preset_restore"}, cid)
    assert core.cfg["pursuit_gain"] == 1.6 and core.snapshot()["presets"]["active"] is None
    # "Reset all to defaults" forgets the remembered values (they would undo the reset)
    core.handle({"t": "preset_apply", "id": "steer_sharp"}, cid)
    core.handle({"t": "cfg_reset"}, cid)
    assert core.active_preset is None and core.presets.saved == {} and core.cfg["pursuit_gain"] == 1.6


def test_state_survives_a_restart_of_the_car(tmp_path):
    core = make_core(tmp_path)
    core.cfg.set("guide_speed_mps", 0.42)
    core.presets.apply("speed_guide_025")
    core.cfg.save()
    core2 = CarCore(str(tmp_path / "c.json"), NullHardware(), "synthetic")
    assert core2.active_preset["id"] == "speed_guide_025" and core2.cfg["guide_speed_mps"] == 0.25
    core2.presets.restore()
    assert core2.cfg["guide_speed_mps"] == 0.42


# -- the user's own presets --------------------------------------------------------------------------------------
def test_save_apply_and_delete_user_presets(tmp_path):
    core = make_core(tmp_path)
    cfg, pm = core.cfg, core.presets
    cfg.set("tape_min_score", 0.75)
    cfg.set("pursuit_gain", 1.9)
    cfg.set("steer_trim", 3.0)                       # wiring / calibration: never in a preset
    pid = pm.save_user("Track B calm", "for the long bend")
    assert pid == "user_track_b_calm"
    stored = json.load(open(tmp_path / "user.json"))["presets"][0]
    assert stored["params"]["tape_min_score"] == 0.75 and "steer_trim" not in stored["params"]
    assert not set(stored["params"]) & P.NOT_SAVED
    p = pm.by_id[pid]
    assert p["user"] and p["group"] == P.USER_GROUP and p["description"] == "for the long bend"

    cfg.set("tape_min_score", 1.2)
    cfg.set("pursuit_gain", 1.0)
    assert pm.apply(pid)
    assert cfg["tape_min_score"] == 0.75 and cfg["pursuit_gain"] == 1.9 and cfg["steer_trim"] == 3.0
    assert set(core.active_preset["changed"]) == {"tape_min_score", "pursuit_gain"}

    assert pm.save_user("Track B calm") == pid       # same name: replaced, not duplicated
    assert len(json.load(open(tmp_path / "user.json"))["presets"]) == 1
    assert not pm.delete_user("tape_loose")          # built-in presets cannot be deleted
    assert pm.delete_user(pid)
    assert pid not in pm.by_id and core.active_preset is None
    assert cfg["tape_min_score"] == 1.2 and cfg["pursuit_gain"] == 1.0      # its settings went back to mine


# -- sessions and the report --------------------------------------------------------------------------------------
def test_runs_are_tagged_with_their_preset_and_compared_in_the_report(tmp_path):
    from tools import session_report
    core = make_core(tmp_path, FakePilot(run_s=1.0, final="end"))
    t = time.time()
    t = drive_once(core, t)                          # my settings
    core.presets.apply("tape_strict")
    core.presets.apply("speed_guide_025")
    t = drive_once(core, t + 1)
    core.pilot = FakePilot(run_s=1.0, final="lost")
    t = drive_once(core, t + 1)
    assert core.sessions.flush(15)
    names = sorted(os.listdir(core.sessions.root))
    assert len(names) == 3 and "_p-" not in names[0]
    assert names[1].endswith("_p-tape-strict.g025") and session_log.NAME_RE.match(names[1])
    meta = json.load(open(os.path.join(core.sessions.root, names[1], "meta.json")))
    assert meta["preset"]["id"] == "tape_strict+speed_guide_025"
    assert meta["preset"]["changed"]["tape_min_score"] == [0.9, 1.3]
    listed = session_log.list_sessions(core.sessions.root)
    assert {s["preset"] for s in listed} == {None, "Stricter (anti-reflection) + Guide 0.25 m/s"}
    summary = json.load(open(os.path.join(core.sessions.root, names[2], "summary.json")))
    assert summary["preset"] == "Stricter (anti-reflection) + Guide 0.25 m/s"

    written = session_report.build(core.sessions.root, use_svg=True)
    index = open(written[0], encoding="utf-8").read()
    assert "By test preset" in index and "my settings (no preset)" in index
    rows = {r["preset"]: r for r in session_report.preset_groups(
        [session_report.Session(os.path.join(core.sessions.root, n)) for n in names])}
    strict = rows["Stricter (anti-reflection) + Guide 0.25 m/s"]
    assert strict["runs"] == 2 and strict["ends"] == {"end_of_line": 1, "line_lost": 1}
    assert strict["follow_s"] > 1.5 and strict["mean_speed_pct"] > 0
    run_page = open(os.path.join(core.sessions.root, names[1], "report.html"), encoding="utf-8").read()
    assert "Test preset: Stricter" in run_page and "tape_min_score" in run_page


# -- test plans --------------------------------------------------------------------------------------------------
def test_test_plan_steps_through_the_presets(tmp_path):
    core = make_core(tmp_path, FakePilot(run_s=4.0, final="end"))
    cfg, pm = core.cfg, core.presets
    cfg.set("tape_min_score", 1.05)
    pm.apply("speed_guide_025")                      # active before the plan: kept for every step
    base = cfg.as_dict()
    assert pm.plan_start(["tape_default", "tape_loose", "model_stanley", "tape_strict"])
    assert pm.plan["steps"][0]["state"] == "ready" and cfg["tape_min_score"] == 0.9
    assert core.active_preset["id"] == "speed_guide_025+tape_default"
    assert core.active_preset["test_plan"]["step"] == 1
    assert not pm.apply("tape_loose")                # the plan chooses the presets
    t = time.time()

    t = drive_once(core, t, stop_by_user_after=1.0)  # a bad start, stopped by the user: not counted
    assert pm.plan["i"] == 0 and pm.plan["steps"][0]["state"] == "ready"
    assert "not counted" in events(core)[-1]

    t = drive_once(core, t + 1, seconds=4.5)         # step 1: end of the line
    st = pm.plan["steps"][0]
    assert st["state"] == "done" and st["result"]["end_reason"] == "end_of_line"
    assert st["session"] and "_p-g025.tape-def" in st["session"]      # (-2: the bad start had the same name)
    assert pm.plan["i"] == 1 and cfg["tape_min_score"] == 0.6 and cfg["guide_speed_mps"] == 0.25

    core.pilot = FakePilot(run_s=4.0, final="lost")
    t = drive_once(core, t + 1, seconds=4.5)         # step 2: line lost
    assert pm.plan["steps"][1]["result"]["end_reason"] == "line_lost"
    assert cfg["auto_model"] == "stanley" and cfg["tape_min_score"] == 1.05     # tape back to mine, model changed
    assert cfg["guide_speed_mps"] == 0.25           # model presets leave the speed alone: groups are independent

    assert core.sessions.flush(15)
    run(core, 0.1, t)                                # the recorder's summary reaches the checklist
    assert pm.plan["steps"][1]["result"]["mean_speed_pct"] > 0

    assert pm.plan_skip()                            # step 3 skipped -> step 4 (strict)
    assert pm.plan["steps"][2]["state"] == "skipped" and cfg["tape_min_score"] == 1.3
    t = drive_once(core, t + 1, seconds=4.5)
    assert pm.plan["state"] == "done"
    assert cfg.as_dict() == base                     # back to the settings from before the plan
    assert core.active_preset["id"] == "speed_guide_025"
    view = core.snapshot()["presets"]["plan"]
    assert [s["state"] for s in view["steps"]] == ["done", "done", "skipped", "done"]
    json.dumps(view)
    assert pm.plan_stop() and pm.plan is None        # "Close"
    meta = json.load(open(os.path.join(core.sessions.root, pm_session(core, 3), "meta.json")))
    assert meta["preset"]["test_plan"]["step"] == 4 and meta["preset"]["test_plan"]["of"] == 4


def pm_session(core, idx):
    assert core.sessions.flush(15)
    return sorted(os.listdir(core.sessions.root))[idx]


def test_stopping_a_test_plan_restores_and_refuses_bad_plans(tmp_path):
    core = make_core(tmp_path)
    pm = core.presets
    before = core.cfg.as_dict()
    assert not pm.plan_start([]) and not pm.plan_start(["tape_loose", "nope"])
    assert pm.plan_start(["tape_loose", "tape_strict"])
    assert core.cfg["tape_min_score"] == 0.6
    assert pm.plan_stop()
    assert pm.plan["state"] == "stopped" and core.cfg.as_dict() == before and core.active_preset is None
    assert pm.plan_stop() and pm.plan is None
    # "Back to my settings" during a plan stops it too
    pm.plan_start(["model_cautious"])
    pm.restore()
    assert pm.plan["state"] == "stopped" and core.cfg.as_dict() == before


def test_server_lists_the_presets(tmp_path):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    import server
    core = make_core(tmp_path)
    old = server.core
    server.core = core
    try:
        data = TestClient(server.app).get("/api/presets").json()
    finally:
        server.core = old
    assert data["rev"] == core.presets.rev and len(data["presets"]) >= 30 and data["errors"] == []


def test_every_preset_applies_cleanly(tmp_path):
    """Each built-in preset sets exactly its values through Config.set (no clamping, no silent change)."""
    core = make_core(tmp_path)
    before = core.cfg.as_dict()
    for p in core.presets.presets:
        assert core.presets.apply(p["id"]), p["id"]
        for k, v in p["params"].items():
            assert core.cfg[k] == v, (p["id"], k)
        core.presets.restore()
        assert core.cfg.as_dict() == before, p["id"]
    assert core.presets.saved == {} and {q.key for q in PARAMS} == set(before)


def test_atlas_driving_styles_only_use_the_atlas_settings():
    """The Simple settings card's chips: ATLAS keys only, slowest <= top, never below 20 % (the motors stall)."""
    presets, groups, errors = P.load_presets()
    assert errors == [] and groups[0]["name"] == "ATLAS driving style"
    styles = [p for p in presets if p["group"] == "ATLAS driving style"]
    allowed = {"auto_model", "auto_safety", "atlas_max_speed", "atlas_min_speed", "atlas_head", "atlas_look_up_s",
               "atlas_views"}
    assert 5 <= len(styles) <= 6
    for p in styles:
        prm = p["params"]
        assert set(prm) <= allowed and prm["auto_model"] == "atlas", p["id"]
        assert 20 <= prm["atlas_min_speed"] <= prm["atlas_max_speed"], p["id"]
    assert any(p["params"]["atlas_max_speed"] == 100 for p in styles)
    assert any(p["params"]["atlas_head"] is False for p in styles)
