"""Autopilot session recording (car/session_log.py), its server endpoints and the PC report tool."""
import io
import json
import math
import os
import shutil
import time
import zipfile

import cv2
import numpy as np
import pytest

from car import session_log
from car.controller import AutoOutput
from car.core import CarCore
from car.hardware import NullHardware
from car.tracker import TrackResult


class FakePilot:
    """Follows for `run_s` seconds (searching for a moment in the middle), then stops with `final`."""
    v_limit = None
    limit_reason = ""

    def __init__(self, run_s=2.0, final="end"):
        self.run_s, self.final, self.t = run_s, final, 0.0

    def reset(self):
        self.t = 0.0

    def observe(self, *a):
        pass

    def update(self, res, cfg, now, dt, nitro):
        self.t += dt
        if self.t > self.run_s:
            return AutoOutput(0.0, 0.0, self.final, stop=True)
        state = "search" if 0.4 * self.run_s < self.t < 0.5 * self.run_s else "follow"
        return AutoOutput(0.3 * math.sin(self.t * 3), 30.0, state,
                          plan={"path": [[0, 0.1], [0.01, 0.4]], "target": [0.01, 0.3], "look": 0.3, "kappa": 0.2,
                                "v": 0.15, "limit": "obstacle 30 cm (sonic)" if self.t > 0.8 * self.run_s else "cruise",
                                "latency": 110, "shift": 0.17, "gaps": [[0.3, 0.35]], "np_value": np.float32(1.5)})


def make_core(tmp_path, pilot=None, **cfg):
    core = CarCore(str(tmp_path / "c.json"), NullHardware(), "synthetic")
    core.sessions.root = str(tmp_path / "sessions")
    for k, v in cfg.items():
        core.cfg.set(k, v)
    core.last_client = time.time() + 1e6        # the console is "connected" for the whole test
    if pilot is not None:
        core.pilot = pilot
    return core


def frame(i):
    img = np.full((240, 320, 3), 60, np.uint8)
    cv2.line(img, (160 + int(40 * math.sin(i / 5)), 240), (170, 0), (230, 230, 230), 14)
    return img


def run(core, seconds, t0=None, fps_frames=20, tick=0.02, before=None):
    """Simulated time: ticks at 50 Hz and camera frames at fps_frames, faster than real time."""
    t0 = time.time() if t0 is None else t0
    n = int(seconds / tick)
    every = max(1, int(round(1.0 / fps_frames / tick)))
    now = t0
    for i in range(n):
        now = t0 + i * tick
        if before:
            before(i, now)
        if i % every == 0:
            res = TrackResult(ts=now, frame_id=i, found=True, conf=0.9, err=0.1, reason="ok")
            core.vision.result = res
            core.sessions.on_frame(frame(i), res, now)
        core._tick(now, tick)
    return now


def only_session(core):
    names = os.listdir(core.sessions.root)
    assert len(names) == 1, names
    return os.path.join(core.sessions.root, names[0])


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# -- a whole run -----------------------------------------------------------------------------------------
def test_engage_ticks_frames_disengage_makes_a_complete_session(tmp_path):
    core = make_core(tmp_path, FakePilot(run_s=2.0, final="end"), session_preroll_s=1.0)
    run(core, 1.0, time.time() - 1.02)         # the second before engaging: kept as pre-roll
    core.line_ready = True
    core.set_autopilot(True)
    assert core.mode == "auto" and core.sessions.active
    core.sessions.mark("here")
    run(core, 3.0, time.time())
    assert core.mode == "manual"               # the fake pilot reached the end of the line
    assert not core.sessions.active
    assert core.sessions.flush(15)

    folder = only_session(core)
    assert os.path.basename(folder).endswith(f"_{core.cfg['auto_model']}_s{core.cfg['auto_safety']}")   # [C1] Params
    files = set(os.listdir(folder))
    assert {"meta.json", "telemetry.jsonl", "events.jsonl", "raw.avi", "overlay.avi", "summary.json",
            "detector.jsonl", "system.jsonl"} <= files

    meta = json.load(open(os.path.join(folder, "meta.json")))
    assert meta["model"] == core.cfg["auto_model"] and meta["config"]["auto_speed"] == core.cfg["auto_speed"]
    assert "python" in meta["versions"] and meta["preroll_s"] > 0.5

    rows = read_jsonl(os.path.join(folder, "telemetry.jsonl"))
    auto_rows = [r for r in rows if r["t"] >= 0]
    assert any(r["t"] < 0 for r in rows)                       # pre-roll telemetry
    assert 30 <= len(auto_rows) <= 50                           # ~20 Hz over ~2 s
    r = auto_rows[5]
    assert r["state"] == "follow" and r["speed"] > 0 and "plan" in r and "path" not in r["plan"]
    assert r["plan"]["gaps"] == 1 and r["plan"]["np_value"] == 1.5   # numpy values serialised
    for key in ("found", "conf", "offset_cm", "heading", "path_cm", "clutter", "glare", "cam_yaw"):
        assert key in r["det"]
    assert "obstacle" in r and "pan" in r and "vision" in r

    events = read_jsonl(os.path.join(folder, "events.jsonl"))
    kinds = [e["kind"] for e in events]
    assert kinds[0] == "session" and kinds[-1] == "session"
    assert "mark" in kinds and "end" in kinds and "state" in kinds

    summary = json.load(open(os.path.join(folder, "summary.json")))
    assert summary["end_reason"] == "end_of_line"
    assert 1.9 <= summary["duration_s"] <= 2.2
    assert summary["max_speed_pct"] > 0 and summary["time_searching_s"] > 0.1
    assert "obstacle" in summary["time_by_speed_limit_s"] and "cruise" in summary["time_by_speed_limit_s"]

    for name in ("raw.avi", "overlay.avi"):
        cap = cv2.VideoCapture(os.path.join(folder, name))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, img = cap.read()
        cap.release()
        assert ok and img.shape[:2] == (240, 320)
        # video time follows the clock: pre-roll (~1 s) + run (~2 s) at 10 fps
        assert 25 <= n <= 35, (name, n)
    assert core.sessions.status()["last"]["end_reason"] == "end_of_line"


@pytest.mark.parametrize("how, reason", [("user", "user"), ("estop", "estop"), ("link", "link_lost"),
                                          ("lost", "line_lost")])
def test_every_way_of_stopping_ends_the_session(tmp_path, how, reason):
    core = make_core(tmp_path, FakePilot(run_s=0.6 if how == "lost" else 30.0, final="lost"),
                     session_video="none", session_preroll_s=0)
    core.line_ready = True
    core.set_autopilot(True)
    cid = core.client_connected()
    core.last_client = time.time() + 1e6

    def act(i, now):
        if i == 20:
            if how == "user":
                core.set_autopilot(False)
            elif how == "estop":
                core.handle({"t": "estop"}, cid)
            elif how == "link":
                core.client_disconnected(cid)
                core.last_client = 0.0

    run(core, 1.2, time.time(), before=act)
    assert core.mode == "manual" and not core.sessions.active
    assert core.sessions.flush(10)
    summary = json.load(open(os.path.join(only_session(core), "summary.json")))
    assert summary["end_reason"] == reason
    assert session_log.video_file(only_session(core), "raw") is None          # session_video = none


def test_recording_off_records_nothing(tmp_path):
    core = make_core(tmp_path, FakePilot(), session_record=False)
    core.line_ready = True
    core.set_autopilot(True)
    run(core, 0.5)
    core.set_autopilot(False)
    assert not os.path.exists(core.sessions.root) or not os.listdir(core.sessions.root)
    assert core.snapshot()["session"]["on"] is False


def test_snapshot_reports_the_session_and_stays_json(tmp_path):
    core = make_core(tmp_path, FakePilot(run_s=30))
    core.line_ready = True
    core.set_autopilot(True)
    run(core, 0.3)
    assert json.loads(json.dumps(core.snapshot()["session"]))["active"]["name"]
    # the console's stream converts numpy values that other modules may put in the snapshot (here: the plan)
    import server
    assert json.loads(server._dumps(core.snapshot()))["plan"]["np_value"] == 1.5
    core.set_autopilot(False)
    assert core.sessions.flush(10)


# -- never blocking --------------------------------------------------------------------------------------
def test_slow_writer_drops_frames_instead_of_blocking(tmp_path, monkeypatch):
    core = make_core(tmp_path, FakePilot(run_s=30), session_preroll_s=0)
    rec = core.sessions
    slow = rec._write_frame

    def very_slow(*a, **k):
        time.sleep(0.15)            # an SD card that stalls
        return slow(*a, **k)

    monkeypatch.setattr(rec, "_write_frame", very_slow)
    core.line_ready = True
    core.set_autopilot(True)
    t0, worst = time.time(), 0.0
    for i in range(60):
        now = t0 + i * 0.1
        res = TrackResult(ts=now, frame_id=i, found=True, conf=0.9)
        a = time.perf_counter()
        rec.on_frame(frame(i), res, now)
        rec.on_tick(now)
        worst = max(worst, time.perf_counter() - a)
    st = rec.status()["active"]
    assert st["dropped"] > 20                 # most frames were dropped ...
    assert worst < 0.02                       # ... and the callers never waited for the disk
    core.set_autopilot(False)
    assert rec.flush(20)
    summary = json.load(open(os.path.join(only_session(core), "summary.json")))
    assert summary["frames_dropped"] == st["dropped"] and summary["frames_written"] > 0


def test_low_disk_stops_the_videos_but_keeps_the_data(tmp_path, monkeypatch):
    monkeypatch.setattr(session_log, "free_mb", lambda path: 120.0)
    core = make_core(tmp_path, FakePilot(run_s=30), session_min_free_mb=300, session_preroll_s=0)
    core.line_ready = True
    core.set_autopilot(True)
    run(core, 1.0)
    core.set_autopilot(False)
    assert core.sessions.flush(10)
    folder = only_session(core)
    summary = json.load(open(os.path.join(folder, "summary.json")))
    assert "free" in summary["video_note"]
    assert session_log.video_file(folder, "raw") is None
    assert len(read_jsonl(os.path.join(folder, "telemetry.jsonl"))) > 10
    assert any(e["kind"] == "disk" for e in read_jsonl(os.path.join(folder, "events.jsonl")))


def test_almost_full_card_stops_everything(tmp_path, monkeypatch):
    monkeypatch.setattr(session_log, "free_mb", lambda path: 20.0)
    core = make_core(tmp_path, FakePilot(run_s=30), session_preroll_s=0)
    core.line_ready = True
    core.set_autopilot(True)
    run(core, 0.5)
    core.set_autopilot(False)
    assert core.sessions.flush(10)
    folder = only_session(core)
    assert read_jsonl(os.path.join(folder, "telemetry.jsonl")) == []
    assert "stopped" in json.load(open(os.path.join(folder, "summary.json")))["note"]


def test_only_the_newest_sessions_are_kept(tmp_path):
    core = make_core(tmp_path, FakePilot(run_s=30), session_keep=3, session_video="none", session_preroll_s=0)
    root = core.sessions.root
    for i in range(5):
        os.makedirs(os.path.join(root, f"2020010{i}-120000_old_s50"))
    os.makedirs(os.path.join(root, "not-a-session"))          # foreign folders are never touched
    core.line_ready = True
    core.set_autopilot(True)
    run(core, 0.3)
    core.set_autopilot(False)
    assert core.sessions.flush(10)
    left = sorted(os.listdir(root))
    assert "not-a-session" in left
    sessions = [n for n in left if session_log.NAME_RE.match(n)]
    assert len(sessions) == 3
    assert sessions[:2] == ["20200103-120000_old_s50", "20200104-120000_old_s50"]


def test_session_names_are_safe():
    root = "/tmp"
    for bad in ("..", "../etc", "a/b", "20260101-120000/../../x", "", "x" * 300, "20260101-120000_a b"):
        assert session_log.session_dir(root, bad) is None


# -- server endpoints ------------------------------------------------------------------------------------
@pytest.fixture
def client(tmp_path):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    import server
    core = make_core(tmp_path, FakePilot(run_s=0.5, final="end"), session_preroll_s=0)
    core.line_ready = True
    core.set_autopilot(True)
    run(core, 1.0)
    assert core.sessions.flush(15)
    old = server.core
    server.core = core
    try:
        yield TestClient(server.app), core
    finally:
        server.core = old


def test_server_lists_downloads_and_deletes_sessions(client):
    c, core = client
    data = c.get("/api/sessions").json()
    assert len(data["sessions"]) == 1
    s = data["sessions"][0]
    assert s["end_reason"] == "end_of_line" and s["duration_s"] > 0 and not s["active"]
    name = s["name"]

    r = c.get(f"/api/sessions/{name}/download")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    assert zf.testzip() is None
    assert f"{name}/summary.json" in zf.namelist() and f"{name}/overlay.avi" in zf.namelist()
    assert json.loads(zf.read(f"{name}/summary.json"))["name"] == name

    r = c.get("/api/sessions/download-all?n=5")
    assert r.status_code == 200 and zipfile.ZipFile(io.BytesIO(r.content)).testzip() is None

    assert c.get("/api/sessions/..%2F..%2Fetc/download").status_code == 404
    assert c.get("/api/sessions/nope/download").status_code == 404
    assert c.delete("/api/sessions/nope").status_code == 404
    assert c.delete(f"/api/sessions/{name}").status_code == 200
    assert c.get("/api/sessions").json()["sessions"] == []
    assert c.get("/api/sessions/download-all").status_code == 404


def test_server_refuses_to_touch_the_session_being_recorded(client):
    c, core = client
    core.pilot = FakePilot(run_s=30)
    core.line_ready = True
    core.set_autopilot(True)
    run(core, 0.3)
    name = core.sessions.status()["active"]["name"]
    for _ in range(100):                    # the writer creates the folder in the background
        if os.path.isdir(os.path.join(core.sessions.root, name)):
            break
        time.sleep(0.02)
    assert c.get(f"/api/sessions/{name}/download").status_code == 409
    assert c.delete(f"/api/sessions/{name}").status_code == 409
    listed = {s["name"]: s for s in c.get("/api/sessions").json()["sessions"]}
    assert listed[name]["active"]
    core.set_autopilot(False)
    assert core.sessions.flush(10)


def test_zip_stream_is_valid_with_big_files(tmp_path):
    folder = tmp_path / "20260101-120000_x_s1"
    folder.mkdir()
    (folder / "raw.mp4").write_bytes(os.urandom(700_000))
    (folder / "telemetry.jsonl").write_text('{"t": 0}\n' * 50_000)
    chunks = list(session_log.iter_zip([str(folder)], chunk=64 * 1024))
    assert len(chunks) > 5 and max(len(c) for c in chunks) < 400_000      # streamed in pieces
    zf = zipfile.ZipFile(io.BytesIO(b"".join(chunks)))
    assert zf.testzip() is None
    assert zf.read("20260101-120000_x_s1/raw.mp4") == (folder / "raw.mp4").read_bytes()


# -- report tool -----------------------------------------------------------------------------------------
def test_report_from_a_folder_and_from_a_zip(tmp_path):
    from tools import session_report
    core = make_core(tmp_path, FakePilot(run_s=1.0, final="lost"), session_preroll_s=0.5)
    run(core, 0.6, time.time() - 0.62)
    core.line_ready = True
    core.set_autopilot(True)
    run(core, 1.5)
    assert core.sessions.flush(15)
    folder = only_session(core)

    out = session_report.build(folder, use_svg=True)
    assert out == [os.path.join(folder, "report.html")]
    page = open(out[0], encoding="utf-8").read()
    assert "<svg" in page and "line lost" in page and "data:image/jpeg" in page      # plots, ending, pictures

    copy = os.path.join(tmp_path, "20990101-000000_copy_s1")
    shutil.copytree(folder, copy)
    zpath = tmp_path / "runs.zip"
    zpath.write_bytes(b"".join(session_log.iter_zip([folder, copy])))     # two runs: an index too
    out = session_report.build(str(zpath), out=str(tmp_path / "rep"))
    assert len(out) == 3 and out[0].endswith("index.html")
    assert os.path.isfile(out[1])
