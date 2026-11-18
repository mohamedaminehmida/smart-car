"""Richer session recording ([R], round 4): detector.jsonl, system.jsonl, loop timing, config diff, calibration,
crash safety (the empty session of 17 Nov) and the report sections that show them."""
import json
import os
import subprocess
import sys
import textwrap
import time

import cv2
import numpy as np

from car import session_log
from car.perception import Perception
from tests.test_sessions import FakePilot, frame, make_core, only_session, read_jsonl, run

PI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL = os.path.join(PI, "tests", "data", "real", "sessions", "20261118-104355_hybrid_s90")


def real_frame(k=5):
    cap = cv2.VideoCapture(os.path.join(REAL, "raw.mp4"))
    img = None
    for _ in range(k + 1):
        ok, img = cap.read()
    cap.release()
    return img


def tape_result(cfg, img):
    cfg.set("vision_mode", "tape")
    cfg.set("check_tape_width", False)
    per = Perception(cfg)
    return per.process(img, time.time(), 7)


def test_detector_row_has_candidates_pose_line_and_camera_metadata(tmp_path):
    core = make_core(tmp_path)
    img = real_frame()
    res = tape_result(core.cfg, img)
    assert res.found
    res.evidence = {"ground_motion": 0.8, "above_floor_edge": False, "width_ok": None}    # round-4 contract fields
    res.alternatives = [{"path_m": [(0.1, 0.2), (0.15, 0.5)], "score": 0.4, "p_tape": 0.3, "why": "reflection?"}]
    res.floor_limit_v = 42.0
    row = session_log.detector_row(res, 1.25, 30.0, 12.0, {"exposure_us": 9000, "again": 2.5}, (640, 480))
    assert row["found"] and row["t"] == 1.25 and row["ms"] == 30.0 and row["cam"]["exposure_us"] == 9000
    assert len(row["pose"]) == 2 and len(row["line"]) >= 2 and row["cands"] and "sharp" in row["cands"][0]["f"]
    assert row["alts"][0]["why"] == "reflection?" and row["ev"]["ground_motion"] == 0.8 and row["floor_v"] == 42.0
    assert len(json.dumps(row)) < 2500                       # compact
    t0 = time.perf_counter()
    for _ in range(200):
        session_log.detector_row(res, 1.0, 1.0, 1.0, None, (640, 480))
    assert (time.perf_counter() - t0) / 200 < 0.002          # cheap enough for the vision thread


def test_detector_row_never_raises():
    class Weird:
        frame_id = "x"
    row = session_log.detector_row(Weird(), 0.5)
    assert "error" in row and row["t"] == 0.5


def test_session_has_detector_system_loop_config_diff_and_calibration(tmp_path):
    core = make_core(tmp_path, FakePilot(run_s=1.2, final="end"), session_preroll_s=0.5, auto_speed=42)
    core.camera.frame_meta = lambda fid: {"exposure_us": 8000 + fid, "lux": 300}
    run(core, 0.5, time.time() - 0.52)
    core.line_ready = True
    core.set_autopilot(True)
    run(core, 2.0, time.time())
    assert core.sessions.flush(15)
    folder = only_session(core)
    det = read_jsonl(os.path.join(folder, "detector.jsonl"))
    assert len(det) > 30 and any(r["t"] < 0 for r in det)                 # every frame, pre-roll included
    assert det[-1]["cam"]["lux"] == 300 and "ms" in det[-1] and "pose" in det[-1]
    tel = read_jsonl(os.path.join(folder, "telemetry.jsonl"))
    assert all("loop" in r for r in tel) and tel[-1]["loop"]["n"] >= 1
    assert read_jsonl(os.path.join(folder, "system.jsonl"))
    meta = json.load(open(os.path.join(folder, "meta.json")))
    assert meta["state"] == "finished" and meta["format"] == 2
    assert meta["config_diff"]["auto_speed"][1] == 42
    assert "cam_pitch_deg" in meta["calibration"] and "steps_missing" in meta["calibration"]
    assert meta["video_format"]["ext"] == ".avi"
    summary = json.load(open(os.path.join(folder, "summary.json")))
    assert summary["detector_rows"] == len(det) and summary["detector_dropped"] == 0
    assert "loop_dt_ms_max" in summary["health"]


def test_detector_log_can_be_switched_off(tmp_path):
    core = make_core(tmp_path, FakePilot(run_s=0.5), session_detector_log=False, session_preroll_s=0)
    core.line_ready = True
    core.set_autopilot(True)
    run(core, 1.0)
    assert core.sessions.flush(15)
    assert not os.path.exists(os.path.join(only_session(core), "detector.jsonl"))


CRASH = textwrap.dedent("""
    import os, sys, time
    sys.path.insert(0, {pi!r})
    from tests.test_sessions import FakePilot, frame, make_core
    from car.tracker import TrackResult
    import pathlib
    import cv2
    import numpy as np
    rng = np.random.default_rng(1)
    core = make_core(pathlib.Path({tmp!r}), FakePilot(run_s=60), session_preroll_s=0)
    core.line_ready = True
    core.set_autopilot(True)
    t_end = time.time() + 1.6
    i = 0
    while time.time() < t_end:              # real time: the writer thread works meanwhile
        now = time.time()
        if i % 2 == 0:
            res = TrackResult(ts=now, frame_id=i, found=True, conf=0.9, err=0.1, reason="ok")
            core.vision.result = res
            img = frame(i)          # + sensor noise, as a real camera (a flat picture compresses to nothing and
            img = cv2.add(img, rng.integers(0, 40, img.shape, dtype=np.uint8))   # would stay in the encoder buffer)
            core.sessions.on_frame(img, res, now)
        core._tick(now, 0.02)
        i += 1
        time.sleep(0.02)
    os._exit(9)                             # killed while recording: no close, no summary
""")


def test_killed_recording_keeps_valid_files_and_is_recovered(tmp_path):
    """The 17 Nov 17:46 case: the program dies while recording. Before: every file 0 bytes but meta.json, the
    .mp4 unreadable. Now: telemetry / events / detector lines up to the kill, a readable video, and the next start
    marks the session unfinished with a summary."""
    code = CRASH.format(pi=PI, tmp=str(tmp_path))
    p = subprocess.run([sys.executable, "-c", code], cwd=PI, capture_output=True, text=True, timeout=120)
    assert p.returncode == 9, p.stderr[-2000:]
    root = str(tmp_path / "sessions")
    (name,) = os.listdir(root)
    folder = os.path.join(root, name)
    assert json.load(open(os.path.join(folder, "meta.json")))["state"] == "recording"
    assert not os.path.exists(os.path.join(folder, "summary.json"))
    tel = read_jsonl(os.path.join(folder, "telemetry.jsonl"))
    assert len(tel) >= 15 and tel[-1]["t"] > 0.8                       # flushed while recording
    assert len(read_jsonl(os.path.join(folder, "detector.jsonl"))) >= 15
    assert read_jsonl(os.path.join(folder, "events.jsonl"))[0]["kind"] == "session"
    cap = cv2.VideoCapture(os.path.join(folder, "raw.avi"))
    n = 0
    while cap.read()[0]:
        n += 1
    assert n >= 5          # readable up to the kill (minus the encoder's last ~32 kB: ~2 frames of a real camera)
    assert session_log.describe(root, name)["end_reason"] == "unfinished"

    # the next run of the program: its writer finds the unfinished session and gives it a summary
    core = make_core(tmp_path, FakePilot(run_s=0.3), session_preroll_s=0, session_video="none")
    core.line_ready = True
    core.set_autopilot(True)
    run(core, 0.6)
    assert core.sessions.flush(15)
    summary = json.load(open(os.path.join(folder, "summary.json")))
    assert summary["end_reason"] == "unfinished" and summary["telemetry_rows"] >= 15
    assert summary["video_frames_readable"]["raw"] == n
    assert json.load(open(os.path.join(folder, "meta.json")))["state"] == "unfinished"


def test_empty_folder_like_17_nov_is_recovered(tmp_path):
    root = tmp_path / "sessions"
    folder = root / "20261117-174600_pursuit_s50"
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps({"name": folder.name, "start": "2026-11-17T17:46:00", "fps": 10}))
    for fn in ("telemetry.jsonl", "events.jsonl", "raw.mp4", "overlay.mp4"):
        (folder / fn).write_bytes(b"")
    assert session_log.recover_unfinished(str(root)) == [folder.name]
    summary = json.load(open(folder / "summary.json"))
    assert summary["end_reason"] == "unfinished" and "nothing was saved" in summary["note"]
    assert summary["video_frames_readable"]["raw"] == 0
    assert session_log.recover_unfinished(str(root)) == []                 # only once


def test_report_shows_detector_health_calibration_and_replay(tmp_path):
    from tools import session_report
    core = make_core(tmp_path, FakePilot(run_s=1.0, final="lost"), session_preroll_s=0.3)
    run(core, 0.3, time.time() - 0.32)
    core.line_ready = True
    core.set_autopilot(True)
    run(core, 1.5)
    assert core.sessions.flush(15)
    folder = only_session(core)
    with open(os.path.join(folder, "replay_tape.mp4"), "wb") as f:      # a replay made earlier is linked
        f.write(b"x")
    page = open(session_report.build(folder, use_svg=True)[0], encoding="utf-8").read()
    for text in ("What the detector saw", "Vision time per frame", "Control loop", "Camera calibration and software",
                 "tools/replay.py", "replay_tape.mp4", "data:image/jpeg", "The detector at the key moments"):
        assert text in page, text


def test_camera_metadata_is_kept_per_frame():
    from car.camera import CameraSource, frame_metadata
    from car.config import Config
    md = frame_metadata({"ExposureTime": 12000, "AnalogueGain": 3.21, "Lux": 410.4, "SensorTimestamp": 1, "Foo": "x"})
    assert md == {"exposure_us": 12000, "again": 3.21, "lux": 410}
    assert frame_metadata(None) is None
    cam = CameraSource(Config("/nonexistent.json"), "synthetic")
    cam._publish(np.zeros((48, 64, 3), np.uint8), md)
    cam._publish(np.zeros((48, 64, 3), np.uint8), None)
    assert cam.frame_meta(1) == md and cam.frame_meta(2) is None


def test_replay_reads_a_new_format_session(tmp_path):
    """tools/replay.py on a session written by this recorder (AVI video, detector.jsonl): no labels needed."""
    sys.path.insert(0, os.path.join(PI, "tools"))
    import replay
    core = make_core(tmp_path, FakePilot(run_s=1.0, final="end"), session_preroll_s=0)
    core.line_ready = True
    core.set_autopilot(True)
    run(core, 1.5)
    assert core.sessions.flush(15)
    folder = only_session(core)
    video = str(tmp_path / "replay.mp4")
    summ, rows, extra = replay.run_session(folder, "simple", {}, {"sessions": {}}, video=video, pilot="pursuit")
    assert summ["frames"] >= 8 and rows[0]["det"]["found"]
    assert os.path.getsize(video) > 1000 and extra["open_loop"]
