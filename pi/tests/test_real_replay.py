"""Regression test on the REAL car videos: the detectors are replayed (tools/replay.py) and measured against the
hand labels (tests/data/real/labels.json).

The thresholds are set at the level of the code of 18 Nov 2026 (round 4 start), a little below it so that noise
does not fail the test: they catch regressions. Whoever improves a detector RAISES them (and says so in the
commit). Frames are subsampled (one in 2) to keep the test at a few seconds.

After [P]'s round-4 work (step 2): simple 1.00 / 0.82 / 11 px (18 false lines: reflections, windows);
tape with the session settings 0.97 / 1.00 / 11.5 px, 0 false lines; the same with the width check off.

[P2] The CORRECT geometry is what the car will have once the smart calibration ran. The 18 Nov recordings were
taken in a cropped (zoomed) sensor mode: tools/calib_from_video.py --tape 3 (the team's tape is 3 cm; lens ~8 cm by
ruler, camera ~15 deg down) gives hfov 22 deg, pitch 15.2 deg at tilt 73.3 (pan 87), lens 6.5 cm (8 cm makes the
tape 4.2 cm wide). Before [P2], with it (step 2):
    not trusted (cam_calib_done 0):        recall 0.85  precision 0.99  7.2 px  (curved tape: "starts at the top")
    trusted (calibrated, quality 80):      recall 0.84  precision 0.98  6.5 px  (+ "a 1-2 cm wide band" vetoes)
After [P2] (one-sided perspective cue, width measured across the tape on the floor, width tolerance widened by the
pitch uncertainty at grazing views): 0.99 / 0.98 / 8.6 px, 2 false lines (104439 frames 25-26: the blurred tape
leaving the picture, the trace wanders onto the floor beside it) in both; the session settings 0.99 / 1.00 / 11.5 px,
0 false lines; the session settings with the 3 cm tape (the saved wrong geometry, the tape measures 5-9x its width;
was 0.83 / 0.96) 0.99 / 0.99 / 12.6 px, 1 false line. (An intermediate guess, hfov 52 / pitch 34.3 / lens 5.56 cm,
whose horizon is at the same place: before 0.82 / 0.98, after 1.00 / 1.00 / 7.9 px, 0 false lines.)

Level at the start of round 4 (step 2, all six sessions, 120 judged frames):
    simple:                     recall 0.96  precision 0.77  centre error 9 px   (follows windows / reflections)
    tape, session settings:     recall 0.57  precision 1.00  centre error 18 px  (the width check rejects the tape:
                                                                                    camera geometry wrong by 2-3x)
    tape, check_tape_width off: recall 0.99  precision 0.93  centre error 17 px
"""
import os
import sys

import numpy as np
import pytest

PI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PI, "tools"))

import replay  # noqa: E402

STEP = 2
REAL = os.path.join(PI, "tests", "data", "real")
HAVE_DATA = os.path.isfile(os.path.join(REAL, "labels.json")) and replay.session_folders()
pytestmark = pytest.mark.skipif(not HAVE_DATA, reason="real test data not present")

# [P2] the real car's camera geometry for these recordings (a cropped 22 deg picture) with the team's 3 cm tape,
# inferred from the videos (tools/calib_from_video.py --tape 3)
TRUE_GEOMETRY = dict(tape_width_cm=3.0, cam_hfov_deg=22.0, cam_calib_pan=87.0, cam_calib_tilt=73.3, cam_pitch_deg=15.2,
                     cam_height_cm=6.5)

# minimum quality (raise these when a detector gets better; never lower them without a reason in the commit)
THRESHOLDS = {
    # name: (detector, overrides, min recall_yes, min precision, max median centre error px, max false lines)
    # ([P] round 4 raised them: tape 0.97 / 1.00 / 11.5 px / 0 false lines with the session settings - the width
    #  is evidence now, reflections and walls are vetoed without it; simple: the wall above the floor limit is gone)
    "simple": ("simple", {}, 0.93, 0.75, 14.0, 24),
    "tape_session": ("tape", {}, 0.95, 0.97, 14.0, 1),
    "tape_no_width_check": ("tape", {"check_tape_width": False}, 0.95, 0.97, 14.0, 1),
    "tape_session_3cm": ("tape", {"tape_width_cm": 3.0}, 0.95, 0.95, 15.0, 2),    # [P2] what a car saved before v6 loads
    # [P2] the geometry of the real car (as the smart calibration finds it), not trusted / trusted (calibrated)
    "tape_true_geometry": ("tape", dict(TRUE_GEOMETRY, cam_calib_done=0), 0.95, 0.95, 11.0, 3),
    "tape_calibrated": ("tape", dict(TRUE_GEOMETRY, cam_calibrated=True, cam_calib_done=127, cam_calib_quality=80),
                        0.95, 0.95, 11.0, 3),
}


@pytest.fixture(scope="module")
def labels():
    return replay.load_labels()


@pytest.fixture(scope="module")
def results(labels):
    out = {}
    for name, (det, over, *_rest) in THRESHOLDS.items():
        runs = []
        for folder in replay.session_folders():
            _, rows, _ = replay.run_session(folder, det, over, labels, step=STEP)
            runs.append(rows)
        out[name] = replay.merge_summaries(runs)
    return out


def test_labels_cover_every_frame(labels):
    for folder in replay.session_folders():
        name = os.path.basename(folder)
        frames = replay.read_video(replay.video_file(folder, "raw"))
        lab = labels["sessions"][name]["frames"]
        assert len(lab) == len(frames) == labels["sessions"][name]["n_frames"]
        for k, entry in lab.items():
            assert entry["tape"] in ("yes", "partly", "no")
            if entry["tape"] == "no":
                assert not entry["center"]
            else:
                assert len(entry["center"]) >= 2, (name, k)
                pts = np.asarray(entry["center"], float)
                assert np.all((pts[:, 0] >= -1) & (pts[:, 0] <= 641) & (pts[:, 1] >= -1) & (pts[:, 1] <= 481))
    assert len(labels["screenshots"]) == 14


def test_judge_on_tape_and_distractors():
    lab = {"tape": "yes", "center": [[300, 470], [320, 300], [360, 150]], "width_px": [None, 120, None],
           "distractors": [{"kind": "reflection", "poly": [[500, 0], [600, 0], [600, 479], [500, 479]]}]}
    on = replay.judge(np.array([[305, 460], [322, 300], [355, 160]]), lab, 640, 480)
    assert on["on_tape"] and on["err_px"] < 8
    off = replay.judge(np.array([[550, 470], [552, 300], [555, 100]]), lab, 640, 480)
    assert not off["on_tape"] and off["false_kind"] == "reflection"
    floor = replay.judge(np.array([[100, 470], [110, 300]]), lab, 640, 480)
    assert floor["false_kind"] == "floor"
    none = replay.judge(np.zeros((0, 2)), {"tape": "no", "center": []}, 640, 480)
    assert not none["found"]
    s = replay.summarize([{"frame": 0, "judge": on, "proc_ms": 1.0}, {"frame": 1, "judge": off, "proc_ms": 1.0}])
    assert s["recall_yes"] == 0.5 and s["precision"] == 0.5 and s["false_by_kind"] == {"reflection": 1}


@pytest.mark.parametrize("name", list(THRESHOLDS))
def test_real_detection_quality(results, name):
    det, over, min_recall, min_prec, max_err, max_false = THRESHOLDS[name]
    s = results[name]
    print(name, s)
    assert s["judged"] >= 100
    assert s["recall_yes"] >= min_recall, f"{name}: recall {s['recall_yes']} < {min_recall}"
    assert s["precision"] >= min_prec, f"{name}: precision {s['precision']} < {min_prec}"
    assert s["err_px_median"] is not None and s["err_px_median"] <= max_err, f"{name}: error {s['err_px_median']} px"
    assert s["false_lines"] <= max_false, f"{name}: {s['false_lines']} false lines {s['false_by_kind']}"


def test_geometry_configurations_mean_what_they_say():
    """[P2] 'tape_calibrated' really is a TRUSTED geometry (strict width check), 'tape_true_geometry' is not."""
    from car.perception import Perception
    base = replay.read_json(os.path.join(replay.session_folders()[0], "meta.json"))["config"]
    trusted = {name: Perception(replay.make_config(base, THRESHOLDS[name][1], "tape")).geometry_trusted()
               for name in ("tape_session", "tape_true_geometry", "tape_calibrated")}
    assert trusted == {"tape_session": False, "tape_true_geometry": False, "tape_calibrated": True}


def test_replay_uses_recorded_head_pose(labels):
    """The pose comes from the telemetry (tilt 73.3 -> pitch 23.3 deg with the session's calibration)."""
    folder = replay.session_folders()[0]
    _, rows, _ = replay.run_session(folder, "tape", {}, labels, step=20)
    assert rows and abs(rows[0]["det"]["cam_pitch"] - 23.3) < 0.2


def test_open_loop_pilot_runs(labels):
    folder = replay.session_folders()[1]
    _, _, extra = replay.run_session(folder, "tape", {"check_tape_width": False}, labels, step=1, pilot="hybrid")
    ol = extra["open_loop"]
    assert len(ol) > 20 and all("error" not in r for r in ol)
    assert extra["open_loop_summary"]["ticks"] == len(ol)
