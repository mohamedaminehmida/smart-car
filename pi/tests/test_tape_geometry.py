"""[P2] The tape detector with the CORRECT (calibrated) camera geometry, and sharp vertices.

* the perspective cue is one-sided: a band that gets thinner far away is floor-like, however much thinner (a bend
  seen edge-on, a geometry off by 10 deg), a band of constant width or wider far away is not;
* the tape width is measured ACROSS the tape on the floor; a band that leaves the picture by its side is never
  "too thin" (only part of it is in view);
* a sharp vertex of a zigzag (120 deg) is traced through when its exit leg is in view, instead of being reported as
  the end of the tape; a real end, and a soft reflection leaving the end of the tape, still end there;
* on the real footage with the geometry the smart calibration finds (trusted), the curved tape and the tape in the
  corner of the picture are followed (they were lost as "a line that starts at the top" / "a 1 cm wide band").
"""
import math
import os

import cv2
import numpy as np
import pytest

import sim_world as W
from car.config import Config
from car.perception import Perception
from car.tape_detector import TapeDetector

TRUSTED = dict(cam_calibrated=True, cam_calib_done=127, cam_calib_quality=80)
# the real car with the team's 3 cm tape, as recorded on 18 Nov (a cropped 22 deg picture; calib_from_video --tape 3)
TRUE_GEOMETRY = dict(tape_width_cm=3.0, cam_hfov_deg=22.0, cam_calib_pan=87.0, cam_calib_tilt=73.3, cam_pitch_deg=15.2,
                     cam_height_cm=6.5)


def _cfg(tmp_path, **over):
    cfg = Config(str(tmp_path / "geo.json"))
    cfg.set("vision_mode", "tape")
    for k, v in over.items():
        cfg.set(k, v)
    return cfg


def _detect(cfg, img, frames=2):
    per = Perception(cfg)
    res = None
    for k in range(frames):                   # (a second frame: the tracking memory of the line is used)
        res = per.process(img, 0.05 * k, k)
    return res


# ---- perspective --------------------------------------------------------------------------------------------------
def test_perspective_cue_is_one_sided():
    p = TapeDetector._perspective
    rexp = 1.3                                  # the correct, steep geometry: the horizon far above the picture
    assert p(1.3, rexp) == pytest.approx(1.0)
    assert p(3.0, rexp) == pytest.approx(1.0)   # a bend seen edge-on far away: much thinner, still floor-like
    assert p(1.0, rexp) == pytest.approx(0.0)   # constant width: no evidence either way
    assert p(0.7, rexp) == pytest.approx(-1.0)  # wider far away: a reflection of a vertical object
    assert p(1.8, 4.0) > 0.9                    # a geometry wrong by 10 deg expects 4x: never asks for more than ~40 %
    assert 0.0 <= p(60.0, rexp) < 0.5           # an absurd taper (a soft comet of light) loses the bonus


# ---- width across the tape -----------------------------------------------------------------------------------------
def _line(x0, z0, heading_deg, length=2.0):
    s = np.arange(0.0, length, 0.01)
    a = math.radians(heading_deg)
    return np.stack([x0 + s * math.sin(a), z0 + s * math.cos(a)], 1)


@pytest.mark.parametrize("path, tape", [(W.straight(3.0), 0.05), (_line(-0.1, 0.0, 30.0), 0.05), (W.s_curve(), 0.05),
                                        (W.straight(3.0), 0.03), (W.s_curve(), 0.03)],
                         ids=["straight", "slanted", "bends", "straight_3cm", "bends_3cm"])
def test_width_is_measured_across_the_tape(tmp_path, path, tape):
    img = W.render(path, (0.0, 0.0, 0.0), False, np.random.default_rng(0), tape=tape)
    res = _detect(_cfg(tmp_path, tape_width_cm=tape * 100, **TRUSTED), img)
    assert res.found and res.evidence["width_ok"] is True
    assert res.evidence["width_m"] == pytest.approx(tape, rel=0.12)       # (horizontal rows: 3.9 - 4.7 cm of 5)


def test_a_band_leaving_the_picture_sideways_is_not_too_thin(tmp_path):
    img = W.render(_line(0.06, 0.10, 70.0), (0.0, 0.0, 0.0), False, np.random.default_rng(0))
    res = _detect(_cfg(tmp_path, **TRUSTED), img)
    assert res.found, res.reason                                            # (was "a 4 cm wide band" at the limit)
    assert res.evidence.get("width_ok") is not False and res.evidence.get("width_partial", True)


# ---- sharp vertices ------------------------------------------------------------------------------------------------
ZIGZAG_120 = ((1.0, 0.0), (0.7, 120.0), (0.8, -60.0))       # the vertex at z = 0.5 m (the path starts at z = -0.5)


@pytest.mark.parametrize("ahead, tape", [(0.6, 0.05), (0.45, 0.05), (0.3, 0.05), (0.45, 0.03)])
def test_a_120_degree_vertex_is_traced_through(tmp_path, ahead, tape):
    path = W.zigzag(ZIGZAG_120)
    img = W.render(path, (0.0, 0.5 - ahead, 0.0), False, np.random.default_rng(0), tape=tape)
    res = _detect(_cfg(tmp_path, tape_width_cm=tape * 100), img)
    p = np.asarray(res.path_m)
    assert res.found and res.end_in_view is False, (ahead, res.end_in_view, p[-3:])
    vertex = int(np.argmax(p[:, 1]))
    assert p[vertex, 1] == pytest.approx(ahead, abs=0.04)                   # up to the vertex ...
    exit_leg = p[vertex + 1:]
    assert len(exit_leg) >= 3 and exit_leg[-1, 0] > 0.1                     # ... and on along the exit leg,
    d = exit_leg[-1] - exit_leg[0]
    heading = math.degrees(math.atan2(d[0], d[1]))
    assert heading == pytest.approx(120.0, abs=15.0)                        # which goes back to the right


def test_a_real_end_and_a_soft_reflection_at_the_end_still_end(tmp_path):
    """The tape ends at z = 0.5 m; a soft glow (a reflection, blurred edges) leaves its end at 120 deg."""
    cfg = _cfg(tmp_path)
    end = W.zigzag(((1.0, 0.0),))
    glow_path = W.zigzag(((1.0, 0.0), (0.5, 120.0)))[100:]
    for soft in (None, 5.0, 9.0):
        img = W.render(end, (0.0, 0.0, 0.0), False, np.random.default_rng(0))
        if soft:
            layer = W.render(glow_path, (0.0, 0.0, 0.0), False, None)
            a = cv2.GaussianBlur((layer.sum(2) > 300).astype(np.float32), (0, 0), soft)[..., None]
            img = (img * (1 - a) + 225.0 * a).astype(np.uint8)
        res = _detect(cfg, img)
        p = np.asarray(res.path_m)
        assert res.found and res.end_in_view is True, (soft, p[-3:])
        assert abs(p[-1, 0]) < 0.04 and p[-1, 1] == pytest.approx(0.5, abs=0.04)


# ---- the real footage, calibrated geometry --------------------------------------------------------------------------
def _real(name):
    import real_data as rd
    hits = [s for s in rd.sessions() if name in s]
    if not hits:
        pytest.skip("real sessions not in this checkout")
    return rd.Replay(hits[0])


@pytest.mark.parametrize("session, frames", [("104325", (0, 10, 19)), ("104425", (0, 1, 2)), ("104454", (21, 22, 23))])
def test_real_tape_is_followed_with_the_calibrated_geometry(tmp_path, session, frames):
    """Before [P2], with the geometry trusted: 104325 0-19 (curved tape, perspective -1) "a line that starts at the
    top of the picture"; 104425 0-2 and 104454 22-23 "a 1-2 cm wide band" (a sliver of the tape, the picture's
    corner). With the 22 deg geometry the 3 cm tape now measures 3-3.5 cm on the curve, up to 5 cm far away on the
    later sessions (a grazing view: the tolerance widens with the pitch uncertainty), never "too thin"."""
    rp = _real(session)
    per = rp.perception(str(tmp_path / "c.json"), vision_mode="tape", **TRUE_GEOMETRY, **TRUSTED)
    assert per.geometry_trusted()
    for i in range(max(frames) + 1):
        res = rp.step(per, i)
        if i in frames:
            assert res.found, (session, i, res.reason)
            w = res.evidence.get("width_m")
            assert w is None or 0.5 < w / 0.03 < 2.2, (session, i, w)    # (within the tolerance)


def test_the_detector_does_not_assume_a_5_cm_tape(tmp_path):
    """The same pictures with a 5 cm tape at 10.8 cm or a 3 cm tape at 6.5 cm (same angles): only the metric scale
    differs, so every decision must be the same (all trace lengths are in tape widths)."""
    rp = _real("104325")
    big = dict(TRUE_GEOMETRY, tape_width_cm=5.0, cam_height_cm=6.5 * 5.0 / 3.0)
    runs = []
    for i, geo in enumerate((TRUE_GEOMETRY, big)):
        per = rp.perception(str(tmp_path / f"s{i}.json"), vision_mode="tape", **geo, **TRUSTED)
        runs.append([rp.step(per, k) for k in range(0, 30)])
    for a, b in zip(*runs):
        assert a.found == b.found and a.end_in_view == b.end_in_view, (a.frame_id, a.reason, b.reason)
        if a.found:
            assert np.allclose(a.points_px, b.points_px, atol=2.0)
            wa, wb = a.evidence.get("width_m"), b.evidence.get("width_m")
            assert (wa is None) == (wb is None) and (wa is None or wa / 0.03 == pytest.approx(wb / 0.05, rel=0.05))


# ---- narrow and wide lenses ----------------------------------------------------------------------------------------
# The 18 Nov recordings are a cropped 22 deg picture looking ~15 deg down from 6.5 cm (the tape fills a third of the
# picture, almost no convergence, the horizon far above); the full-sensor mode gives ~54 deg. Nothing in the
# detector may be tuned to one of them: the same scenes with both, 3 cm tape.
LENSES = {"narrow_22": dict(hfov_deg=22.0, pitch_deg=15.2, height_m=0.065),
          "wide_54": dict(hfov_deg=54.0, pitch_deg=20.0, height_m=0.12)}


def _lens_detect(tmp_path, lens, path, car_z=0.0, tape=0.03, **over):
    import dataclasses
    cam = dataclasses.replace(W.CAMERA, **LENSES[lens])
    with W.using_camera(cam):
        img = W.render(path, (0.0, car_z, 0.0), False, np.random.default_rng(0), tape=tape)
    cfg = _cfg(tmp_path, tape_width_cm=tape * 100, cam_hfov_deg=cam.hfov_deg, cam_pitch_deg=cam.pitch_deg,
               cam_height_cm=cam.height_m * 100, **over)
    return _detect(cfg, img)


@pytest.mark.parametrize("lens", list(LENSES))
def test_straight_tape_with_a_narrow_and_a_wide_lens(tmp_path, lens):
    res = _lens_detect(tmp_path, lens, W.straight(3.0), **TRUSTED)
    assert res.found and res.end_in_view is False, res.reason
    assert res.evidence["width_ok"] is True and res.evidence["width_m"] == pytest.approx(0.03, rel=0.25)
    assert abs(res.offset_m) < 0.01 and abs(res.heading_deg) < 3.0


@pytest.mark.parametrize("lens", list(LENSES))
def test_vertex_with_a_narrow_and_a_wide_lens(tmp_path, lens):
    """The 120 deg vertex 30 cm ahead: never reported as the end of the tape; the trace goes on along the exit leg."""
    res = _lens_detect(tmp_path, lens, W.zigzag(ZIGZAG_120), car_z=0.2)
    p = np.asarray(res.path_m)
    assert res.found and res.end_in_view is False, (lens, p[-3:])
    assert p[-1, 0] > 0.04                                  # on the exit leg, to the right of the arrival leg


@pytest.mark.parametrize("lens, car_z", [("narrow_22", 0.15), ("wide_54", 0.0)])
def test_real_end_with_a_narrow_and_a_wide_lens(tmp_path, lens, car_z):
    res = _lens_detect(tmp_path, lens, W.zigzag(((1.0, 0.0),)), car_z=car_z)      # the tape ends at z = 0.5
    p = np.asarray(res.path_m)
    assert res.found and res.end_in_view is True and p[-1, 1] == pytest.approx(0.5 - car_z, abs=0.04)
