import cv2
import numpy as np

from car.config import Config
from car.tracker import LineTracker, render_overlay, render_pipeline


def make_cfg(tmp_path):
    return Config(str(tmp_path / "cfg.json"))


def floor():
    img = np.full((480, 640, 3), (60, 64, 68), np.uint8)
    return img


def draw_line(img, x_bottom, x_top, width=34):
    cv2.line(img, (x_bottom, 479), (x_top, 0), (235, 235, 235), width, cv2.LINE_AA)
    return img


def test_centered_line_has_no_error(tmp_path):
    res = LineTracker().process(draw_line(floor(), 320, 320), make_cfg(tmp_path))
    assert res.found
    assert abs(res.err) < 0.03
    assert abs(res.heading_deg) < 3


def test_line_on_the_right_gives_positive_error(tmp_path):
    res = LineTracker().process(draw_line(floor(), 460, 460), make_cfg(tmp_path))
    assert res.found and res.err > 0.3


def test_line_on_the_left_gives_negative_error(tmp_path):
    res = LineTracker().process(draw_line(floor(), 180, 180), make_cfg(tmp_path))
    assert res.found and res.err < -0.3


def test_line_leaning_right_has_positive_heading(tmp_path):
    res = LineTracker().process(draw_line(floor(), 320, 520), make_cfg(tmp_path))
    assert res.found and res.heading_deg > 10
    assert res.err_far > res.err_near


def test_empty_floor_is_not_a_line(tmp_path):
    res = LineTracker().process(floor(), make_cfg(tmp_path))
    assert not res.found


def test_coloured_object_is_rejected(tmp_path):
    img = floor()
    cv2.line(img, (320, 479), (320, 0), (0, 230, 255), 34)  # bright yellow
    res = LineTracker().process(img, make_cfg(tmp_path))
    assert not res.found


def test_keeps_the_line_it_was_following(tmp_path):
    tracker, cfg = LineTracker(), make_cfg(tmp_path)
    img = draw_line(floor(), 200, 200, 30)
    cv2.line(img, (560, 479), (560, 100), (235, 235, 235), 44)  # a bigger distraction
    tracker.process(draw_line(floor(), 200, 200, 30), cfg, ts=1.0)
    res = tracker.process(img, cfg, ts=1.05)
    assert res.found and res.err_near < 0


def glare_scene():
    """Dark shiny floor: grey tape under the car, bright reflections on the right and far field."""
    img = np.full((480, 640, 3), (55, 58, 60), np.uint8)
    cv2.rectangle(img, (360, 0), (639, 330), (245, 245, 245), -1)   # reflection touching the tape
    cv2.rectangle(img, (0, 0), (639, 60), (235, 235, 235), -1)      # far field
    cv2.line(img, (300, 479), (320, 100), (185, 185, 185), 110)     # the tape
    return img


def test_glare_defeats_the_default_threshold(tmp_path):
    res = LineTracker().process(glare_scene(), make_cfg(tmp_path))
    assert not res.found or abs(res.err) > 0.5  # confused by the reflections


def test_learned_tape_levels_ignore_glare(tmp_path):
    cfg, tracker = make_cfg(tmp_path), LineTracker()
    first = tracker.process(glare_scene(), cfg)
    lo, hi, med = LineTracker.suggest_levels(first.debug["blur"])
    assert lo < med < hi < 235
    cfg.set("thr_mode", "manual")
    cfg.set("thr_value", lo)
    cfg.set("thr_max", hi)
    res = LineTracker().process(glare_scene(), cfg)
    assert res.found
    assert abs(res.err) < 0.2


def test_learning_refuses_when_no_tape_is_under_the_camera(tmp_path):
    res = LineTracker().process(floor(), make_cfg(tmp_path))
    assert LineTracker.suggest_levels(res.debug["blur"]) is None


def test_any_camera_format_becomes_three_channel_bgr():
    from car.camera import to_bgr
    rng = np.random.default_rng(0)
    brightness = rng.integers(0, 255, (480, 640), dtype=np.uint8)
    colour = np.full((480, 640), 128, np.uint8)             # U / V: no colour
    yuyv = np.dstack([brightness, colour])                  # Y U Y V ...
    uyvy = np.dstack([colour, brightness])                  # U Y V Y ...
    for frame in (yuyv, uyvy):                              # either order gives the same grey picture
        grey = to_bgr(frame)
        assert grey.shape == (480, 640, 3)
        assert (grey[..., 0] == brightness).all() and (grey[..., 0] == grey[..., 2]).all()
    assert to_bgr(yuyv, "YUYV").shape == (480, 640, 3)
    assert to_bgr(np.zeros((480, 640, 4), np.uint8)).shape == (480, 640, 3)
    assert to_bgr(np.zeros((480, 640), np.uint8)).shape == (480, 640, 3)
    bgr = np.zeros((480, 640, 3), np.uint8)
    assert to_bgr(bgr) is bgr


def test_views_render(tmp_path):
    cfg = make_cfg(tmp_path)
    img = draw_line(floor(), 330, 380)
    res = LineTracker().process(img, cfg)
    assert render_overlay(img, res).shape == img.shape
    assert render_pipeline(res).shape == (480, 960, 3)
