import numpy as np

import sim_world as W
from car.config import Config
from car.perception import Perception


def _render(tmp_path, marks, show_rings=False, tilt=20.0):
    cfg = Config(str(tmp_path / "c.json"))
    cfg.set("vision_mode", "birdseye")
    cfg.set("show_rings", show_rings)
    cfg.set("cam_pitch_deg", tilt)
    p = Perception(cfg)
    p.marks = marks
    frame = W.render(W.straight(), (0.0, 0.0, 0.0), False, np.random.default_rng(0))
    res = p.process(frame, 0.0, 0)
    return frame, p.render("raw", frame, res)


def test_d1_d2_lines_are_drawn_even_with_the_grid_off(tmp_path):
    frame, shown = _render(tmp_path, [0.30, 0.60])
    assert (shown != frame).any()                          # the orange lines are on the picture
    assert shown[..., 2].max() > 200                       # orange = strong red channel


def test_no_marks_and_no_grid_leaves_the_picture_alone(tmp_path):
    frame, shown = _render(tmp_path, [])
    assert (shown == frame).all()


def test_a_line_outside_the_picture_is_reported_with_text_instead(tmp_path):
    frame, shown = _render(tmp_path, [1.40], tilt=45.0)    # far beyond what a steep camera sees
    assert (shown != frame).any()                          # the "is above the picture" note
