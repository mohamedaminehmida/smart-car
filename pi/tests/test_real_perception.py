"""[P] round 4: the perception on the REAL car footage of 18 Nov 2026 (tests/data/real), with the car's own saved
settings (geometry wrong by 2-3x, width check on, minimum score 1.5) and the head angles of every frame.

Complements test_real_replay.py ([R]: recall / precision / centre error against the hand labels) with what this
round added: no line on the window reflections and the wall, the floor limit, the evidence and the alternatives,
the blur measure, CPU time. Frame classes are [P]'s coarse labels (tests/real_data.py).

Level when written (all frames): tape detected in 151 / 152 frames where it is clearly in view, 0 / 66 lines on
frames without tape (window reflections of session 2 and 6, the white wall of session 3, bare floor).
Before this round, same settings: 88 / 152 and 1 / 66 (the width check threw the tape away); with the width check
off 150 / 152 and 11 / 66 (reflections followed); simple detector 152 / 152 and 46 / 66.
"""
import time

import numpy as np
import pytest

import real_data as rd

pytestmark = pytest.mark.skipif(not rd.sessions(), reason="real test data not present")


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Every session replayed once through the tape detector with the car's settings."""
    out = {}
    tmp = tmp_path_factory.mktemp("real")
    for folder in rd.sessions():
        rp = rd.Replay(folder)
        per = rp.perception(tmp / (rp.name + ".json"), vision_mode="tape")
        rows = []
        for i in range(len(rp.frames)):
            t0 = time.perf_counter()
            res = rp.step(per, i)
            ms = (time.perf_counter() - t0) * 1000.0
            kind, tags = rd.label_of(rp.name, i)
            rows.append(dict(i=i, kind=kind, tags=tags, found=res.found, reason=res.reason, ev=res.evidence,
                             alts=res.alternatives, limit=res.floor_limit_v, blur=res.blur, ms=ms, conf=res.conf))
        out[rp.name] = rows
    return out


def _all(runs):
    return [dict(r, session=name) for name, rows in runs.items() for r in rows]


def test_the_tape_is_found_with_the_cars_wrong_geometry(runs):
    for name, rows in runs.items():
        tape = [r for r in rows if r["kind"] == "tape"]
        rate = np.mean([r["found"] for r in tape])
        assert rate >= 0.9, (name, rate, [(r["i"], r["reason"]) for r in tape if not r["found"]])
    tape = [r for r in _all(runs) if r["kind"] == "tape"]
    assert np.mean([r["found"] for r in tape]) >= 0.96


def test_no_line_on_reflections_walls_and_bare_floor(runs):
    none = [r for r in _all(runs) if r["kind"] == "none"]
    false = [(r["session"], r["i"]) for r in none if r["found"]]
    assert len(none) >= 60 and len(false) <= 1, false
    special = [r for r in none if r["tags"]]                      # window reflections, the white wall
    assert len(special) >= 30 and not any(r["found"] for r in special)


def test_width_is_reported_not_vetoed(runs):
    """The saved geometry makes the 5 cm tape 12-25 cm wide: followed all the same, with the evidence."""
    rows = [r for r in _all(runs) if r["kind"] == "tape" and r["found"] and r["i"] < 15]     # car standing
    wrong = [r for r in rows if r["ev"].get("width_ok") is False]
    assert len(wrong) >= 30
    assert all(0.08 < r["ev"]["width_m"] < 0.40 for r in wrong)
    assert all(r["conf"] <= 0.8 for r in wrong)
    for key in ("ground_motion", "above_floor_edge", "top_start", "width_ok", "blur"):
        assert all(key in r["ev"] for r in rows), key


def test_floor_limit_follows_the_wall_and_leaves_the_floor_alone(runs):
    wall = runs["20261118-104355_hybrid_s90"]
    lim = {r["i"]: r["limit"] for r in wall}
    assert all(lim[i] is not None and lim[i] < 40 for i in range(0, 20))          # tape frames: whole picture is floor
    assert 100 < lim[38] < 190 and 140 < lim[40] < 240                              # the wall comes down the picture
    assert lim[36] < lim[38] <= lim[40] + 5
    # everywhere else nothing is cut off the floor: never below the top fifth of the picture
    for name, rows in runs.items():
        if name == "20261118-104355_hybrid_s90":
            continue
        assert max(r["limit"] for r in rows) < 0.2 * 480, name


def test_reflections_are_offered_as_alternatives_not_followed(runs):
    refl = [r for r in _all(runs) if "reflection" in r["tags"]]
    with_alt = [r for r in refl if r["alts"]]
    assert len(with_alt) >= 5
    for r in with_alt:
        for alt in r["alts"]:
            assert set(alt) >= {"path_m", "score", "p_tape", "why"} and len(alt["path_m"]) >= 2
        assert len(r["alts"]) <= 3
        assert r["alts"] == sorted(r["alts"], key=lambda a: -a["score"]) or r["alts"][0]["why"].startswith("starts")


def test_blur_is_low_standing_and_high_at_speed(runs):
    for name, rows in runs.items():
        still = [r["blur"] for r in rows if 2 <= r["i"] <= 12 and name != "20261118-104425_hybrid_s90"]
        if still:
            assert np.median(still) < 0.15, name
    moving = [r["blur"] for name in ("20261118-104439_hybrid_s90", "20261118-104454_hybrid_s90")
              for r in runs[name] if 21 <= r["i"] <= 26]
    assert np.median(moving) > 0.3


def test_screenshots_floor_limit_never_cuts_the_floor():
    """The older screenshots (another camera, horizon in view, cluttered room): the limit found in the picture
    alone must stay on the safe side - above the floor area where the tape lies."""
    from car.floor_model import FloorModel
    shots = rd.screenshots()
    assert len(shots) == 14
    for name, img in shots:
        v, slope, q, open_frac, _ = FloorModel.image_boundary(img)
        assert v is None or v < 0.45, (name, v)


def test_cpu_budget(runs):
    ms = np.array([r["ms"] for r in _all(runs)])
    print(f"perception + odometry per real frame: mean {ms.mean():.1f} ms, p95 {np.percentile(ms, 95):.1f} ms")
    assert np.median(ms) < 45.0       # measured alone: mean ~22 ms, p95 ~33 ms (dev container; the Pi is ~3x slower)
