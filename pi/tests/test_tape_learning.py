"""The trainable tape recogniser: features, labelling tool, training, colour memory (car/tape_model.py, tools/)."""
import os
import sys

import cv2
import numpy as np
import pytest

import sim_world as W
from car.config import Config
from car.perception import Perception
from car.tape_model import MODEL_FEATURES, TapeClassifier, TapeColourMemory, train_logistic

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import tape_label as TL  # noqa: E402
import tape_train as TT  # noqa: E402


def _truth_labeller(truths):
    """Plays the user of tools/tape_label.py: the candidate covered by the real tape is the tape."""
    def decide(frame, res, groups, cands, choice, idx, n_rows):
        m = res.debug["m"]
        small = cv2.resize(truths[idx].astype(np.uint8), (m.mask.shape[1], m.mask.shape[0]),
                           interpolation=cv2.INTER_NEAREST) > 0
        cover = [float(small[cands[g[0]].pix].mean()) for g in groups]
        best = int(np.argmax(cover)) if cover else -1
        return ("tape", best) if best >= 0 and cover[best] > 0.7 else ("none",)
    return decide


def _rows(tmp_path, seed, n):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        img, truth = W.distractor_scene(i, rng)
        cfg = Config(str(tmp_path / "c.json"))
        cfg.set("vision_mode", "tape")
        cfg.set("tape_learned", False)
        rows += TL.collect([(i, img)], Perception(cfg), _truth_labeller({i: truth}), every=1, source=f"sim{seed}")
    return rows


def _arrays(rows):
    X = np.array([[r[f] for f in MODEL_FEATURES] for r in rows])
    y = np.array([r["label"] for r in rows])
    score = np.array([r["score"] for r in rows])
    frame = np.array([f'{r["source"]}:{r["frame"]}' for r in rows])
    return X, y, score, frame


def test_every_candidate_has_all_the_model_features(tmp_path):
    img, _ = W.distractor_scene(0, np.random.default_rng(0))
    cfg = Config(str(tmp_path / "c.json"))
    res = Perception(cfg).process(img, 0.0, 0)
    cands = res.debug["m"].candidates
    assert cands
    for k in cands:
        assert all(f in k.feats for f in MODEL_FEATURES)


def test_logistic_regression_learns_a_separable_rule():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (2 * X[:, 0] - X[:, 2] > 0.3).astype(int)
    mean, std, w, b = train_logistic(X, y, l2=0.1)
    pred = ((X - mean) / std @ w + b > 0).astype(int)
    assert (pred == y).mean() > 0.97
    assert w[0] > 0 > w[2] and abs(w[1]) < 0.5 * abs(w[0])


def test_model_round_trips_through_json(tmp_path):
    m = TapeClassifier(MODEL_FEATURES, np.zeros(len(MODEL_FEATURES)), np.ones(len(MODEL_FEATURES)),
                       np.linspace(-1, 1, len(MODEL_FEATURES)), 0.3, {"note": "x"})
    m.save(str(tmp_path / "m.json"))
    m2 = TapeClassifier.load(str(tmp_path / "m.json"))
    feats = {f: 0.5 for f in MODEL_FEATURES}
    assert m2.proba(feats) == pytest.approx(m.proba(feats))
    assert TapeClassifier.load(str(tmp_path / "missing.json")) is None


def test_duplicate_candidates_are_one_choice_and_get_the_same_label(tmp_path):
    img = W.render(W.straight(), (0.0, 0.0, 0.0), False, np.random.default_rng(0))
    cfg = Config(str(tmp_path / "c.json"))
    res = Perception(cfg).process(img, 0.0, 0)
    m = res.debug["m"]
    groups, masks = TL.candidate_groups(m.candidates, m.mask.shape)
    assert len(groups) < len(m.candidates)               # the detector keeps a blob and its trimmed copy
    rows = TL.rows_for("t", 0, m.candidates, groups, masks, 0)
    assert sum(r["label"] for r in rows) == len(groups[0])


def test_training_beats_the_hand_made_score_on_new_scenes(tmp_path):
    """Our tape + a whiter, thinner line + shoe soles: the hand-made score often follows the other line.
    Trained on some scenes, tested on others it never saw."""
    train, test = _rows(tmp_path, 1, 60), _rows(tmp_path, 2, 32)
    Xtr, ytr, _, _ = _arrays(train)
    assert 15 <= ytr.sum() < len(ytr)
    mean, std, w, b = train_logistic(Xtr, ytr)
    Xte, yte, score, frame = _arrays(test)
    model_acc, n = TT.frame_accuracy(frame, yte, (Xte - mean) / std @ w + b, 0.0)
    hand_acc, _ = TT.frame_accuracy(frame, yte, score, 0.9)
    assert n >= 25
    assert model_acc >= 0.85 and model_acc >= hand_acc + 0.15


def test_the_trained_model_is_used_by_the_car(tmp_path):
    train = _rows(tmp_path, 1, 40)
    X, y, _, _ = _arrays(train)
    mean, std, w, b = train_logistic(X, y)
    path = str(tmp_path / "tape_model.json")
    TapeClassifier(MODEL_FEATURES, mean, std, w, b).save(path)
    cfg = Config(str(tmp_path / "c.json"))
    p = Perception(cfg)
    p.tape_model_path = path
    img, _ = W.distractor_scene(0, np.random.default_rng(5))
    res = p.process(img, 0.0, 0)
    assert all("p_tape" in k.feats for k in res.debug["m"].candidates)
    cfg.set("tape_learned", False)                       # switched off in the console: hand-made score again
    res = p.process(img, 0.1, 1)
    assert all("p_tape" not in k.feats for k in res.debug["m"].candidates)


# ---- the colour memory (learned while driving) ------------------------------------------------------
def test_colour_memory_follows_small_changes_and_flags_other_colours():
    mem = TapeColourMemory()
    tape = {"da": 2.0, "db": 9.0, "rel_light": 0.9}
    for _ in range(30):
        mem.update(tape)
    assert mem.ready
    assert mem.distance(tape) < 0.5
    assert mem.distance({"da": 3.0, "db": 7.0, "rel_light": 0.8}) < 1.5      # another roll, a bit greyer
    assert mem.distance({"da": -2.0, "db": -14.0, "rel_light": 1.4}) > 3.0   # a bluish-white line
    for _ in range(100):                                                    # the tape slowly gets dirtier ...
        mem.update({"da": 2.0, "db": 6.0, "rel_light": 0.7})
    assert mem.distance({"da": 2.0, "db": 6.0, "rel_light": 0.7}) < 0.5      # ... and the memory follows


def test_colour_memory_is_learned_from_clear_detections_only(tmp_path):
    cfg = Config(str(tmp_path / "c.json"))
    p = Perception(cfg)
    rng = np.random.default_rng(0)
    for i in range(20):
        p.process(W.render(W.straight(), (0.0, 0.01 * i, 0.0), False, rng, colour=W.BEIGE), 0.05 * i, i)
    mem = p._tape.colour
    assert mem.ready
    p.relearn_tape_colour()                              # the console's "Learn tape" button
    assert not mem.ready and mem.n == 0
