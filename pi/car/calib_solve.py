"""What to solve, in which order, and what the result means: the brain of the smart calibration ([C], round 5).

Why: the round-4 smart calibration fitted the whole head chain in one go and either saved it or said "not saved".
On the real track the tape is 3 cm, wrinkled, short, with glossy reflections beside it; the camera may be cropped
(22 deg) so the head sweep loses the tape; the lens height may be measured to the top of the camera. One failed
condition and the user was left with "quality 34, run again". Now the calibration tries, in order, until one
result passes its checks:

  1. "chain"      the whole head (camera angle, roll, lens height, field of view, servo gains with their signs,
                  straight-ahead pan, lever arms) from many head poses. The field of view starts from the sensor's
                  value (camera.info["hfov_deg"]) when known, with a loose prior: 15 good views overrule it.
  2. "fov_fixed"  fewer unknowns: the field of view FIXED to the sensor's value (a strong prior: the sensor's crop
                  and the lens' focal length give it within about a degree), the lever arms kept, a servo gain only
                  fitted when the head moved along that axis with the tape in view.
  3. "single"     ONE good view: camera angle and lens height (+ straight-ahead pan) from the tape's known width,
                  the field of view from the sensor, or from the ruler height when the sensor is unknown.
  4. "manual"     nothing passes: nothing is saved, and the report gives the numbers measured (per view) and the
                  best guess, so the team can enter values by hand or use the manual steps.
Each level is tried with the STRICT thresholds, then (Param calib_relaxed_retry) once more with RELAXED ones on the
robust band measurement (car/tapecal.py measure_band(robust=True): creases, reflections) - and the report says so.
Views that disagree with the others (a reflection, the end of the tape) are left out (tapecal.solve_chain_robust).

Inputs are checked against each other: the tape's width and a ruler height must agree (H is proportional to W:
one view of a straight tape gives the ratio W / H), and the typical mistakes get their own explanation: the ruler
measured to the TOP of the camera (the lens centre is about 1.2 cm lower on a Camera Module), or a wrong tape width.

Pure module (no car, no threads): the car runs it in a worker thread (car/calibration.py), tools/calib_replay.py
runs it offline on a calibration log.
"""
import math

import numpy as np

from . import tapecal
from .camera_pose import camera_at

# Horizontal field of view of the whole sensor in a 4:3 picture (640 x 480), per camera (car/camera.py SENSORS):
# Camera Module 3 (imx708, 4.74 mm), 2 (imx219), 3 Wide, 1 (ov5647).
SENSOR_FOV = {"cm3": 54.1, "cm2": 62.2, "cm3_wide": 82.7, "cm1": 53.5}
CAMERA_TOP_CM = (0.6, 2.2)   # ruler higher than the tape's height by this much: measured to the top of the camera
STRICT = {"name": "strict", "rms_px": 1.5, "width_dev": 0.08, "quality": 50}
RELAXED = {"name": "relaxed", "rms_px": 2.5, "width_dev": 0.12, "quality": 40}
LEVEL_CAP = {"chain": 100, "fov_fixed": 85, "single": 60, "remount": 100}
LEVEL_WANT = {"chain": 10, "fov_fixed": 6, "single": 1, "remount": 5}
LEVEL_TEXT = {"chain": "the whole head", "fov_fixed": "fewer unknowns (field of view from the sensor, arms kept)",
              "single": "one view (camera angle and lens height only)", "remount": "the camera's mount on the bracket",
              "manual": "nothing could be solved reliably"}
RULER_SIGMA_CM = 0.3
ARM_SIGMA_FEW_CM = 1.0      # "fewer unknowns": the lever arms stay within about this of the configured ones


def _r(x, nd=3):
    try:
        return None if x is None or not math.isfinite(float(x)) else round(float(x), nd)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------------------------------------ priors and inputs
def fov_prior(cfg, info=None):
    """(value_deg, sigma_deg, source text, sensor_deg or None) for the field of view.

    sensor   camera.info["hfov_deg"]: what the Pi camera really uses (crop + lens), known within ~1 deg;
    preset   Param calib_expect_camera (cm3 / cm2 / cm3_wide / cm1) when the sensor did not say;
    free     Param calib_fov_prior = "free" (round-4 behaviour) or nothing known: the configured value, loose."""
    info = info or {}
    get = (lambda k, d=None: cfg[k] if k in _keys(cfg) else d)
    sensor = info.get("hfov_deg")
    sensor = float(sensor) if isinstance(sensor, (int, float)) and 10.0 <= float(sensor) <= 140.0 else None
    conf = float(get("cam_hfov_deg", 66.0))
    if get("calib_fov_prior", "sensor") == "free":
        return conf, 15.0, "configured value, loose (calib_fov_prior = free)", sensor
    if sensor is not None:
        return sensor, 1.5, f"camera sensor ({info.get('model') or 'model unknown'}, crop {info.get('crop_fraction', '?')})", sensor
    exp = get("calib_expect_camera", "auto")
    if exp in SENSOR_FOV:
        return SENSOR_FOV[exp], 3.0, f"expected camera '{exp}' (preset)", None
    return conf, 15.0, "configured value (camera model unknown)", None


def _keys(cfg):
    try:
        return cfg.as_dict().keys() if hasattr(cfg, "as_dict") else cfg.keys()
    except Exception:
        return ()


def _disagree(a, b):
    """Two measurements of one view describe different bands (one of them is a reflection beside the tape)."""
    v = min(a.v1, b.v1)
    wa, wb = a.width_px(v), b.width_px(v)
    return abs(a.centre(v) - b.centre(v)) > 0.3 * max(wa, wb) or not 0.8 <= wa / max(wb, 1e-6) <= 1.25


def pick_band(v, robust):
    """The band of one view for an attempt: robust=True takes the robust measurement (creases, reflections) when
    there is one; otherwise the round-4 measurement, unless it is missing or measured ANOTHER band than the robust
    one with softer edges (a reflection beside the tape: the real tape has crisp edges)."""
    s, r = v.band, getattr(v, "band_r", None)
    if robust or s is None:
        return r or s
    if r is not None and _disagree(s, r) and r.sharp >= s.sharp:
        return r
    return s


def _copy_views(views, robust):
    """Fresh tapecal.View objects for one attempt (solve_chain re-orders board corners in place)."""
    return [tapecal.View(v.pan, v.tilt, pick_band(v, robust), None if v.board is None else np.array(v.board, float),
                         v.size) for v in views]


def _distinct(xs, step):
    return len({round(x / step) for x in xs})


# ------------------------------------------------------------------------------------------------ [C2] which band is the tape
SEL_TOL_PX = 6.0            # a band agrees with the model when its edges are within this (+ the share below) ...
SEL_TOL_GAIN = 0.25         # ... + this share of the head's move from the anchor view (servo gains not known yet)
SEL_FINAL_PX = 10.0         # after the refit: a view's band is kept within max(this, 5 x the median residual)
SEL_ANCHORS = 3             # views nearest the reference pose whose bands are tried as the anchor
SEL_MIN_SHARE = 0.5         # the selection is used only when the tape was tracked in at least this share of views


def view_cands(v):
    """All distinct bands measured in one view: the round-4 band, the robust band and the candidates of
    tapecal.measure_bands() (attribute `cands`, newest calibrations and logs only)."""
    out = []
    for b in [v.band, getattr(v, "band_r", None)] + list(getattr(v, "cands", None) or []):
        if b is not None and not any(b is o or b.same_as(o) for o in out):
            out.append(b)
    return out


def _band_rms(P, v, band, x0, tape_m):
    cam = camera_at(P, v.pan, v.tilt, *v.size)
    r = np.asarray(tapecal._band_residuals(cam, band, x0, 0.0, tape_m))
    return float(np.sqrt(np.mean(r ** 2))) if np.all(np.isfinite(r)) else 1e9


def _edge_weight(band):
    """1 for crisp edges (tape), down to ~0.1 for a soft band (a reflection): the robust band score's factor."""
    return min(1.0, max(float(band.sharp), 0.0) / (1.5 * tapecal.SOFT_EDGE)) ** 2 if band.sharp > 0 else 1.0


def _focal_px(P, size):
    return 0.5 * size[0] / math.tan(math.radians(0.5 * float(P["cam_hfov_deg"])))


def _best_cands(P, x0, views, cands, tape_m, tol_of):
    """For each view, the band closest to the model P (rms px) when within tol_of(i) - else None."""
    out = []
    for i, v in enumerate(views):
        best = None
        for b in cands[i]:
            e = _band_rms(P, v, b, x0, tape_m)
            if best is None or e < best[0]:
                best = (e, b)
        out.append(best if best is not None and best[0] <= tol_of(i) else None)
    return out


def select_tape(views, inputs, base, fov):
    """[C2] Track the tape through the head sweep: choose in every view the band that IS the tape.

    Why: measure_band() keeps the best-looking straight band of each picture. On the glossy floor of the simulated
    car (round 5b) the views where the head looked up measured a window instead of the tape; those wrong views were
    a large share, so the whole-head fit bent to half-fit them (roll 20 deg, edges 52 px off) and the per-view
    outlier test could not tell which views were wrong. The head moves by a KNOWN, commanded amount between views,
    and the tape is the one thing that must then appear exactly where the camera model puts it:
      1. anchor: a band of a view near the reference pose gives one model (camera angle, lens height, where the
         camera looks: tapecal.solve_chain on that one view, field of view from the sensor, no roll);
      2. for each sign of the two servo gains (unknown before the fit), predict the tape in every other view and
         count the views that have a band near the prediction (tolerance growing with the head's move: the gains'
         size is known only roughly), each weighted by its tape evidence (crisp edges: a soft streak lying still
         beside the tape agrees with the motion as well as the tape does) - RANSAC over anchors and signs, the
         strongest consensus wins;
      3. refit the head (gains included) on that consensus and choose, in every view, the band nearest the refined
         prediction; a view with no band near it is left out (the tape was hidden, or out of view).
    Returns (views, info): new tapecal.View objects (same order; band / band_r replaced by the chosen band, or None)
    and {"used", "anchor", "signs", "kept", "left_out": [indices], "changed": [indices], "rms": [...]}.
    When the consensus is weak (under SEL_MIN_SHARE of the views) the views are returned unchanged ("used": False)."""
    tape_m = float(inputs["tape_cm"]) / 100.0
    info = {"used": False, "left_out": [], "changed": [], "rms": []}
    cands = [view_cands(v) for v in views]
    idx = [i for i, c in enumerate(cands) if c]
    if len(idx) < 3:
        return views, info
    p0 = float(inputs.get("p0", base["cam_calib_pan"]))
    t0 = float(inputs.get("t0", base["cam_calib_tilt"]))
    P0 = dict(base, cam_hfov_deg=fov[0], cam_roll_deg=base.get("cam_roll_deg", 0.0) if inputs.get("kind") == "remount"
              else 0.0)
    remount = inputs.get("kind") == "remount"
    gp, gt = float(base["cam_pan_gain"]) or -1.0, float(base["cam_tilt_gain"]) or 1.0
    if remount:                                     # the servo model is known: only its own signs
        signs = [(gp, gt)]
    else:
        sp, st = math.copysign(1.0, gp), math.copysign(1.0, gt)
        signs = [(sp, st), (-sp, st), (sp, -st), (-sp, -st)]
    f = _focal_px(P0, views[idx[0]].size)
    near = sorted(idx, key=lambda i: abs(views[i].pan - p0) + abs(views[i].tilt - t0))[:SEL_ANCHORS]
    best = None
    for a in near:
        va = views[a]
        for band in cands[a][:2]:
            if band.n < 30:
                continue
            # one view: pitch and lens height at THIS pose (the reference moved here), yaw through calib_pan
            ref = dict(P0, cam_calib_pan=va.pan, cam_calib_tilt=va.tilt, cam_pan_gain=signs[0][0],
                       cam_tilt_gain=signs[0][1])
            one = [tapecal.View(va.pan, va.tilt, band, None, va.size)]
            sol = None
            for pitch in (ref["cam_pitch_deg"], 15.0, 35.0, 55.0):
                s = tapecal.solve_chain(one, dict(ref, cam_pitch_deg=pitch), inputs["tape_cm"],
                                        free=("cam_pitch_deg", "cam_height_cm", "cam_calib_pan"))
                if sol is None or s.rms_px < sol.rms_px:
                    sol = s
                if sol.rms_px < 0.3:
                    break
            if sol is None or sol.rms_px > 3.0 or not 2.0 <= sol.params["cam_height_cm"] <= 40.0:
                continue
            yaw_a = signs[0][0] * (va.pan - sol.params["cam_calib_pan"])       # where the camera looked at the anchor
            for sgp, sgt in signs:
                P = dict(sol.params, cam_pan_gain=sgp, cam_tilt_gain=sgt, cam_calib_pan=va.pan - yaw_a / sgp)
                tol = lambda i: SEL_TOL_PX + SEL_TOL_GAIN * math.radians(  # noqa: E731
                    abs(views[i].pan - va.pan) + abs(views[i].tilt - va.tilt)) * f
                got = _best_cands(P, sol.scene["x0"], views, cands, tape_m, tol)
                n = sum(g is not None for g in got)
                # tape evidence, not only agreement: a soft-edged streak lying still on the floor beside the tape is
                # as consistent as the tape itself, but the tape's edges are crisp
                ev = sum(_edge_weight(g[1]) * (1.0 - 0.5 * min(g[0] / tol(i), 1.0))
                         for i, g in enumerate(got) if g is not None)
                if best is None or ev > best[1]:
                    best = (n, ev, P, sol.scene["x0"], got, a, (sgp, sgt))
    if best is None or best[0] < max(3, SEL_MIN_SHARE * len(idx)):
        return views, info
    n, _ev, P, x0, got, a, sg = best
    # refit on the consensus (fov from the sensor, gains and roll free), then choose again with a tight tolerance
    free = list(tapecal.REMOUNT_FREE) if remount else \
        ["cam_pitch_deg", "cam_height_cm", "cam_calib_pan", "cam_roll_deg", "cam_pan_gain", "cam_tilt_gain"]
    pri = {"cam_hfov_deg": (fov[0], max(fov[1], 1.5))}
    for _ in range(2):
        sel = [tapecal.View(views[i].pan, views[i].tilt, g[1], None, views[i].size) for i, g in enumerate(got)
               if g is not None]
        if len(sel) < 3:
            break
        tilts, pans = [v.tilt for v in sel], [v.pan for v in sel]
        fr = [k for k in free if not (k == "cam_pan_gain" and max(pans) - min(pans) < 4.0)
              and not (k == "cam_tilt_gain" and max(tilts) - min(tilts) < 4.0)]
        fit = tapecal.solve_chain(sel, P, inputs["tape_cm"], tuple(fr) + ("cam_hfov_deg",), pri)
        if not np.isfinite(fit.rms_px):
            break
        P, x0 = dict(P, **fit.params), fit.scene["x0"]
        res = [_band_rms(P, v, b, x0, tape_m) for v, b in zip(sel, [v.band for v in sel])]
        lim = max(SEL_FINAL_PX, 5.0 * float(np.median(res)))
        got = _best_cands(P, x0, views, cands, tape_m, lambda i: lim)
    out = []
    for i, v in enumerate(views):
        g = got[i]
        nv = tapecal.View(v.pan, v.tilt, None, v.board, v.size, None)
        if g is not None:
            chosen = g[1]
            # the round-4 measurement when it measured the same band (the strict tier prefers it), else the chosen
            nv.band = v.band if v.band is not None and v.band.same_as(chosen) else chosen
            br = getattr(v, "band_r", None)
            nv.band_r = br if br is not None and br.same_as(chosen) else chosen
            if not (v.band is not None and v.band.same_as(chosen)) and not (br is not None and br.same_as(chosen)):
                info["changed"].append(i)
            info["rms"].append(round(g[0], 2))
        else:
            info["rms"].append(None)
            if cands[i]:
                info["left_out"].append(i)
        out.append(nv)
    kept = sum(g is not None for g in got)
    if kept < max(3, SEL_MIN_SHARE * len(idx)):
        return views, dict(info, used=False, left_out=[], changed=[])
    seed = _to_reference(P, float(base["cam_calib_tilt"]))
    info.update(used=True, anchor=a, signs=[sg[0], sg[1]], kept=kept,
                model={k: _r(seed[k]) for k in ("cam_pitch_deg", "cam_height_cm", "cam_hfov_deg", "cam_calib_pan",
                                                 "cam_pan_gain", "cam_tilt_gain", "cam_roll_deg")})
    info["seed"] = seed
    return out, info


def _to_reference(P, tilt_ref):
    """The same head model with its reference pose moved to tilt `tilt_ref` (straight ahead): the camera angle and
    the lens height stored for the reference pose are those of the camera at that pose."""
    pitch = float(P["cam_pitch_deg"]) + float(P["cam_tilt_gain"]) * (tilt_ref - float(P["cam_calib_tilt"]))
    h = camera_at(P, float(P["cam_calib_pan"]), tilt_ref).height_m * 100.0
    return dict(P, cam_pitch_deg=pitch, cam_height_cm=h, cam_calib_tilt=tilt_ref)


# ------------------------------------------------------------------------------------------------ input consistency
def diagnose_ruler(ruler_cm, h_tape_cm, sigma_h_cm, tape_cm):
    """Do the ruler height and the tape width agree? One view of a straight tape gives W / H, so with the tape's
    width the tape GIVES a lens height. Returns {"ok", "hard", "text", "fix", "kind", "suggest_cm",
    "implied_tape_cm"} (kind: "agree" | "camera_top" | "inconsistent")."""
    d = ruler_cm - h_tape_cm
    tol = max(0.6, 0.07 * h_tape_cm, 2.5 * (sigma_h_cm or 0.0))
    implied = tape_cm * ruler_cm / h_tape_cm if h_tape_cm > 0 else None
    base = f"lens height by ruler {ruler_cm:.1f} cm, by the tape {h_tape_cm:.1f} cm"
    if abs(d) <= tol:
        return {"ok": True, "hard": False, "kind": "agree", "text": base + " (they agree)", "fix": "",
                "suggest_cm": None, "implied_tape_cm": _r(implied, 2)}
    if CAMERA_TOP_CM[0] <= d <= CAMERA_TOP_CM[1]:
        return {"ok": False, "hard": False, "kind": "camera_top",
                "text": base + f": the ruler says {d:.1f} cm more",
                "fix": f"You probably measured to the TOP of the camera (or of its board) instead of the middle of the "
                       f"lens: on a Camera Module the lens centre is about 1.2 cm below the top. The ruler was not used; "
                       f"the tape says {h_tape_cm:.1f} cm. Next time measure from the floor to the middle of the small "
                       f"round lens (or check the tape width: with your ruler it would be {implied:.1f} cm, you typed "
                       f"{tape_cm:g} cm).",
                "suggest_cm": round(h_tape_cm, 1), "implied_tape_cm": _r(implied, 2)}
    return {"ok": False, "hard": True, "kind": "inconsistent",
            "text": base + f": they disagree by {d:+.1f} cm",
            "fix": f"The tape width and the ruler height do not fit together: with your ruler height the tape would be "
                   f"{implied:.1f} cm wide (you typed {tape_cm:g} cm); with your tape width the lens would be "
                   f"{h_tape_cm:.1f} cm high (you measured {ruler_cm:.1f} cm). Measure the tape width again (ruler "
                   f"across a flat part of the tape) and the lens height (floor to the MIDDLE of the lens), or leave "
                   f"the height empty.",
            "suggest_cm": round(h_tape_cm, 1), "implied_tape_cm": _r(implied, 2)}


# ------------------------------------------------------------------------------------------------ checks
def _check(name, ok, text, fix="", level=None):
    return {"name": name, "ok": bool(ok), "text": text, "fix": "" if ok else fix,
            "level": "ok" if ok else (level or "bad")}


def checks_for(sol, level, tier, tape_cm, fov, free, n_views_total, band_rms):
    """Pass / fail checks of one solution, each with what to fix. Returns (checks, hard_ok)."""
    P, ck = sol.params, []
    ws = [w for w in sol.widths_cm if w is not None]
    thr = tier["rms_px"]
    if tier["name"] == "relaxed":
        thr = float(np.clip(2.5 * (np.median(band_rms) if band_rms else 0.6), STRICT["rms_px"], RELAXED["rms_px"]))
    ck.append(_check("fit", sol.ok and sol.rms_px <= thr, f"edges fit within {sol.rms_px:.2f} px (limit {thr:.1f})",
                     "the tape is not straight or not flat (or wrinkled), or the car moved: use a straight, flat piece "
                     "of tape, press it flat, and do not touch the car"))
    dev = max((abs(w - tape_cm) for w in ws), default=tape_cm)
    ck.append(_check("width", dev <= tier["width_dev"] * tape_cm,
                     f"tape width {min(ws, default=0):.2f}-{max(ws, default=0):.2f} cm in {len(ws)} views "
                     f"(real: {tape_cm:g} cm)", "the tape is not the same width all along (wrinkled, torn), or a "
                     "reflection was measured: check the tape and the light"))
    ck.append(_check("roll", abs(P["cam_roll_deg"]) <= 8.0, f"camera roll {P['cam_roll_deg']:+.1f} deg",
                     "the camera sits crooked on its bracket: push it straight on its pin and run again"))
    ck.append(_check("height", 3.0 <= P["cam_height_cm"] <= 40.0, f"lens height {P['cam_height_cm']:.1f} cm",
                     "implausible lens height: check the tape width you typed"))
    hard = all(c["ok"] for c in ck)
    if "cam_pan_gain" in free or "cam_tilt_gain" in free:
        gp, gt = P["cam_pan_gain"], P["cam_tilt_gain"]
        ok = all(0.6 <= abs(P[k]) <= 1.5 for k in ("cam_pan_gain", "cam_tilt_gain") if k in free)
        ck.append(_check("gains", ok, f"servo gains: pan {gp:+.2f}, tilt {gt:+.2f} deg per degree"
                         + ("" if "cam_pan_gain" in free else " (pan kept)") + ("" if "cam_tilt_gain" in free else " (tilt kept)"),
                         "a servo does not turn as commanded: check that the head moves freely and the servo horns "
                         "are tight"))
        hard = hard and ck[-1]["ok"]
    fov_v, _fov_s, fov_src, sensor = fov
    f = P["cam_hfov_deg"]
    if "cam_hfov_deg" in free:
        ok = 15.0 <= f <= 120.0 and (sensor is not None or 30.0 <= f <= 115.0)
        ck.append(_check("fov", ok, f"field of view {f:.1f} deg (+-{sol.sigma.get('cam_hfov_deg', 0):.1f})",
                         "implausible field of view: add the ruler height or the printed target"))
        hard = hard and ck[-1]["ok"]
        if ok and sensor is not None and abs(f - sensor) > 4.0:
            ck.append(_check("fov_sensor", False, f"field of view {f:.1f} deg, the sensor says {sensor:.1f} deg",
                             "the picture does not fit the camera sensor's field of view: another lens (Wide?), or "
                             "the camera mode changed (Tuning > Camera > use the whole sensor). Kept the measured value.",
                             level="warn"))
    else:
        ck.append(_check("fov", True, f"field of view {f:.1f} deg (fixed: {fov_src})"))
    if f < 30.0:
        ck.append(_check("cropped", False, f"very narrow field of view ({f:.0f} deg)",
                         "the camera picture is cropped (zoomed in): turn on Tuning > Camera > 'Pi camera: use the "
                         "whole sensor', restart the car and calibrate again (the car sees much more floor)", level="warn"))
    if level == "chain":
        ck.append(_check("arms", True, f"lever arms: tilt axis {P['cam_pan_arm_cm']:+.1f} cm ahead of the pan "
                         f"axis, lens {P['cam_lens_arm_cm']:.1f} cm ahead of / {P['cam_lens_up_cm']:+.1f} cm above the "
                         f"tilt axis"))
    x0 = sol.scene.get("x0", 0.0) * 100.0
    ck.append(_check("placement", abs(x0) <= 6.0, f"tape centre {abs(x0):.1f} cm {'right' if x0 > 0 else 'left'} of "
                     f"the lens", "put the tape under the middle of the car (not required, only better)", level="warn"))
    if sol.dropped:
        ck.append(_check("views", True, f"{n_views_total - len(sol.dropped)} views used, {len(sol.dropped)} left out "
                         f"(they did not agree with the others: a reflection, the end of the tape or a bend)"))
    return ck, hard


def quality_for(sol, level, tape_cm):
    q = tapecal.quality_score(sol, tape_cm, n_wanted=LEVEL_WANT.get(level, 9))
    return int(min(q, LEVEL_CAP.get(level, 100)))


# ------------------------------------------------------------------------------------------------ the levels
def _seed_start(start0, seed, free):
    """[C2] The model of the tape tracking (select_tape) as one more starting point of a level's fit (only the
    keys the level fits; the field of view only when it is free)."""
    if not seed:
        return []
    return [dict(start0, **{k: float(seed[k]) for k in free if k in seed})]


def _best_of(starts, fn):
    best = None
    for s in starts:
        sol = fn(s)
        if best is None or sol.rms_px < best.rms_px - 1e-3:
            best = sol
    return best


def _level_chain(vs, base, inputs, fov, height_at, seed=None):
    band_views = [v for v in vs if v.band is not None]
    tilts, pans = [v.tilt for v in band_views], [v.pan for v in band_views]
    if len(band_views) < 6 or _distinct(tilts, 2.0) < 3 or _distinct(pans, 2.0) < 3:
        return None, (f"the tape was seen from {len(band_views)} head poses ({_distinct(tilts, 2.0)} tilts, "
                      f"{_distinct(pans, 2.0)} pans): the whole head needs 6 poses, 3 tilts and 3 pans")
    free = tapecal.FULL_FREE
    start0 = dict(base, cam_hfov_deg=fov[0])
    pri = tapecal.full_priors(start0)
    pri["cam_hfov_deg"] = (fov[0], max(fov[1], 6.0))        # loose: many views overrule it
    starts = [dict(start0, cam_pan_gain=sp, cam_tilt_gain=st, cam_pitch_deg=p)
              for sp, st, p in ((-1.0, 1.0, 25.0), (1.0, -1.0, 25.0), (-1.0, -1.0, 45.0), (1.0, 1.0, 45.0))]
    starts += _seed_start(start0, seed, free)
    best = _best_of(starts, lambda s: tapecal.solve_chain(vs, s, inputs["tape_cm"], free, pri,
                                                          square_mm=inputs.get("square_mm", tapecal.BOARD_SQUARE_MM),
                                                          height_at=height_at))
    sol = tapecal.solve_chain_robust(vs, dict(start0, **best.params), inputs["tape_cm"], free, pri,
                                     square_mm=inputs.get("square_mm", tapecal.BOARD_SQUARE_MM), height_at=height_at)
    if sol.rms_px > best.rms_px + 1e-3 and not sol.dropped:
        sol = best
    return (sol, free), None


def _level_fov_fixed(vs, base, inputs, fov, height_at, seed=None):
    band_views = [v for v in vs if v.band is not None]
    if len(band_views) < 2:
        return None, f"the tape was seen from {len(band_views)} head pose(s): fewer unknowns need 2"
    tilts, pans = [v.tilt for v in band_views], [v.pan for v in band_views]
    free = ["cam_pitch_deg", "cam_height_cm", "cam_calib_pan"]
    if len(band_views) >= 3:
        free.append("cam_roll_deg")
    pri = {}
    if max(tilts) - min(tilts) >= 4.0:
        free.append("cam_tilt_gain")
        pri["abs:cam_tilt_gain"] = (1.0, 0.15)
    if max(pans) - min(pans) >= 4.0:
        free.append("cam_pan_gain")
        pri["abs:cam_pan_gain"] = (1.0, 0.15)
    if len(band_views) >= 4:
        # the lever arms only within a centimetre of the configured ones: at 8 cm above the floor 5 mm of arm moves
        # the tape by a pixel or more, and holding them exactly would be paid in the other values
        for k in ("cam_pan_arm_cm", "cam_lens_arm_cm", "cam_lens_up_cm"):
            free.append(k)
            pri[k] = (base[k], ARM_SIGMA_FEW_CM)
    start0 = dict(base, cam_hfov_deg=fov[0])
    sp0 = 1.0 if base["cam_pan_gain"] >= 0 else -1.0
    st0 = 1.0 if base["cam_tilt_gain"] >= 0 else -1.0
    combos = [(sp0, st0)]
    if "cam_pan_gain" in free:
        combos.append((-sp0, st0))
    if "cam_tilt_gain" in free:
        combos += [(c[0], -c[1]) for c in list(combos)]
    starts = [dict(start0, cam_pan_gain=sp * abs(base["cam_pan_gain"] or 1.0), cam_tilt_gain=st * abs(base["cam_tilt_gain"] or 1.0),
                   cam_pitch_deg=p) for sp, st in combos for p in (25.0, 45.0)]
    free = tuple(free)
    starts += _seed_start(start0, seed, free)
    best = _best_of(starts, lambda s: tapecal.solve_chain(vs, s, inputs["tape_cm"], free, pri, height_at=height_at))
    sol = tapecal.solve_chain_robust(vs, dict(start0, **best.params), inputs["tape_cm"], free, pri,
                                     height_at=height_at, min_keep=2)
    if sol.rms_px > best.rms_px + 1e-3 and not sol.dropped:
        sol = best
    return (sol, free), None


def _pick_single(vs, p0, t0):
    good = [v for v in vs if v.band is not None and v.band.n >= 40]
    if not good:
        return None
    return min(good, key=lambda v: (abs(v.pan - p0) + abs(v.tilt - t0) > 1.0, -v.band.n * min(1.0, v.band.frac / 0.8)))


def _level_single(vs, base, inputs, fov, height_at, seed=None):
    v = _pick_single(vs, inputs.get("p0", base["cam_calib_pan"]), inputs.get("t0", base["cam_calib_tilt"]))
    if v is None:
        return None, "no single view shows a long straight piece of tape"
    # (after a remount the servo model stays: "straight ahead" changes through the camera's yaw on its bracket)
    free = ["cam_pitch_deg", "cam_height_cm",
            "cam_mount_yaw_deg" if inputs.get("kind") == "remount" else "cam_calib_pan"]
    pri = {}
    if height_at is not None and fov[1] >= 3.0:
        free.append("cam_hfov_deg")            # ruler + tape width: the field of view too (camera model unknown)
        pri["cam_hfov_deg"] = (fov[0], fov[1])
    start0 = dict(base, cam_hfov_deg=fov[0])
    one = [tapecal.View(v.pan, v.tilt, v.band, None, v.size)]
    free = tuple(free)
    sol = _best_of([dict(start0, cam_pitch_deg=p) for p in (start0["cam_pitch_deg"], 15.0, 35.0, 55.0)],
                   lambda s: tapecal.solve_chain(one, s, inputs["tape_cm"], free, pri, height_at=height_at))
    return (sol, free), None


def _level_remount(vs, base, inputs, fov, height_at, seed=None):
    band_views = [v for v in vs if v.band is not None]
    if len(band_views) < 4:
        return None, f"the tape was seen from {len(band_views)} head poses: the mount needs 4"
    pri = {} if height_at is not None else {"cam_height_cm": (base["cam_height_cm"], 3.0)}
    free = tapecal.REMOUNT_FREE
    sol = tapecal.solve_chain_robust(vs, base, inputs["tape_cm"], free, pri, height_at=height_at)
    return (sol, free), None


LEVELS = {"chain": _level_chain, "fov_fixed": _level_fov_fixed, "single": _level_single, "remount": _level_remount}


# ------------------------------------------------------------------------------------------------ the whole decision
WEAK_CHAIN = 70             # a whole-head fit scoring less is compared with the fit with fewer unknowns


def _attempt(level, tier, views, inputs, base, fov, robust, progress, sel=None):
    """One level with one set of limits. Returns (candidate or None, attempt row).
    sel: [C2] the tape tracking's result (select_tape): its model is one more start, its left-out views count as
    dropped."""
    sel = sel or {}
    tape = float(inputs["tape_cm"])
    ruler = inputs.get("ruler_cm") or None
    rpose = inputs.get("ruler_pose") or (inputs.get("p0", base["cam_calib_pan"]), inputs.get("t0", base["cam_calib_tilt"]))
    vs = _copy_views(views, robust)
    # Soft-edged bands among crisp ones are reflections on the glossy floor (the tape's edges are crisp): left out
    # BEFORE the fit - several of them pull every parameter so far that the per-view outlier test cannot see them.
    sharp = [v.band.sharp for v in vs if v.band is not None and v.band.sharp > 0]
    soft_out = []
    if len(sharp) >= 3 and float(np.median(sharp)) >= 0.25:
        lim = 0.65 * float(np.median(sharp))
        for i, v in enumerate(vs):
            if v.band is not None and 0 < v.band.sharp < lim:
                v.band = None
                soft_out.append(i)
    if progress:
        progress(f"solving: {LEVEL_TEXT[level]}" + (" (relaxed retry)" if tier is RELAXED else ""))
    try:
        got, why = LEVELS[level](vs, base, inputs, fov, None, sel.get("seed"))
    except Exception as e:                               # a numerical failure is one failed attempt, not a crash
        got, why = None, f"the fit failed ({e!r})"
    if got is None:
        return None, {"level": level, "tier": tier["name"], "ok": False, "skipped": True, "why": why,
                      "soft_dropped": soft_out}
    sol, free = got
    sol.dropped = sorted(set(sol.dropped) | set(soft_out) | set(sel.get("left_out") or ()))
    band_rms = [v.band.rms for v in vs if v.band is not None]
    ruler_diag = None
    if ruler:
        h_tape = camera_at(sol.params, rpose[0], rpose[1]).height_m * 100.0
        ruler_diag = diagnose_ruler(float(ruler), h_tape, sol.sigma.get("cam_height_cm", 0.0), tape)
        if ruler_diag["kind"] == "agree":
            # the two agree: the ruler pins the height (and with it the field of view) a little more
            try:
                got2, _ = LEVELS[level](vs, dict(base, **{k: sol.params[k] for k in free}), inputs, fov,
                                        (rpose[0], rpose[1], float(ruler), RULER_SIGMA_CM))
                if got2 is not None and got2[0].ok:
                    sol, free = got2
            except Exception:
                pass
    checks, hard = checks_for(sol, level, tier, tape, fov, free, len(views), band_rms)
    soft = [v.band.sharp for v in vs if v.band is not None and v.band.sharp > 0]
    if soft and float(np.median(soft)) < tapecal.SOFT_EDGE:
        checks.append(_check("soft", False, f"the bands measured have soft edges (sharpness {np.median(soft):.2f})",
                             "Soft edges: a blurred picture (focus, dirty lens) or a reflection measured instead of the "
                             "tape. Check the live picture: the coloured lines must lie on the tape's edges.",
                             level="warn"))
    if ruler_diag is not None:
        checks.append(_check("ruler", ruler_diag["ok"], ruler_diag["text"], ruler_diag["fix"],
                             level="bad" if ruler_diag["hard"] else "warn"))
        hard = hard and not ruler_diag["hard"]
    quality = quality_for(sol, level, tape)
    ok = bool(hard and quality >= tier["quality"])
    att = {"level": level, "tier": tier["name"], "ok": ok, "quality": quality, "rms_px": _r(sol.rms_px, 2),
           "n_views": sol.n_views, "dropped": list(sol.dropped), "free": list(free), "robust_bands": bool(robust),
           "values": {k: _r(sol.params[k]) for k in free},
           "why": "" if ok else "; ".join(c["text"] for c in checks if c["level"] == "bad")
           or f"quality {quality} below {tier['quality']}"}
    return {"sol": sol, "free": free, "level": level, "tier": tier, "checks": checks, "quality": quality,
            "ruler": ruler_diag, "ok": ok}, att


def solve_all(views, inputs, base, fov, allow_relaxed=True, progress=None, prefer_robust=False):
    """Try the levels (smart: chain -> fov_fixed -> single; remount: remount -> single), each strict then relaxed,
    until one passes. Returns the report dict (see module docstring); report["ok"] says whether it may be saved,
    report["params"] the full chain to save.

    views: [tapecal.View] with optional attribute band_r (robust band); inputs: {"kind": "smart" | "remount",
    "tape_cm", "ruler_cm" (or None), "ruler_pose": (pan, tilt), "p0", "t0", "square_mm"}; base: chain_params of
    the car with cam_calib_pan / cam_calib_tilt set to the reference pose; fov: fov_prior(); prefer_robust: use the
    robust band of every view from the start (the second pass after a failed final check, see calibration.py)."""
    kind = inputs.get("kind", "smart")
    order = ("remount", "single") if kind == "remount" else ("chain", "fov_fixed", "single")
    tiers = [STRICT] + ([RELAXED] if allow_relaxed else [])
    attempts = []
    best_failed = None
    all_views = views
    sel = {"used": False}
    if inputs.get("track", True):
        # [C2] first choose, in every view, the band that is the tape (a window or a reflection may be brighter)
        if progress:
            progress("solving: tracking the tape through the head poses")
        try:
            views, sel = select_tape(views, inputs, base, fov)
        except Exception as e:                           # never worse than without the tracking
            views, sel = all_views, {"used": False, "error": repr(e)}
    for level in order:
        for tier in tiers:
            cand, att = _attempt(level, tier, views, inputs, base, fov, prefer_robust or tier is RELAXED, progress,
                                 sel)
            attempts.append(att)
            if cand is None:
                if tier is STRICT:
                    continue                             # the relaxed (robust) bands may see more views
                break
            if cand["ok"]:
                if level == "chain" and cand["quality"] < WEAK_CHAIN and fov[3] is not None:
                    # a weak whole-head fit with a known sensor: fewer unknowns may be the better answer
                    alt, att2 = _attempt("fov_fixed", tier, views, inputs, base, fov, prefer_robust or tier is RELAXED,
                                         progress, sel)
                    attempts.append(att2)
                    if alt is not None and alt["ok"] and alt["quality"] > cand["quality"]:
                        cand = alt
                return _report(cand, attempts, all_views, inputs, base, fov, sel=sel)
            if best_failed is None or cand["quality"] > best_failed["quality"]:
                best_failed = cand
            if cand["ruler"] is not None and cand["ruler"]["hard"]:
                # inconsistent inputs: no other level can fix them, the user must
                return _report(cand, attempts, all_views, inputs, base, fov, failed=True, sel=sel)
    return _report(best_failed, attempts, all_views, inputs, base, fov, failed=True, sel=sel)


def _view_summary(v):
    b = getattr(v, "band_r", None) or v.band
    row = {"pan": _r(v.pan, 1), "tilt": _r(v.tilt, 1), "tape": b is not None}
    if b is not None:
        vp = b.vanishing()
        row.update(rows=[_r(b.v0, 0), _r(b.v1, 0)], width_px_bottom=_r(b.width_px(b.v1), 1),
                   width_px_top=_r(b.width_px(b.v0), 1), centre_px_bottom=_r(b.centre(b.v1), 1),
                   vanishing_px=None if vp is None else [_r(vp[0], 1), _r(vp[1], 1)], straight_rms_px=_r(b.rms, 2),
                   sharp=_r(b.sharp, 2))
    return row


def _report(cand, attempts, views, inputs, base, fov, failed=False, sel=None):
    """The report shown in the dialog and saved in the calibration log."""
    tape = float(inputs["tape_cm"])
    sel = sel or {"used": False}
    out = {"kind": inputs.get("kind", "smart"), "ok": bool(cand is not None and cand["ok"] and not failed),
           "attempts": attempts, "tape_cm": tape, "fov_prior": {"deg": _r(fov[0], 1), "sigma": _r(fov[1], 1),
                                                                "source": fov[2], "sensor": _r(fov[3], 1)},
           "explain": [], "tracking": {k: v for k, v in sel.items() if k != "seed"}}
    if cand is None:
        out.update(level="manual", quality=0, checks=[], n_views=sum(v.band is not None for v in views),
                   rms_px=None, values={}, sigma={}, params=None)
    else:
        sol = cand["sol"]
        P = sol.params
        out.update(level=cand["level"] if out["ok"] else "manual", solved_level=cand["level"], tier=cand["tier"]["name"],
                   quality=cand["quality"], checks=cand["checks"], n_views=sol.n_views, rms_px=_r(sol.rms_px, 2),
                   widths_cm=sol.widths_cm, dropped_views=list(sol.dropped), free=list(cand["free"]),
                   values={k: _r(P[k]) for k in cand["free"]},
                   sigma={k: _r(v) for k, v in sol.sigma.items() if k in cand["free"]},
                   before={k: _r(base.get(k)) for k in cand["free"]},
                   params={k: float(P[k]) for k in tapecal.CHAIN_DEFAULTS}, scene={k: _r(v, 4) for k, v in sol.scene.items()},
                   ruler=cand["ruler"])
    ex = out["explain"]
    if sel.get("used") and (sel.get("left_out") or sel.get("changed")):
        ex.append(f"Tape tracked through {sel['kept']} head poses"
                  + (f": in {len(sel['changed'])} of them it was NOT the best-looking straight band (a window or a "
                     f"reflection was)" if sel.get("changed") else "")
                  + (f"; {len(sel['left_out'])} pose(s) left out (no band where the tape must be)"
                     if sel.get("left_out") else "") + ".")
    skipped = [a for a in attempts if a.get("skipped") and a["tier"] == "strict"]
    for a in skipped:
        ex.append(f"Not tried: {LEVEL_TEXT[a['level']]} - {a['why']}.")
    for a in attempts:
        if not a.get("skipped") and not a["ok"]:
            ex.append(f"Refused ({LEVEL_TEXT[a['level']]}, {a['tier']} limits): {a['why']}.")
    if out["ok"]:
        lvl, tier = out["level"], out["tier"]
        ex.append(f"Saved from {LEVEL_TEXT[lvl]}" + (" with RELAXED limits (the tape's edges are rough, or a view "
                                                       "disagreed)" if tier == "relaxed" else "") + f": quality {out['quality']}/100.")
        if out.get("dropped_views"):
            ex.append(f"{len(out['dropped_views'])} head pose(s) left out: they did not agree with the others "
                      f"(probably a reflection beside the tape, the end of the tape or a bend).")
        if lvl in ("fov_fixed", "single"):
            kept = [k for k in ("cam_pan_gain", "cam_tilt_gain") if k not in out["free"]]
            if kept:
                ex.append("Kept from before (not measured this time): " + ", ".join(
                    f"{k.replace('cam_', '').replace('_', ' ')} {base[k]:+.2f}" for k in kept)
                    + ". Distances are right at the calibrated head pose; to measure the servos too, give the head more "
                      "room to see the tape (longer straight tape, camera looking a bit further).")
            if "cam_hfov_deg" not in out["free"]:
                ex.append(f"Field of view fixed at {fov[0]:.1f} deg ({fov[2]}).")
        if out["quality"] < 50:
            ex.append("Quality under 50: the calibration is used, but the tape-width veto stays lenient until a "
                      "better calibration.")
    else:
        ex.append("NOT saved. " + _manual_text(out, fov))
        out["manual"] = manual_numbers(views, inputs, base, fov, cand)
    return out


def _manual_text(out, fov):
    bad = [c for c in out.get("checks", []) if c["level"] == "bad" and c["fix"]]
    if bad:
        return "Fix first: " + bad[0]["fix"]
    if not out.get("n_views"):
        return ("The tape was not measured in any head pose: put the car on a straight piece of tape, check the "
                "live picture (the pre-check must be green) and run again.")
    return ("Use the numbers below to set the camera by hand (Tuning > Geometry), or the 'Manual steps' tab "
            "(two strips across the floor at known distances).")


def manual_numbers(views, inputs, base, fov, cand=None):
    """What was measured, for a human: per view, and the best (unsaved) guess of the main values."""
    out = {"views": [_view_summary(v) for v in views], "fov_deg": _r(fov[0], 1), "fov_source": fov[2]}
    if cand is not None:
        P = cand["sol"].params
        out["best_guess"] = {"cam_pitch_deg": _r(P["cam_pitch_deg"], 1), "cam_height_cm": _r(P["cam_height_cm"], 1),
                             "cam_hfov_deg": _r(P["cam_hfov_deg"], 1), "cam_calib_tilt": _r(base["cam_calib_tilt"], 0),
                             "cam_calib_pan": _r(P["cam_calib_pan"], 1), "level": cand["level"],
                             "quality": cand["quality"]}
    out["how"] = ["Lens height: ruler from the floor to the MIDDLE of the lens, head at the calibration tilt "
                  f"({_r(base['cam_calib_tilt'], 0)}).",
                  "Camera angle: with the strips of the 'Manual steps' tab (D1 ~ 30 cm, D2 ~ 60 cm), or the guess above.",
                  f"Field of view: {fov[0]:.0f} deg ({fov[2]})."]
    return out


__all__ = ["solve_all", "fov_prior", "diagnose_ruler", "checks_for", "manual_numbers", "SENSOR_FOV", "STRICT",
           "RELAXED"]
