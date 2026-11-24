"""Re-run the smart calibration's solver on a calibration log, offline ([C], round 5).

    python pi/tools/calib_replay.py calibration-20261119-101500_smart.zip
    python pi/tools/calib_replay.py pi/recordings/calibration/20261119-101500_smart --remeasure
    python pi/tools/calib_replay.py <log> --tape 3.0 --ruler 8.1 --fov 54 1.5 --no-relaxed --json out.json

A log is what the car saves for every calibration run (car/calib_log.py; "Download calibration log" in the dialog):
the user's inputs, the camera, the settings, one picture and the measured tape band per head pose, the solver's
inputs and its report. This tool loads it and runs THE SAME solver (car/calib_solve.py solve_all) again, so a
failed calibration of the real car can be understood and the solver improved at a desk:

  --remeasure       measure the tape band again in the saved pictures (tests a change of car/tapecal.py)
  --tape / --ruler  what if the tape width / the ruler height had been typed differently?
  --fov DEG SIGMA   another field-of-view prior (e.g. the sensor's value when the log has none)
  --no-relaxed      without the relaxed retry (round-4 strictness)
It prints the logged result next to the replayed one: level, quality, the main values, every attempt and why it
was refused. A zip may hold several logs: the first one with a solve.json is used (or --name).
"""
import argparse
import json
import os
import sys
import tempfile
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from car import calib_solve, tapecal  # noqa: E402
from car.calib_log import load_log  # noqa: E402

MAIN = ("cam_pitch_deg", "cam_height_cm", "cam_hfov_deg", "cam_roll_deg", "cam_calib_pan", "cam_pan_gain",
        "cam_tilt_gain")


def find_log(path, name=None, workdir=None):
    """A log folder from a folder, a zip of one or several logs, or a parent folder of logs."""
    if path.endswith(".zip"):
        out = workdir or tempfile.mkdtemp(prefix="calib_replay_")
        with zipfile.ZipFile(path) as zf:
            for m in zf.namelist():                      # only plain relative names (no "..", no absolute paths)
                if m.startswith("/") or ".." in m.split("/"):
                    continue
                zf.extract(m, out)
        path = out
    cands = []
    for root, _dirs, files in os.walk(path):
        if "views.json" in files or "solve.json" in files:
            cands.append(root)
    cands.sort(reverse=True)
    if name:
        cands = [c for c in cands if os.path.basename(c) == name]
    with_solve = [c for c in cands if os.path.exists(os.path.join(c, "solve.json"))]
    if not (with_solve or cands):
        raise SystemExit(f"no calibration log (views.json / solve.json) under {path}")
    return (with_solve or cands)[0]


def load_views(folder, log, remeasure=False):
    """tapecal.View list in the order the car gave it to the solver (poses where something was seen)."""
    views = []
    for row in (log.get("views") or {}).get("views", []):
        size = tuple(row.get("size") or (640, 480))
        band = tapecal.Band.from_dict(row["band"]) if row.get("band") else None
        band_r = tapecal.Band.from_dict(row["band_r"]) if row.get("band_r") else None
        cands = [tapecal.Band.from_dict(d) for d in row.get("cands") or []]       # [C2] (logs since round 5b)
        if remeasure and row.get("image") and os.path.exists(os.path.join(folder, row["image"])):
            img = cv2.imread(os.path.join(folder, row["image"]))
            if img is not None:
                ok = lambda b: b is not None and b.n >= 30 and b.frac >= 0.5  # noqa: E731
                band, band_r = tapecal.measure_band(img), tapecal.measure_band(img, robust=True)
                band = band if ok(band) else None
                band_r = band_r if ok(band_r) else None
                cands = [b for b in tapecal.measure_bands(img, robust=True) if ok(b)]
                size = (img.shape[1], img.shape[0])
        board = np.array(row["board"], float) if row.get("board") else None
        if band is None and band_r is None and board is None:
            continue
        views.append(tapecal.View(float(row["pan"]), float(row["tilt"]), band, board, size, band_r, cands))
    return views


def replay(folder, remeasure=False, tape_cm=None, ruler_cm=None, fov=None, relaxed=None):
    """Re-solve one log. Returns {"logged": report or {}, "replayed": [report per pass], "inputs", "fov"}."""
    log = load_log(folder)
    solve = log.get("solve") or {}
    meta = log.get("meta") or {}
    inputs = dict(solve.get("inputs") or meta.get("inputs") or {})
    if not inputs:
        raise SystemExit(f"{folder}: no inputs in solve.json / meta.json (the run stopped before the sweep)")
    if tape_cm is not None:
        inputs["tape_cm"] = float(tape_cm)
    if ruler_cm is not None:
        inputs["ruler_cm"] = float(ruler_cm) or None
    base = solve.get("base") or dict(tapecal.chain_params(meta.get("config") or {}),
                                     cam_calib_pan=inputs.get("p0", 90.0), cam_calib_tilt=inputs.get("t0", 120.0))
    f = solve.get("fov") or meta.get("fov_prior") or [base.get("cam_hfov_deg", 66.0), 15.0, "unknown", None]
    if fov is not None:
        f = [float(fov[0]), float(fov[1]), "command line", f[3] if len(f) > 3 else None]
    f = (float(f[0]), float(f[1]), str(f[2]), None if len(f) < 4 or f[3] is None else float(f[3]))
    allow = bool(solve.get("allow_relaxed", True)) if relaxed is None else bool(relaxed)
    views = load_views(folder, log, remeasure)
    out = {"folder": folder, "inputs": inputs, "fov": f, "n_views": len(views), "replayed": []}
    passes = solve.get("passes") or ([solve["report"]] if solve.get("report") else [])
    out["logged"] = (log.get("result") or (passes[-1] if passes else {}))
    for prefer_robust in (False, True):
        rep = calib_solve.solve_all(views, inputs, base, f, allow, prefer_robust=prefer_robust)
        rep["prefer_robust"] = prefer_robust
        out["replayed"].append(rep)
        if not rep["ok"] or len(passes) < 2:
            break
    return out


def _line(rep):
    vals = rep.get("values") or {}
    main = ", ".join(f"{k.replace('cam_', '')} {vals[k]:.2f}" for k in MAIN if vals.get(k) is not None)
    return (f"ok={rep.get('ok')} level={rep.get('level')} tier={rep.get('tier', '-')} quality={rep.get('quality')} "
            f"rms={rep.get('rms_px')} px views={rep.get('n_views')} dropped={rep.get('dropped_views', [])}\n    {main}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("log", help="calibration log folder, its zip, or a folder of logs")
    ap.add_argument("--name", help="which log of a zip / folder of several")
    ap.add_argument("--remeasure", action="store_true", help="measure the tape band again in the saved pictures")
    ap.add_argument("--tape", type=float, help="tape width (cm) instead of the one typed on the car")
    ap.add_argument("--ruler", type=float, help="ruler lens height (cm), 0 = none")
    ap.add_argument("--fov", type=float, nargs=2, metavar=("DEG", "SIGMA"), help="field-of-view prior")
    ap.add_argument("--no-relaxed", action="store_true", help="no relaxed retry")
    ap.add_argument("--json", help="write the replayed report(s) to this file")
    a = ap.parse_args()
    folder = find_log(a.log, a.name)
    out = replay(folder, a.remeasure, a.tape, a.ruler, a.fov, False if a.no_relaxed else None)
    print(f"log: {folder}")
    print(f"inputs: {json.dumps(out['inputs'])}")
    print(f"field of view prior: {out['fov'][0]:.1f} +- {out['fov'][1]:.1f} deg ({out['fov'][2]})")
    print(f"views with the tape (or the board): {out['n_views']}")
    lg = out["logged"]
    if lg:
        print(f"\nLOGGED   (decision: {lg.get('decision', '?')}) " + _line(lg))
        if lg.get("error"):
            print(f"    error: {lg['error']}")
    for rep in out["replayed"]:
        print(f"\nREPLAYED{' (robust bands)' if rep['prefer_robust'] else ''} " + _line(rep))
        for att in rep["attempts"]:
            tag = "skipped" if att.get("skipped") else ("OK" if att["ok"] else "refused")
            print(f"    - {att['level']:9s} {att['tier']:7s} {tag:8s} q={att.get('quality', '-')} "
                  f"rms={att.get('rms_px', '-')} {att.get('why', '')[:160]}")
        for c in rep.get("checks", []):
            if not c["ok"]:
                print(f"    ! {c['level']}: {c['text']} -> {c['fix'][:160]}")
        for e in rep.get("explain", []):
            print(f"    > {e}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, default=str)
        print(f"\nwritten: {a.json}")


if __name__ == "__main__":
    main()
