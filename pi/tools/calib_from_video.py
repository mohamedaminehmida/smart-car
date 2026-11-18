"""What does a recorded run say about the camera geometry? ([G], round 4)

    python pi/tools/calib_from_video.py pi/tests/data/real/sessions/20261118-104144_hybrid_s90
    python pi/tools/calib_from_video.py <session folder or raw.mp4> --tape 5 --fov 52 36 66

For every frame with a confident STRAIGHT piece of tape (long, sub-pixel straight edges), the tape's known width
gives the camera pitch and the lens height (car/tapecal.py solve_single) for an assumed field of view; the tool
prints the median over the frames, next to what the saved calibration of that run would measure for the tape's
width. One view cannot tell the field of view from the pitch (a longer lens looking less steeply down gives the
same picture of the tape): use the lens height you measured with a ruler to choose between the candidates, or run
the smart calibration on the car (many head poses: it finds the field of view too).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from car.camera_pose import camera_at  # noqa: E402
from car.tapecal import band_width_m, chain_params, measure_band, solve_single  # noqa: E402


def confident(band):
    return band is not None and band.n >= 40 and band.frac >= 0.6 and band.rms <= 1.6


def analyse(path, tape_cm=5.0, fovs=(36.0, 52.0, 66.0), max_frames=60):
    """Returns {"frames", "old_width_cm", "by_fov": {fov: {"pitch_deg", "height_cm", "x0_cm", "psi_deg", "n"}}}."""
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    video = os.path.join(path, "raw.mp4") if os.path.isdir(path) else path
    cfg, pan, tilt = {}, None, None
    meta = os.path.join(folder, "meta.json")
    if os.path.exists(meta):
        cfg = json.load(open(meta)).get("config", {})
    tel = os.path.join(folder, "telemetry.jsonl")
    if os.path.exists(tel):
        with open(tel) as f:
            first = json.loads(f.readline() or "{}")
        pan, tilt = first.get("pan"), first.get("tilt")
    P0 = chain_params(cfg)
    pan = P0["cam_calib_pan"] if pan is None else float(pan)
    tilt = P0["cam_calib_tilt"] if tilt is None else float(tilt)
    cap = cv2.VideoCapture(video)
    bands = []
    while len(bands) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        b = measure_band(frame)
        if confident(b):
            bands.append(b)
    cap.release()
    out = {"frames": len(bands), "pan": pan, "tilt": tilt, "old_width_cm": None, "by_fov": {}}
    if not bands:
        return out
    old = [band_width_m(camera_at(P0, pan, tilt, *b.size), b) for b in bands]
    old = [w for w in old if w is not None]
    out["old_width_cm"] = round(float(np.median(old)) * 100.0, 1) if old else None
    out["old"] = {"pitch_deg": round(P0["cam_pitch_deg"] + P0["cam_tilt_gain"] * (tilt - P0["cam_calib_tilt"]), 1),
                  "height_cm": P0["cam_height_cm"], "hfov_deg": P0["cam_hfov_deg"]}
    for fov in fovs:
        # the frame's own head pose is taken as the reference pose, so pitch / height are those of THIS view
        P = dict(P0, cam_hfov_deg=float(fov), cam_calib_pan=pan, cam_calib_tilt=tilt)
        sols = [solve_single(b, P, tape_cm) for b in bands[:12]]
        sols = [s for s in sols if s is not None and s.ok]
        if not sols:
            continue
        med = lambda f: float(np.median([f(s) for s in sols]))  # noqa: E731
        out["by_fov"][float(fov)] = {"pitch_deg": round(med(lambda s: s.params["cam_pitch_deg"]), 1),
                                     "height_cm": round(med(lambda s: s.params["cam_height_cm"]), 2),
                                     "x0_cm": round(med(lambda s: s.scene["x0"]) * 100.0, 1),
                                     "psi_deg": round(med(lambda s: s.scene["psi"]), 1), "n": len(sols)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path", help="session folder (raw.mp4 + meta.json + telemetry.jsonl) or a video file")
    ap.add_argument("--tape", type=float, default=5.0, help="tape width in cm")
    ap.add_argument("--fov", type=float, nargs="+", default=[36.0, 52.0, 66.0],
                    help="horizontal fields of view to try (Camera Module 3 at 640x480: 66 = full sensor width, "
                         "52 = 16:9 sensor mode cropped to 4:3, 36 = the cropped 1536x864 sensor mode)")
    a = ap.parse_args()
    r = analyse(a.path, a.tape, a.fov)
    if not r["frames"]:
        print("no frame with a confident straight tape")
        return
    print(f"{r['frames']} frames with a straight tape; head at pan {r['pan']}, tilt {r['tilt']}")
    if r.get("old"):
        print(f"saved calibration of the run: pitch {r['old']['pitch_deg']} deg, lens {r['old']['height_cm']} cm, "
              f"fov {r['old']['hfov_deg']:.0f} deg -> the {a.tape:g} cm tape measures {r['old_width_cm']} cm")
    for fov, v in r["by_fov"].items():
        print(f"  if the field of view is {fov:.0f} deg: camera {v['pitch_deg']} deg down, lens {v['height_cm']} cm "
              f"above the floor, tape {abs(v['x0_cm'])} cm {'right' if v['x0_cm'] > 0 else 'left'} of the lens, "
              f"heading {v['psi_deg']:+.1f} deg")


if __name__ == "__main__":
    main()
