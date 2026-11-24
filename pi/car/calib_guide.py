"""The live pre-check of the calibration dialog: "can I calibrate from what I see now?" ([C], round 5).

Why: the team pressed Start without knowing whether the car saw the tape well enough, waited 30 s, and got
"not saved". The pre-check answers the questions a user can act on, from the live picture, before Start:

    I see the tape      yes / no      a bright band with two straight edges (measure_band, robust mode)
    straight            yes / no      the straight part covers enough of the picture (not a bend, not a stub)
    centred             yes / no      the tape runs under the middle of the picture
    width               N px          how wide the tape is in the picture (bottom / top) and, with a calibration,
                                      in cm against the tape width typed
    sharpness           0..1          the brightness step across the tape's edges (blur, focus, dirty lens)
    glare               %             burnt-out floor (window / ceiling reflections on the glossy floor)
    light               0..255        mean brightness (too dark: noise and blur; too bright: burnt-out tape)
Each item is ok / warn / bad with ONE precise instruction; the verdict is green (go), amber (go, but ...), red (fix
this first). Runs in the vision thread on one frame out of three while the dialog is open (about 5-15 ms on the dev
container for the robust band, about 1 ms for the statistics).
"""
import cv2

from . import tapecal

SMALL_W = 160


def image_stats(frame):
    """Cheap numbers about the picture: mean brightness, burnt-out and black fractions, Laplacian sharpness."""
    h, w = frame.shape[:2]
    sh = max(8, int(round(h * SMALL_W / w)))
    g = cv2.resize(frame, (SMALL_W, sh), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY) if g.ndim == 3 else g
    lower = g[sh // 3:]                                # the floor part (the top may be walls / windows)
    return {"bright": round(float(g.mean()), 1), "burnt": round(float((lower >= 248).mean()), 4),
            "black": round(float((lower <= 12).mean()), 4),
            "lap": round(float(cv2.Laplacian(g, cv2.CV_32F).var()), 1)}


def _item(iid, level, text, fix=""):
    return {"id": iid, "ok": level == "ok", "level": level, "text": text, "fix": "" if level == "ok" else fix}


def precheck(frame, cfg, cam=None, band=None, calibrated=False):
    """The pre-check of one frame. cam: the camera model of this frame (full-frame size) or None; band: an
    already measured robust band (else measured here); calibrated: may the width in cm be trusted?
    Returns {"verdict": "green" | "amber" | "red", "todo", "items", "band" (dict), "stats", ...}."""
    h, w = frame.shape[:2]
    stats = image_stats(frame)
    if band is None:
        band = tapecal.measure_band(frame, robust=True)
    tape_cm = float(cfg["tape_width_cm"])
    items = []
    out = {"stats": stats, "band": None if band is None else band.as_dict(), "width_px": None, "width_cm": None}
    if band is None or band.n < tapecal.MIN_ROWS * 2:
        items.append(_item("tape", "bad", "I see the tape: NO",
                           "Put the car on the tape, pointing along it, tape under the middle of the car; if the tape is "
                           "not in the picture, move the head with the arrows until it is in the lower half."))
    else:
        items.append(_item("tape", "ok", "I see the tape: yes"))
        span = (band.v1 - band.v0) / float(h)
        straight = band.frac >= 0.6 and span >= 0.3
        items.append(_item("straight", "ok" if straight else "bad",
                           f"straight: {'yes' if straight else 'NO'} ({span * 100:.0f} % of the picture height, "
                           f"{band.frac * 100:.0f} % of the band straight)",
                           "The tape bends or is short in the picture: put the car on the straightest piece of tape "
                           "(60 cm or more), or tilt the camera down a little (arrows)."))
        cu = band.centre(band.v1)
        off = (cu - w / 2.0) / w
        items.append(_item("centred", "ok" if abs(off) <= 0.2 else "warn",
                           f"centred: {'yes' if abs(off) <= 0.2 else 'no'} (tape {abs(off) * 100:.0f} % "
                           f"{'right' if off > 0 else 'left'} of the middle)",
                           f"Move the car {'right' if off > 0 else 'left'} so the tape runs under its middle (or pan the "
                           f"head {'right' if off > 0 else 'left'} with the arrows)."))
        wb, wt = band.width_px(band.v1), band.width_px(band.v0)
        out["width_px"] = [round(float(wt), 1), round(float(wb), 1)]
        level, text, fix = "ok", f"width {wb:.0f} px at the bottom, {wt:.0f} px at the top", ""
        if wt < 6.0:
            level, fix = "warn", "The far end of the tape is very thin in the picture: tilt the camera down a little."
        if cam is not None:
            wm = tapecal.band_width_m(cam.for_size(*band.size), band, near=0.65)
            if wm is not None:
                out["width_cm"] = round(wm * 100.0, 2)
                text += f" = {wm * 100:.1f} cm with the current calibration (tape: {tape_cm:g} cm)"
                if calibrated and abs(wm * 100.0 / tape_cm - 1.0) > 0.3:
                    level = "warn"
                    fix = (f"With the current calibration the tape measures {wm * 100:.1f} cm instead of {tape_cm:g} cm: "
                           "check the tape width you typed - or the calibration is wrong (that is what Start fixes).")
        items.append(_item("width", level, text, fix))
        sharp = band.sharp
        lvl = "ok" if sharp >= 0.2 else ("warn" if sharp >= 0.12 else "bad")
        items.append(_item("sharp", lvl, f"sharpness {sharp:.2f} (tape edges; 0.3+ is crisp)",
                           "The tape's edges are blurred: clean the lens, check the focus (Tuning > Camera > Focus: "
                           "about 5-8 for 15 cm), and do not touch the car. A very soft band may also be a reflection."))
        if band.contrast < 25:
            items.append(_item("contrast", "warn", f"the tape is only {band.contrast:.0f} brighter than the floor",
                               "Little contrast: more light on the floor, or lower the exposure if the floor shines."))
    burnt = stats["burnt"]
    lvl = "ok" if burnt <= 0.03 else ("warn" if burnt <= 0.12 else "bad")
    items.append(_item("glare", lvl, f"glare {burnt * 100:.1f} % of the floor burnt out",
                       "Bright reflections on the floor: lower the exposure (Tuning > Camera > EV), close the blinds or "
                       "turn the car so the window is not reflected in front of it."))
    b = stats["bright"]
    lvl = "bad" if b < 40 or b > 215 else ("warn" if b < 60 or b > 190 else "ok")
    items.append(_item("light", lvl, f"light {b:.0f} / 255",
                       "Too dark: switch the room light on (a dark picture is noisy and blurred)." if b < 60 else
                       "Too bright: lower the exposure (Tuning > Camera > EV) or move out of the sun."))
    bad = [i for i in items if i["level"] == "bad"]
    warn = [i for i in items if i["level"] == "warn"]
    out["items"] = items
    out["verdict"] = "red" if bad else ("amber" if warn else "green")
    out["todo"] = (bad or warn)[0]["fix"] if (bad or warn) else "Ready: press Start and do not touch the car."
    return out


__all__ = ["precheck", "image_stats"]
