"""'Check my setup': a self-test of the camera, the picture, the tape, the calibration and the servos ([C], round 5).

Why: the team reports that "it does not work as intended" without data. Most of the failures we can imagine are
set-up problems the car can detect by itself in a few seconds: a cropped camera mode (22 deg instead of 54), a dark
or blurred picture, a long exposure (motion blur), the tape not seen or measured at the wrong width, a calibration
that never ran / scored low / was flagged while driving / is old, a servo turning the other way than the calibration
says (horn put back reversed, pan and tilt cables swapped), and motors turning backwards. Each check gives ok /
warn / fail and WHAT TO DO.

Message {"t": "self_test"} starts it ({"motors": true, "wheels_off": true} adds the motor kick test: only after the
user confirmed that the wheels are off the ground). The result is in snapshot()["self_test"] and an event; the last
result is saved into the next autopilot session's meta.json ("self_test") and, with Param calib_log, in a log
folder (car/calib_log.py, kind "selftest") with the pictures taken.

Like the calibration it is a small generator script advanced once per control tick (never blocks the 50 Hz loop);
the image work (one robust band measurement) runs in a worker thread. It never runs with the autopilot on or
during a calibration; the head goes back where it was.
"""
import threading
import time

import cv2
import numpy as np

from . import calib_guide, tapecal
from .camera_pose import camera_at

SERVO_STEP = (6.0, 5.0)        # pan, tilt test moves (servo degrees)
SETTLE_S = 0.5
KICK_S = 0.5
KICK_THROTTLE = 0.35
SMALL_W = 160
OLD_DAYS = 14


def _item(iid, name, state, text, fix=""):
    return {"id": iid, "name": name, "state": state, "text": text, "fix": fix if state in ("warn", "fail", "ask") else ""}


def _grey(frame):
    h = max(8, int(round(frame.shape[0] * SMALL_W / frame.shape[1])))
    g = cv2.resize(frame, (SMALL_W, h), interpolation=cv2.INTER_AREA)
    return (cv2.cvtColor(g, cv2.COLOR_BGR2GRAY) if g.ndim == 3 else g).astype(np.float32)


def expected_shift(cfg, a, b, size=(640, 480)):
    """Where the picture should move (small-picture pixels, dx, dy) when the head goes from servo pose a to b,
    according to the calibration: the floor point seen at 3/4 of the picture height in pose a, seen from pose b."""
    w, h = size
    ca, cb = camera_at(cfg, *a, w, h), camera_at(cfg, *b, w, h)
    X, Z = ca.pixel_to_ground(np.array([w / 2.0]), np.array([0.75 * h]))
    if not (np.isfinite(X[0]) and np.isfinite(Z[0])):
        return None
    uv = cb.ground_to_pixel(X, Z)[0]
    s = SMALL_W / float(w)
    return float((uv[0] - w / 2.0) * s), float((uv[1] - 0.75 * h) * s)


def judge_shift(axis, expected, measured, resp):
    """ok / warn / fail and the text of one servo-direction check."""
    name = "pan" if axis == "pan" else "tilt"
    if expected is None:
        return "warn", f"{name}: could not predict the motion (calibration?)", "Run Calibrate camera, then this test."
    ex, ey = expected
    dx, dy = measured
    main_e, main_m = (ex, dx) if axis == "pan" else (ey, dy)
    other_m = dy if axis == "pan" else dx
    if resp < 0.03:
        return "warn", f"{name}: the picture has too little texture to see it move", \
               "Point the camera at the tape (or something with texture) and run the test again."
    if abs(main_m) < 0.3 * abs(main_e) and abs(other_m) < 0.3 * abs(main_e):
        return "fail", f"{name} servo: the picture did not move ({main_m:+.1f} px, expected {main_e:+.1f})", \
               f"The {name} servo did not turn: check its cable (SERVO{'2' if axis == 'pan' else '3'}), the battery " \
               f"and that the horn is tight."
    if abs(other_m) > 1.5 * abs(main_m) + 1.0:
        return "fail", f"{name} servo: the picture moved {'up/down' if axis == 'pan' else 'sideways'} instead", \
               "The pan and tilt servo cables are probably swapped on the shield (pan = SERVO2, tilt = SERVO3)."
    if main_m * main_e < 0:
        return "fail", f"{name} servo turns the other way than the calibration says (picture moved " \
                       f"{main_m:+.1f} px, expected {main_e:+.1f})", \
               f"The {name} horn or servo was put back the other way since the calibration: run Calibrate camera " \
               f"again (it measures the direction). To make the pad intuitive, tick / untick Reverse {name} first."
    return "ok", f"{name} servo turns the expected way ({main_m:+.1f} px, expected {main_e:+.1f})", ""


class SelfTest:
    def __init__(self, core):
        self.core = core
        self.cfg = core.cfg
        self._gen = None
        self.now = time.time()
        self.phase = ""
        self.progress = 0.0
        self.items = []
        self.result = None           # the last finished test (snapshot)
        self.last = None             # a compact copy for the next session's meta.json
        self._home = None
        self._run = None             # calibration log run
        self._drive_until = 0.0

    # ------------------------------------------------------------------ messages / state
    @property
    def running(self):
        return self._gen is not None

    def handle(self, msg):
        t = msg.get("t")
        if t == "self_test":
            self.start(msg)
            return True
        if t == "self_test_cancel":
            self.cancel("cancelled")
            return True
        if self.running and t == "drive" and self._drive_until:
            msg["throttle"], msg["steer"], msg["nitro"], msg["diff"] = 0.0, 0.0, False, False
        if self.running and t in ("cam", "cam_rate", "cam_preset"):
            return True                      # the test moves the head itself
        return False

    def start(self, msg):
        core = self.core
        if self.running:
            return False
        if core.mode == "auto":
            core._event("blocked", "Switch the autopilot off before 'Check my setup'.", "warn")
            return False
        if getattr(core, "calib", None) is not None and core.calib.running:
            core._event("blocked", "A calibration is running: wait for it (or cancel it) first.", "warn")
            return False
        motors = bool(msg.get("motors"))
        if motors and not msg.get("wheels_off"):
            core._event("blocked", "Motor test: put the car on a box (wheels off the ground) and confirm.", "warn")
            motors = False
        self.items, self.phase, self.progress = [], "starting", 0.0
        self._home = (core.pan_t, core.tilt_t)
        self._gen = self._script(motors)
        return True

    def cancel(self, why="cancelled"):
        if not self.running:
            return
        self._gen = None
        self._stop_motors()
        if self._home is not None:
            self.core.pan_t, self.core.tilt_t = self._home
            self.core._clamp_cam()
        self.items.append(_item("cancel", "Test", "warn", f"stopped: {why}", "Run it again."))
        self._finish()

    def tick(self, now):
        self.now = now
        if not self.running:
            return
        core = self.core
        if core.mode == "auto" or core.estop or not core.link_ok:
            self.cancel("autopilot, emergency stop or console disconnected")
            return
        if self._drive_until:
            if now < self._drive_until:
                core.drive = {"throttle": KICK_THROTTLE, "steer": 0.0, "nitro": False, "diff": False, "ts": now}
            else:
                self._stop_motors()
        try:
            next(self._gen)
        except StopIteration:
            self._gen = None
            self._finish()
        except Exception as e:                  # a bug must not stop the control loop
            print("self-test error:", repr(e))
            self._gen = None
            self._stop_motors()
            self.items.append(_item("error", "Test", "fail", f"internal error {e!r}", "Send the calibration log."))
            self._finish()

    def _stop_motors(self):
        if self._drive_until:
            self._drive_until = 0.0
            self.core.drive = {"throttle": 0.0, "steer": 0.0, "nitro": False, "diff": False, "ts": 0.0}

    def snapshot(self):
        if self.running:
            return {"running": True, "phase": self.phase, "progress": round(self.progress, 2), "items": list(self.items)}
        return self.result

    def _finish(self):
        counts = {s: sum(i["state"] == s for i in self.items) for s in ("ok", "warn", "fail", "ask", "info")}
        todo = [i for i in self.items if i["state"] in ("fail", "warn") and i["fix"]]
        verdict = ("All good." if not todo else
                   f"{counts['fail']} problem(s), {counts['warn']} warning(s). First: {todo[0]['fix']}")
        self.result = {"running": False, "t": round(self.now, 1), "items": list(self.items), "summary": counts,
                       "verdict": verdict, "log": None if self._run is None else self._run.name}
        self.last = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "summary": counts, "verdict": verdict,
                     "items": [{k: i[k] for k in ("id", "state", "text")} for i in self.items]}
        self.phase, self.progress = "", 1.0
        if self._run is not None:
            self._run.finish({"kind": "selftest", "items": self.items, "summary": counts, "verdict": verdict})
            self._run = None
        self.core._event("selftest", "Check my setup: " + verdict, "info" if not todo else "warn")

    # ------------------------------------------------------------------ helpers ("yield" = one control tick)
    def _fresh(self, after, timeout=2.0):
        """The newest frame taken after time `after` (and its result), or (None, None)."""
        t_end = self.now + timeout
        while True:
            vis = self.core.vision
            res, frame = vis.result, getattr(vis, "frame", None)
            if frame is not None and res is not None and res.ts >= after:
                return frame, res
            if self.now > t_end:
                return None, None
            yield

    def _job(self, fn):
        box = {}

        def work():
            try:
                box["out"] = fn()
            except Exception as e:
                box["err"] = e
        th = threading.Thread(target=work, daemon=True, name="selftest")
        th.start()
        while th.is_alive():
            yield
        if "err" in box:
            raise box["err"]
        return box["out"]

    def _move(self, pan, tilt):
        core = self.core
        core.pan_t, core.tilt_t = float(pan), float(tilt)
        core._clamp_cam()
        while abs(core.pan - core.pan_t) > 0.01 or abs(core.tilt - core.tilt_t) > 0.01:
            yield
        t_end = self.now + SETTLE_S + float(self.cfg["cam_servo_lag_s"])
        while self.now < t_end:
            yield
        return core.pan, core.tilt

    # ------------------------------------------------------------------ the checks
    def _script(self, motors):
        core, cfg = self.core, self.cfg
        cam_src = core.camera
        info = dict(getattr(cam_src, "info", None) or {})
        if cfg["calib_log"] and getattr(core, "calib", None) is not None:
            self._run = core.calib.log.begin("selftest", {"camera_backend": getattr(cam_src, "backend", None),
                                                          "camera_info": info, "config": cfg.as_dict(),
                                                          "motors": motors})
        add = self.items.append
        # -- 1. camera ------------------------------------------------------------------------------------------
        self.phase, self.progress = "camera", 0.05
        backend = getattr(cam_src, "backend", "none")
        res0 = core.vision.result
        frames_arrive = getattr(core.vision, "frame", None) is not None and res0 is not None and self.now - res0.ts < 2.0
        if backend == "none" and frames_arrive:
            backend = "unknown source"                  # (simulator / replay: frames arrive without a camera thread)
        if backend == "none":
            add(_item("camera", "Camera", "fail", f"no camera ({getattr(cam_src, 'error', '') or 'not started'})",
                      "Check the camera's ribbon cable (blue side to the black clip), then restart the car."))
        else:
            fov, crop = info.get("hfov_deg"), info.get("crop_fraction")
            text = f"{backend}: {info.get('model') or 'model unknown'}" + (f", field of view {fov:.0f} deg" if fov else "") \
                + (f", {crop * 100:.0f} % of the sensor width" if crop else "")
            if crop is not None and crop < 0.9:
                add(_item("camera", "Camera", "warn", text + " (CROPPED: zoomed in)",
                          "The picture uses only part of the sensor: turn on Tuning > Camera > 'Pi camera: use the whole "
                          "sensor' and restart the car (then recalibrate)." if not cfg["cam_full_fov"] else
                          "The camera still crops although 'use the whole sensor' is on: send us the server log line "
                          "'camera: ... crop ...'."))
            elif backend in ("synthetic", "sim", "unknown source"):
                add(_item("camera", "Camera", "info", text + " (simulated camera)"))
            else:
                add(_item("camera", "Camera", "ok", text))
            if fov and cfg["cam_calibrated"] and int(cfg["cam_calib_quality"]) > 0 \
                    and abs(float(cfg["cam_hfov_deg"]) - float(fov)) > 4.0:
                add(_item("fov", "Field of view", "warn", f"the calibration says {float(cfg['cam_hfov_deg']):.0f} deg, the "
                          f"sensor {fov:.0f} deg", "The camera mode (or lens) changed since the calibration: run "
                          "Calibrate camera again."))
        # -- 2. picture -----------------------------------------------------------------------------------------
        self.phase, self.progress = "picture", 0.15
        frame, res = yield from self._fresh(self.now - 0.05)
        if frame is None:
            add(_item("picture", "Picture", "fail", "no picture from the camera", "Check the camera and restart the car."))
        else:
            st = calib_guide.image_stats(frame)
            b = st["bright"]
            state = "fail" if b < 40 or b > 215 else ("warn" if b < 60 or b > 190 else "ok")
            add(_item("light", "Brightness", state, f"mean brightness {b:.0f} / 255",
                      "Too dark: more light on the floor (noise, blur)." if b < 60 else
                      "Too bright: lower Tuning > Camera > EV, or move out of the sun."))
            burnt = st["burnt"]
            add(_item("glare", "Glare", "ok" if burnt <= 0.03 else ("warn" if burnt <= 0.12 else "fail"),
                      f"{burnt * 100:.1f} % of the floor burnt out", "Bright reflections on the floor: lower the "
                      "exposure (EV), close the blinds or turn the car."))
            md = cam_src.frame_meta(res.frame_id) if hasattr(cam_src, "frame_meta") else None
            if md and md.get("exposure_us"):
                ms = md["exposure_us"] / 1000.0
                add(_item("exposure", "Exposure", "ok" if ms <= 12 else "warn", f"exposure {ms:.1f} ms, gain "
                          f"{md.get('again', '?')}", "Long exposure: the picture smears when the car moves. Try "
                          "Tuning > Camera > exposure 'short', or more light."))
            fps = float(getattr(core.vision, "fps", 0.0) or 0.0)
            if fps and fps < 8:
                add(_item("fps", "Frame rate", "warn", f"{fps:.0f} frames per second", "The vision is slow: close "
                          "other camera views, use the 'tape' detector, check the CPU temperature."))
            if self._run is not None:
                self._run.frame("picture.jpg", frame)
        # -- 3. tape --------------------------------------------------------------------------------------------
        self.phase, self.progress = "tape", 0.3
        band = None
        if frame is not None:
            band = yield from self._job(lambda: tapecal.measure_band(frame, robust=True))
        tape_cm = float(cfg["tape_width_cm"])
        if band is None or band.n < 2 * tapecal.MIN_ROWS:
            add(_item("tape", "Tape", "warn", "no straight tape in view",
                      "Put the car on a straight piece of tape (pointing along it) to check its width and the servos."))
        else:
            pose = res.debug.get("cam") if res.debug else None
            wm = tapecal.band_width_m(pose.for_size(*band.size), band, near=0.65) if pose is not None else None
            sharp = f", edge sharpness {band.sharp:.2f}"
            if not cfg["cam_calibrated"] or not int(cfg["cam_calib_done"]):
                add(_item("tape", "Tape", "info", f"tape seen ({band.width_px(band.v1):.0f} px wide at the bottom{sharp}); "
                          "its width in cm means nothing before a calibration"))
            elif wm is None:
                add(_item("tape", "Tape", "warn", f"tape seen ({band.width_px(band.v1):.0f} px wide at the bottom{sharp}) "
                          "but not measurable with the current geometry (it lies above its horizon)",
                          "The calibration is far off: run Calibrate camera."))
            else:
                r = wm * 100.0 / tape_cm
                state = "ok" if abs(r - 1) <= 0.15 else ("warn" if abs(r - 1) <= 0.3 else "fail")
                add(_item("tape", "Tape", state, f"tape measures {wm * 100:.1f} cm (setting: {tape_cm:g} cm){sharp}",
                          "The calibration does not measure the tape right: check the tape width setting (ruler), "
                          "then run Calibrate camera (or Recalibrate if the camera was taken off)."))
            if band.sharp < 0.15:
                add(_item("blur", "Sharpness", "warn", f"the tape's edges are blurred (sharpness {band.sharp:.2f})",
                          "Clean the lens and check the focus (Tuning > Camera > Focus)."))
        # -- 4. calibration -------------------------------------------------------------------------------------
        self.phase, self.progress = "calibration", 0.4
        q, tcal = int(cfg["cam_calib_quality"]), int(cfg["cam_calib_time"])
        watch = core.calib.watch.snapshot() if getattr(core, "calib", None) is not None else {}
        if not cfg["cam_calibrated"] or not int(cfg["cam_calib_done"]):
            add(_item("calib", "Calibration", "fail", "the camera was never calibrated on this car",
                      "Calibrate camera (the dialog's pre-check tells you when the car is ready)."))
        else:
            age = (time.time() - tcal) / 86400.0 if tcal > 0 else None
            text = f"calibrated, quality {q}/100" if q > 0 else "calibrated with the manual steps"
            text += "" if age is None else (f", {age:.0f} days ago" if age >= 1 else ", today")
            state, fix = "ok", ""
            if 0 < q < 50:
                state, fix = "warn", "Low quality: run Calibrate camera again (look at the pre-check first)."
            if age is not None and age > OLD_DAYS:
                state, fix = "warn", "An old calibration: if the camera was taken off since, press Recalibrate."
            if watch.get("state") == "suspect":
                state = "fail"
                fix = (f"While driving the tape measured {watch.get('width_cm')} cm: the camera moved. Press Recalibrate "
                       "(camera remounted).")
            add(_item("calib", "Calibration", state, text, fix))
        # -- 5. servo directions --------------------------------------------------------------------------------
        if frame is not None:
            for k, axis in enumerate(("pan", "tilt")):
                self.phase, self.progress = f"{axis} servo", 0.5 + 0.15 * k
                a = yield from self._move(*self._home)
                f0, _ = yield from self._fresh(self.now)
                lo, hi = float(cfg[f"cam_{axis}_min"]), float(cfg[f"cam_{axis}_max"])
                cur = a[0] if axis == "pan" else a[1]
                step = SERVO_STEP[k] if cur + SERVO_STEP[k] <= hi else -SERVO_STEP[k]
                if not lo <= cur + step <= hi:
                    add(_item(axis, f"{axis.capitalize()} servo", "warn", f"{axis}: no room to move",
                              "Move the head to the middle of its range and run again."))
                    continue
                b = yield from self._move(*((a[0] + step, a[1]) if axis == "pan" else (a[0], a[1] + step)))
                f1, _ = yield from self._fresh(self.now)
                if f0 is None or f1 is None:
                    add(_item(axis, f"{axis.capitalize()} servo", "warn", f"{axis}: no picture", "Check the camera."))
                    continue
                g0, g1 = _grey(f0), _grey(f1)
                (dx, dy), resp = cv2.phaseCorrelate(g0, g1, cv2.createHanningWindow(g0.shape[::-1], cv2.CV_32F))
                exp = expected_shift(cfg, a, b, (f0.shape[1], f0.shape[0]))
                state, text, fix = judge_shift(axis, exp, (dx, dy), resp)
                add(_item(axis, f"{axis.capitalize()} servo", state, text, fix))
                if self._run is not None:
                    self._run.frame(f"{axis}_before.jpg", f0)
                    self._run.frame(f"{axis}_after.jpg", f1)
            yield from self._move(*self._home)
        # -- 6. motors (only when the user confirmed the wheels are off the ground) -----------------------------
        if motors:
            self.phase, self.progress = "motors: kick forward", 0.85
            self._drive_until = self.now + KICK_S
            while self._drive_until:
                yield
            t_end = self.now + 0.3                 # let the wheels spin down before saying "done"
            while self.now < t_end:
                yield
            add(_item("motors", "Motors", "ask", f"both wheels were driven forward for {KICK_S:.1f} s "
                      f"(start kick {int(cfg['start_kick_pct'])} %)",
                      "Did BOTH rear wheels turn FORWARD (towards the camera side)? Backwards: tick Speed > Reverse "
                      "motor direction. One did not turn: check its cable and the battery."))
        else:
            add(_item("motors", "Motors", "skip", "not tested (tick 'test the motors' with the wheels off the ground)"))
        self.progress = 1.0


__all__ = ["SelfTest", "expected_shift", "judge_shift"]
