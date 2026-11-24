"""Camera sources. Picamera2 (CSI Camera Module 3) first, then any OpenCV device.

All sources run a thread that keeps only the newest frame, so a slow consumer
never sees stale images.
"""
import math
import threading
import time
from collections import deque

import cv2
import numpy as np

CAP_W, CAP_H = 640, 480
# picamera2 metadata kept with each frame (short names; values rounded): enough to explain a dark, noisy or
# blurred picture (long exposure = motion blur) without storing the whole metadata dict
META_KEYS = (("ExposureTime", "exposure_us", 0), ("AnalogueGain", "again", 2), ("DigitalGain", "dgain", 2),
             ("Lux", "lux", 0), ("ColourTemperature", "colour_k", 0), ("FocusFoM", "focus_fom", 0),
             ("LensPosition", "lens", 2), ("FrameDuration", "frame_us", 0))


def frame_metadata(md):
    """picamera2 request metadata -> small JSON-able dict (None when there is none)."""
    if not md:
        return None
    out = {}
    for key, short, nd in META_KEYS:
        v = md.get(key)
        if isinstance(v, (int, float)):
            out[short] = round(float(v), nd) if nd else int(round(float(v)))
    return out or None

# [P] round 4: motion blur. On the first real runs (55-65 % power) the tape was smeared over 15-30 pixels: the
# automatic exposure of the Pi camera uses long exposure times indoors (up to the whole frame period, 33 ms).
# How long may the exposure be? The floor right in front of the car (distance Z, camera height H, focal length f
# in pixels) slides through the picture at about f * H * v / Z^2 pixels per second at speed v. With f = 550,
# H = 0.09 m, Z = 0.20 m: 620 px/s at 0.5 m/s, so 3 pixels of blur allow 5 ms; at 1 m/s 2.5 ms.
BLUR_PX_OK = 3.0


def exposure_hint_ms(speed_mps, cam_height_m=0.09, near_m=0.20, focal_px=550.0, blur_px=BLUR_PX_OK):
    """Longest exposure time (ms) that keeps the motion blur of the near floor under `blur_px` pixels at this
    speed (see above). None at standstill (any exposure is fine)."""
    v = abs(float(speed_mps or 0.0))
    if v < 0.02:
        return None
    return 1000.0 * blur_px / (focal_px * cam_height_m * v / near_m ** 2)


def exposure_controls(mode, max_ms):
    """picamera2 controls for the Param `cam_exposure` (None = leave the camera alone).

    normal  nothing is sent: the camera behaves exactly as before (the default: this code could not be tried on
            the car).
    short   the camera's own automatic exposure in its "short" mode (libcamera AeExposureMode = 1): it prefers
            short exposure times and raises the gain instead (a little more noise, less blur). Automatic exposure
            stays on, so the brightness still follows the room.
    sport   the exposure time is FIXED to `cam_exposure_max_ms` (libcamera ExposureTime, microseconds); on the
            Raspberry Pi the gain stays automatic and makes up for it as far as it can - in a dark room the
            picture gets darker and noisier. For the race.
    Going back to normal sends ExposureTime = 0 and AeExposureMode = 0 (libcamera: "automatic" again)."""
    if mode == "short":
        return {"AeEnable": True, "ExposureTime": 0, "AeExposureMode": 1}
    if mode == "sport":
        return {"ExposureTime": int(max(0.2, float(max_ms)) * 1000)}
    return {"AeEnable": True, "ExposureTime": 0, "AeExposureMode": 0}


def to_bgr(frame, mode="grey-auto"):
    """Whatever the camera delivers -> 3-channel BGR, which is what the rest of the code expects.

    A Pi camera gives 3 channels. A USB camera seen through libcamera keeps its native 4:2:2 format
    (2 values per pixel: brightness, and a colour value shared by neighbours), some modes give 4
    channels with an unused one, and a mono sensor gives 1.

    mode (2-channel frames only): "YUYV" / "UYVY" decode the colour. "grey-auto" keeps only the brightness,
    found as the plane that varies most (colour planes barely change), so it works whichever order the
    camera uses. The line follower only needs brightness."""
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    channels = frame.shape[2]
    if channels == 2:
        if mode == "YUYV":
            return cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_YUYV)
        if mode == "UYVY":
            return cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_UYVY)
        sample = frame[::8, ::8]
        plane = 0 if sample[..., 0].std() >= sample[..., 1].std() else 1
        return cv2.cvtColor(np.ascontiguousarray(frame[..., plane]), cv2.COLOR_GRAY2BGR)
    if channels == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


# What each Raspberry Pi camera sensor is (pixel pitch in micrometres, lens focal length in mm), to turn the part
# of the sensor that is really used into a field of view. Real test (18 Nov 2026): the picture covered only ~22 deg
# instead of ~52 deg - picamera2 had chosen a small, CROPPED sensor mode for the 640x480 stream ("zoomed in").
SENSORS = {
    "imx708": (1.4, 4.74),         # Camera Module 3
    "imx708_wide": (1.4, 2.75),    # Camera Module 3 Wide
    "imx708_noir": (1.4, 4.74),
    "imx708_wide_noir": (1.4, 2.75),
    "imx219": (1.12, 3.04),        # Camera Module 2
    "ov5647": (1.4, 3.60),         # Camera Module 1
}


def full_fov_mode(modes, want_w, want_h):
    """Among picamera2's sensor modes, the smallest one that still sees the WHOLE sensor (largest crop) and is at
    least as big as the output. Small modes are often a crop of the centre: a narrow, zoomed-in picture."""
    def area(m):
        c = m.get("crop_limits") or (0, 0, 0, 0)
        return c[2] * c[3]
    if not modes:
        return None
    full = max(area(m) for m in modes)
    wide = [m for m in modes if area(m) >= 0.98 * full]
    wide.sort(key=lambda m: m["size"][0] * m["size"][1])
    big = [m for m in wide if m["size"][0] >= want_w and m["size"][1] >= want_h]
    return (big or wide)[0] if wide else None


def fov_from_crop(model, crop_w_px, crop_h_px, out_w, out_h):
    """Horizontal field of view (deg) of the output picture, from the sensor area it really uses (ScalerCrop, in
    full-resolution sensor pixels) and the sensor's pixel pitch / focal length. None for an unknown sensor."""
    key = str(model or "").lower()
    spec = SENSORS.get(key) or next((v for k, v in SENSORS.items() if key.startswith(k)), None)
    if spec is None or crop_w_px <= 0 or crop_h_px <= 0:
        return None
    pitch_um, f_mm = spec
    # the ISP keeps the output's aspect ratio inside the crop: the used width is limited by the narrower side
    used_w = min(crop_w_px, crop_h_px * out_w / out_h)
    half = used_w * pitch_um / 1000.0 / 2.0
    return round(2.0 * math.degrees(math.atan(half / f_mm)), 1)


class CameraSource(threading.Thread):
    def __init__(self, cfg, kind="auto"):
        super().__init__(daemon=True, name="camera")
        self.cfg = cfg
        self.kind = kind
        self._cond = threading.Condition()
        self._frame = None
        self._ts = 0.0
        self._id = 0
        self._halt = threading.Event()
        self.backend = "none"
        self.error = ""
        self.info = {}       # sensor model, sensor mode, crop and the resulting field of view (picamera2)
        self._metas = deque(maxlen=8)    # (frame id, sensor metadata) of the last frames
        # [E] kind "sim": the simulated car world (car/simcar.py) that renders the frames; ground truth for tests
        self.sim = None
        if kind == "sim":
            from .simcar import SimCar, sim_camera_info
            self.sim = SimCar(track=cfg["sim_track"], cfg=cfg)
            self.info = sim_camera_info(self.sim)

    # -- consumer API ------------------------------------------------------
    def wait_frame(self, last_id, timeout=0.5):
        """Block until a frame newer than last_id exists. Returns (frame, ts, id) or None."""
        with self._cond:
            self._cond.wait_for(lambda: self._id != last_id or self._halt.is_set(), timeout)
            if self._frame is None or self._id == last_id:
                return None
            return self._frame, self._ts, self._id

    def frame_meta(self, frame_id):
        """What the sensor reported for frame `frame_id` (exposure_us, gain, lux, ...), or None (not kept / other
        camera). Only the last few frames are remembered."""
        for fid, md in reversed(list(self._metas)):      # (list() of a deque is atomic: the camera thread appends)
            if fid == frame_id:
                return md
        return None

    def _publish(self, frame, meta=None):
        if self._id == 0:   # one line to help diagnose camera formats
            stds = [round(float(frame[::8, ::8, c].std()), 1) for c in range(frame.shape[2])] if frame.ndim == 3 else []
            print(f"camera frame: shape {frame.shape}, dtype {frame.dtype}, channel std {stds}")
        frame = to_bgr(frame, str(self.cfg["cam_yuv"]))
        with self._cond:
            self._frame, self._ts, self._id = frame, time.time(), self._id + 1
            if meta:
                self._metas.append((self._id, meta))
            self._cond.notify_all()

    def stop(self):
        self._halt.set()
        with self._cond:
            self._cond.notify_all()

    # -- backends ----------------------------------------------------------
    def run(self):
        order = {"auto": ("picamera2", "opencv"), "picamera2": ("picamera2",),
                 "opencv": ("opencv",), "synthetic": ("synthetic",), "sim": ("sim",)}[self.kind]
        for name in order:
            # The Pi camera may be busy for a moment (a previous run still closing): retry before giving up.
            # Falling back to a generic OpenCV capture on a CSI camera gives wrong colours, so it is the last resort.
            attempts = 6 if name == "picamera2" else 1
            for _ in range(attempts):
                try:
                    getattr(self, "_run_" + name)()
                    return
                except ImportError as e:
                    self.error = f"{name}: {e}"
                    break
                except Exception as e:
                    self.error = f"{name}: {e}"
                    print("camera backend failed ->", self.error)
                    if self._halt.wait(1.5):
                        return
        self.backend = "none"

    def _note_crop(self, crop, out_w, out_h):
        try:
            if not crop:
                return
            x, y, w, h = (int(v) for v in crop)
            self.info["scaler_crop"] = [x, y, w, h]
            fov = fov_from_crop(self.info.get("model"), w, h, out_w, out_h)
            self.info["hfov_deg"] = fov
            pa = self.info.get("pixel_array") or []
            if len(pa) == 2 and pa[0]:
                self.info["crop_fraction"] = round(w / pa[0], 3)      # 1.0 = the whole sensor width
            print(f"camera: crop {w}x{h} of {pa} -> horizontal field of view {fov} deg")
        except Exception as e:
            print("camera crop info:", repr(e))

    def _run_picamera2(self):
        from picamera2 import Picamera2
        from libcamera import Transform

        cam = Picamera2()
        try:
            kw = dict(main={"size": (CAP_W, CAP_H), "format": "RGB888"},  # numpy layout is BGR
                      transform=Transform(hflip=bool(self.cfg["cam_hflip"]), vflip=bool(self.cfg["cam_vflip"])))
            mode = None
            if self.cfg["cam_full_fov"]:
                # Ask for a sensor mode that sees the whole sensor (else picamera2 may pick a cropped one).
                try:
                    mode = full_fov_mode(cam.sensor_modes, CAP_W, CAP_H)
                except Exception as e:
                    print("camera: sensor modes unavailable:", repr(e))
            config = None
            if mode is not None:
                for extra in ({"sensor": {"output_size": mode["size"], "bit_depth": mode.get("bit_depth", 10)}},
                              {"raw": {"size": mode["size"]}}):
                    try:
                        config = cam.create_video_configuration(**kw, **extra)
                        break
                    except Exception:
                        config = None
            if config is None:
                config = cam.create_video_configuration(**kw)
            cam.configure(config)
            cam.start()
        except Exception:
            cam.close()            # release the camera, otherwise every retry finds it busy
            raise
        try:
            props = cam.camera_properties
            model = props.get("Model")
            cfg_now = cam.camera_configuration()
            raw = (cfg_now.get("raw") or {}).get("size")
            self.info = {"model": model, "sensor_mode": list(raw) if raw else None,
                         "full_fov_mode": None if mode is None else list(mode["size"]),
                         "pixel_array": list(props.get("PixelArraySize") or [])}
            print(f"camera: {model}, sensor mode {raw} (full-FoV choice {self.info['full_fov_mode']})")
        except Exception as e:
            print("camera info unavailable:", repr(e))
        # Optional controls: a camera that rejects one of them must not stop the video.
        # (USB cameras do not offer all of them, e.g. no frame-rate limits, no autofocus.)
        for controls in ({"FrameDurationLimits": (33333, 33333)},                               # 30 fps
                         {"AfMode": 0, "LensPosition": float(self.cfg["lens_position"])},       # Module 3 focus
                         {"ExposureValue": float(self.cfg["cam_ev"])}):
            try:
                cam.set_controls(controls)
            except Exception as e:
                print("camera control ignored:", controls, repr(e))
        self.backend = "picamera2"
        self.error = ""
        ev, n = float(self.cfg["cam_ev"]), 0
        expo = ("normal", 0.0)     # [P] nothing is sent while the Param stays "normal" (the default)
        try:
            while not self._halt.is_set():
                # one request gives the picture AND what the sensor did for it (exposure, gain, light level):
                # the session recordings keep these, so a dark / blurred frame can be explained afterwards
                req = cam.capture_request()
                try:
                    arr = req.make_array("main")
                    try:
                        md = req.get_metadata()
                    except Exception:
                        md = None
                finally:
                    req.release()
                self._publish(arr, frame_metadata(md))
                if n == 3 and md:                  # the crop the ISP really uses -> real field of view
                    self._note_crop(md.get("ScalerCrop"), arr.shape[1], arr.shape[0])
                n += 1
                if n % 15 == 1:    # [P] exposure mode changed (Param cam_exposure / cam_exposure_max_ms)
                    want = (str(self.cfg["cam_exposure"]), float(self.cfg["cam_exposure_max_ms"]))
                    if want != expo:
                        expo = want
                        try:
                            cam.set_controls(exposure_controls(*want))
                        except Exception as e:      # a camera that refuses must keep filming
                            print("camera exposure control ignored:", repr(e))
                if n % 15 == 0 and float(self.cfg["cam_ev"]) != ev:   # exposure slider moved
                    ev = float(self.cfg["cam_ev"])
                    try:
                        cam.set_controls({"ExposureValue": ev})
                    except Exception:
                        pass
        finally:
            cam.stop()
            cam.close()

    def _run_opencv(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("no camera at index 0")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_H)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.backend = "opencv"
        try:
            while not self._halt.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                self._publish(frame)
        finally:
            cap.release()

    def _run_sim(self):
        """[E] The simulated car's camera (car/simcar.py): frames rendered from the car's pose and head."""
        from .simcar import run_camera
        run_camera(self, self.sim)

    def _run_synthetic(self):
        """Development only: a white tape curve scrolling over a grey floor."""
        self.backend = "synthetic"
        t0 = time.time()
        ys = np.arange(CAP_H)
        while not self._halt.is_set():
            t = time.time() - t0
            img = np.full((CAP_H, CAP_W, 3), (62, 66, 70), np.uint8)
            noise = np.random.randint(-8, 8, (CAP_H, CAP_W, 1), dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            xs = CAP_W / 2 + 130 * np.sin((ys / CAP_H) * 3.2 + t * 0.9) * (1 - ys / CAP_H * 0.35)
            pts = np.stack([xs, ys], 1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, (235, 235, 235), 34, cv2.LINE_AA)
            self._publish(img)
            time.sleep(1 / 30)
