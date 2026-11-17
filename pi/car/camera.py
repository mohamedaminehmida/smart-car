"""Camera sources. Picamera2 (CSI Camera Module 3) first, then any OpenCV device.

All sources run a thread that keeps only the newest frame, so a slow consumer
never sees stale images.
"""
import math
import threading
import time

import cv2
import numpy as np

CAP_W, CAP_H = 640, 480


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

    # -- consumer API ------------------------------------------------------
    def wait_frame(self, last_id, timeout=0.5):
        """Block until a frame newer than last_id exists. Returns (frame, ts, id) or None."""
        with self._cond:
            self._cond.wait_for(lambda: self._id != last_id or self._halt.is_set(), timeout)
            if self._frame is None or self._id == last_id:
                return None
            return self._frame, self._ts, self._id

    def _publish(self, frame):
        if self._id == 0:   # one line to help diagnose camera formats
            stds = [round(float(frame[::8, ::8, c].std()), 1) for c in range(frame.shape[2])] if frame.ndim == 3 else []
            print(f"camera frame: shape {frame.shape}, dtype {frame.dtype}, channel std {stds}")
        frame = to_bgr(frame, str(self.cfg["cam_yuv"]))
        with self._cond:
            self._frame, self._ts, self._id = frame, time.time(), self._id + 1
            self._cond.notify_all()

    def stop(self):
        self._halt.set()
        with self._cond:
            self._cond.notify_all()

    # -- backends ----------------------------------------------------------
    def run(self):
        order = {"auto": ("picamera2", "opencv"), "picamera2": ("picamera2",),
                 "opencv": ("opencv",), "synthetic": ("synthetic",)}[self.kind]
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

    def _run_picamera2(self):
        from picamera2 import Picamera2
        from libcamera import Transform

        cam = Picamera2()
        try:
            config = cam.create_video_configuration(
                main={"size": (CAP_W, CAP_H), "format": "RGB888"},  # numpy layout is BGR
                transform=Transform(hflip=bool(self.cfg["cam_hflip"]),
                                    vflip=bool(self.cfg["cam_vflip"])),
            )
            cam.configure(config)
            cam.start()
        except Exception:
            cam.close()            # release the camera, otherwise every retry finds it busy
            raise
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
        try:
            while not self._halt.is_set():
                self._publish(cam.capture_array())
                n += 1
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
