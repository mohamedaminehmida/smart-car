"""Car brain: vision thread, 50 Hz control loop, safety rules and UI message handling."""
import os
import threading
import time
from collections import deque

import cv2

from .camera import CameraSource
from .config import Config, params_for_ui
from .cpu_timing import Laps
from .controller import AutoOutput, PathFollower, SteeringController, clamp, line_length
from .drive import StartAssist, apply_balance, lift_stall, mix_differential, vector_torque
from .arrows import find_arrow
from .gaze import GazeController
from .kart import KartMode
from .lights import COLORS, USER_MODES, Lights
from .maneuvers import Maneuvers       # [M] go around an obstacle, join a line
from .ground_motion import MotionHistory
from .odometry import DriveCalibrator, VisualOdometry, telemetry as vodo_telemetry
from .perception import Perception
from .pilots import ModelBank
from .ranging import ObstacleView, SonicSensor, fuse, sonic_coverage_m, speed_limit
from .safety import safety_profile
from .tracking import apply_head_request, pose_spread_deg
from .camera_pose import ServoHistory, pose_to_servo, servo_to_pose
from .calibration import BIT as CALIB_BIT, Calibration
from .selftest import SelfTest       # [C] "Check my setup"
from .sound import SONGS, Sound
from .tracker import LineTracker, TrackResult
from .session_log import SessionRecorder
from .presets import PresetManager

VIEWS = ("raw", "overlay", "mask", "pipeline")
LINK_TIMEOUT_S = 0.8      # no message from the UI for this long = link lost
DRIVE_TIMEOUT_S = 0.4     # manual command older than this counts as released
RESULT_MAX_AGE_S = 0.5    # a vision result older than this is not trusted
REC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "recordings")
REC_MAX_S = 600           # a recording stops by itself after 10 minutes (SD card space)
REC_FPS = 10
OBSTACLE_EVERY = 3        # camera obstacle detection on one frame out of N (CPU on the Pi)
CLEAR_S = 1.0             # an obstacle must be gone this long before the autopilot drives on
LOOK_SETTLE_S, LOOK_S = 0.35, 0.8   # head-mounted sensor: raise the head, wait, measure, look down again
LOOK_FREE_M = 0.5         # ... nothing nearer than this straight ahead: the camera saw something flat
IGNORE_FLAT_S = 4.0       # then camera obstacles are ignored for this long (time to drive past it)
CAM_SLEW_DEG_S = 240.0
READY_OFFSET_M = 0.15     # to start the autopilot the line must be under the car, within this distance of its axis ...
READY_ANGLE_DEG = 50      # ... roughly along it ...
READY_LINE_M = 0.20       # ... at least this long ...
READY_STEADY_S = 0.4      # ... and seen like that without a break for this long
ARM_S = 4.0               # autopilot asked off the Line view: the head moves there, the start waits this long


def _num(msg, key, default=0.0):
    try:
        return float(msg.get(key, default))
    except (TypeError, ValueError):
        return default


class Vision(threading.Thread):
    def __init__(self, camera, cfg):
        super().__init__(daemon=True, name="vision")
        self.camera, self.cfg = camera, cfg
        self.perception = Perception(cfg)
        self.result = TrackResult()
        self.frame = None
        self.fps = 0.0
        self.proc_ms = 0.0
        self.latency_ms = 0.0
        self._subs = {v: 0 for v in VIEWS}
        self._jpegs = {v: (None, -1) for v in VIEWS}
        self._lock = threading.Lock()
        self._alive = True
        self._rec = None          # (cv2.VideoWriter, path, start time, frames, last write time)
        self.sessions = None      # SessionRecorder, set by CarCore
        self.arrow_scan = False   # [M] set by car/maneuvers.py while it reads an obstacle: frames are searched for an arrow

    # -- recording the raw camera (training data for tools/tape_label.py) -------------------------------
    def start_recording(self, folder=REC_DIR):
        if self._rec is not None:
            return self._rec[1]
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, time.strftime("rec-%Y%m%d-%H%M%S.mp4"))
        self._rec = [None, path, time.time(), 0, 0.0]
        return path

    def stop_recording(self):
        rec, self._rec = self._rec, None
        if rec is not None and rec[0] is not None:
            rec[0].release()
        return rec

    def recording(self):
        r = self._rec
        return None if r is None else {"file": os.path.basename(r[1]), "secs": round(time.time() - r[2]),
                                       "frames": r[3]}

    def _record(self, frame, now):
        rec = self._rec
        if rec is None or now - rec[4] < 1.0 / REC_FPS - 1e-3:
            return
        if now - rec[2] > REC_MAX_S:
            self.stop_recording()
            return
        try:
            if rec[0] is None:
                h, w = frame.shape[:2]
                rec[0] = cv2.VideoWriter(rec[1], cv2.VideoWriter_fourcc(*"mp4v"), REC_FPS, (w, h))
            rec[0].write(frame)
            rec[3] += 1
            rec[4] = now
        except cv2.error as e:     # a full SD card must not kill the vision thread
            print("record error:", repr(e))
            self._rec = None

    def subscribe(self, view, delta):
        with self._lock:
            self._subs[view] = max(0, self._subs[view] + delta)

    def jpeg(self, view):
        return self._jpegs[view]

    def stop(self):
        self._alive = False

    def run(self):
        last_id = -1
        self._last_t = time.time()
        while self._alive:
            got = self.camera.wait_frame(last_id, 0.5)
            if got is None:
                continue
            frame, ts, last_id = got
            self.step(frame, ts, last_id)

    def step(self, frame, ts, last_id):
        """Everything the vision thread does with one camera frame. [E] A method of its own so the simulator
        (car/simcar.py SimStepper) can run the real vision step in simulated time, without the thread."""
        t0 = time.time()
        laps = Laps()                                 # [P3] CPU per stage (res.debug["ms"], tools/bench_cpu.py)
        # === [A] hook: visual odometry on the new frame (Vision thread) ===
        vodo = getattr(self, "vodo", None)            # set by CarCore ([A] init)
        if vodo is not None:
            try:
                vodo.process(frame, ts, self.perception)
            except Exception as e:     # a speed-measurement bug must never stop the line detection
                print("odometry error:", repr(e))
        laps.lap("odometry")
        try:
            res = self.perception.process(frame, ts, last_id)
        except Exception as e:  # a detector bug must not freeze the video: report "no line"
            print("vision error:", repr(e))
            res = TrackResult(ts=ts, frame_id=last_id, reason="vision error")
        laps.lap("perception")
        if self.cfg["obstacle_camera"]:
            try:
                if last_id % OBSTACLE_EVERY == 0:
                    self.perception.obstacles(frame, res, t0)
                else:                                  # in between: keep the last camera obstacle
                    res.obstacle = self.result.obstacle
                    res.debug["obstacles"] = self.result.debug.get("obstacles")
            except Exception as e:
                print("obstacle error:", repr(e))
            laps.lap("obstacles")
        if self.arrow_scan:                            # [M] only while a manoeuvre reads an obstacle (~2 ms)
            try:
                res.arrow, res.arrow_checked = find_arrow(frame), True
            except Exception as e:
                print("arrow error:", repr(e))
            laps.lap("arrow")
        self.result, self.frame = res, frame
        self._record(frame, t0)
        # === [D] hook: autopilot session recorder gets (frame, res) here ===
        if self.sessions is not None:
            self.sessions.on_frame(frame, res, t0)     # never blocks: queues (or drops) the frame
        laps.lap("sessions")
        for view in VIEWS:
            if self._subs[view]:
                self._encode(view, frame, res, last_id, laps)
        if res.debug is not None:
            res.debug.setdefault("ms", {}).update({k: v for k, v in laps.items() if k != "perception"})
        now = time.time()
        self.proc_ms = 0.9 * self.proc_ms + 0.1 * (now - t0) * 1000
        self.latency_ms = 0.9 * self.latency_ms + 0.1 * (now - ts) * 1000
        self.fps = 0.9 * self.fps + 0.1 / max(now - getattr(self, "_last_t", now), 1e-3)
        self._last_t = now
        return res

    def _encode(self, view, frame, res, fid, laps=None):
        try:
            img = self.perception.render(view, frame, res)
        except Exception as e:  # e.g. a view of a frame that had no detection
            print("render error:", view, repr(e))
            img = frame
        if laps is not None:
            laps.lap("draw_" + view)
        try:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 78])
        except cv2.error as e:   # a frame that cannot be encoded must never kill the vision thread
            print("encode error:", view, repr(e))
            return
        if ok:
            self._jpegs[view] = (buf.tobytes(), fid)
        if laps is not None:
            laps.lap("jpeg_" + view)


class CarCore:
    def __init__(self, config_path, hardware, camera_kind="auto"):
        self.cfg = Config(config_path)
        self.hw = hardware
        self.camera = CameraSource(self.cfg, camera_kind)
        self.vision = Vision(self.camera, self.cfg)
        self.sound = Sound(hardware)
        self.lights = Lights(hardware)
        self.kart = KartMode(self.sound, self.lights)
        self.ctrl = SteeringController()   # "simple" detector
        self.pilot = PathFollower()        # metric detectors: "tape" (default) and "birdseye"
        self.plan = {}
        self.sonic = SonicSensor(hardware, self.cfg)
        self.obstacle = ObstacleView()
        self.blocked = False      # autopilot waiting in front of an obstacle
        self._clear_since = None
        self._look = None         # head raised to check a camera-only obstacle with the sensor
        self._ignore_cam_until = 0.0
        self._checked_until = 0.0     # a camera obstacle confirmed by the sensor is not checked again before
        self._obst_memo = None        # [M] (time, odometer m, distance m) of an obstacle the sensor confirmed right here

        self.mode = "manual"
        self.estop = False
        self.link_ok = False
        self.clients = []
        self.driver = None
        self._client_seq = 0
        self.last_client = 0.0
        self._link_was_ok = False

        self.drive = {"throttle": 0.0, "steer": 0.0, "nitro": False, "diff": False, "ts": 0.0}
        self.speed = 0.0          # signed percent actually applied
        self.wheels = (0.0, 0.0)  # left / right wheel percent actually commanded
        self.steer = 0.0          # -1..1 actually applied
        self.nitro_active = False
        self.diff_active = False   # hold-to-drift: differential steering on top of the servo
        self.line_usable = False   # the pilot would accept the current detection
        self.line_ready = False    # a steady, centred line: the autopilot may start
        self._auto_arm = None      # seconds left: the autopilot was asked while the head was off the Line view
        self._ready_since = None
        self.auto_state = "idle"

        self.pan_t = self.pan = float(self.cfg["cam_center_pan"])
        self.tilt_t = self.tilt = float(self.cfg["cam_center_tilt"])
        self.cam_vel = (0.0, 0.0, 0.0)  # dpan/s, dtilt/s, time received
        # where the head was, so each frame is measured with the camera angles it was taken with
        self.servo_hist = ServoHistory()
        self.vision.perception.pose_at = self._camera_pose_at
        # === [P] init: what the car did recently, for "does the line move like the floor?" (car/ground_motion.py) ===
        self.motion_hist = MotionHistory()
        self.vision.perception.motion = self.motion_hist
        # === [A] init ===
        self.vodo = VisualOdometry(self.cfg)        # real ground speed from the camera (read-only for others)
        self.vision.vodo = self.vodo                # fed by the vision thread
        self.start_assist = StartAssist()           # static-friction kick / shimmy in _apply_motion
        self.drive_cal = DriveCalibrator()          # (power %, measured m/s) -> car_speed_mps suggestion
        # === [B] init ===
        self.calib = Calibration(self)       # guided camera calibration (car/calibration.py)
        # === [C] init: "Check my setup" self-test (car/selftest.py) ===
        self.selftest = SelfTest(self)
        # === [C1] init ===
        self.models = ModelBank()          # the following models (car/pilots.py), sharing one line map
        self.pilot = self.models.select(self.cfg)
        # === [ATLAS] init: the engine (vision thread) and its pilot (this thread) share the odometry and the head ===
        self.atlas = self.vision.perception.atlas
        self.atlas.odo = self.models.map.odo
        self.atlas.servo_hist = self.servo_hist
        self.atlas.servo_now = lambda: (self.pan_t, self.tilt_t)
        self.models.models["atlas"].engine = self.atlas
        # === [C2] init ===
        self.gaze = GazeController()     # autopilot moves the camera head (car/gaze.py)
        # === [T] init (smart tracking, car/tracking.py) ===
        self.head_request = None         # where the tracking wants the head to look ([G]'s gaze obeys it)
        self.vector = 0.0                # extra rear-wheel torque vectoring asked by the pilot this tick (0..1)
        # [T2] frames taken while the head turned (servo + camera delay uncertain) count less in the line memory
        self.models.map.pose_spread = lambda ts: pose_spread_deg(self.servo_hist, self.cfg, ts)
        # === [D] init ===
        self.sessions = SessionRecorder(self)     # autopilot runs -> pi/recordings/sessions/ (car/session_log.py)
        self.vision.sessions = self.sessions

        self.events = deque(maxlen=30)
        self._event_id = 0
        # === [M] init: manoeuvres on top of the autopilot: go around an obstacle, join a line (car/maneuvers.py) ===
        self.maneuvers = Maneuvers(self)
        # === [U] init: test presets (car/presets.py); active_preset tags the recorded runs ===
        self.active_preset = None
        self.presets = PresetManager(self)
        self._alive = True
        self._thread = threading.Thread(target=self._control_loop, daemon=True, name="control")

    # -- lifecycle ---------------------------------------------------------
    def start(self):
        self.camera.start()
        self.vision.start()
        self.sonic.start()
        self._thread.start()
        self.sound.sfx("startup")

    def shutdown(self):
        self._alive = False
        self.kart.stop()
        self._thread.join(timeout=1)
        self.vision.stop()
        self.sonic.stop()
        self.vision.stop_recording()
        self.sessions.close()
        self.camera.stop()
        self.sound.close()
        self.lights.close()
        self.cfg.save()
        self.hw.close()

    # -- clients -----------------------------------------------------------
    # Only the newest console may drive; older tabs just watch (E-stop works from any).
    def client_connected(self):
        self._client_seq += 1
        cid = self._client_seq
        self.clients.append(cid)
        self.driver = cid
        self.last_client = time.time()
        self.sound.sfx("connect", interrupt=False)
        return cid

    def client_disconnected(self, cid):
        if cid in self.clients:
            self.clients.remove(cid)
        if cid == self.driver:
            self.driver = self.clients[-1] if self.clients else None
            self._link_lost()
            self.last_client = time.time() if self.driver else 0.0

    def _link_lost(self):
        self.kart.stop()
        moving = self.mode == "auto" or abs(self.speed) > 1
        self.mode = "manual"
        self.drive = {"throttle": 0.0, "steer": 0.0, "nitro": False, "diff": False, "ts": 0.0}
        self.speed = 0.0
        self.hw.stop()
        if moving:
            self.sound.sfx("link_lost")
            self._event("link", "Connection lost - car stopped.", "danger", rumble=True)

    # -- events ------------------------------------------------------------
    def _event(self, kind, text, level="info", rumble=False):
        self._event_id += 1
        self.events.append({"id": self._event_id, "kind": kind, "text": text,
                            "level": level, "rumble": rumble})

    # -- UI messages ---------------------------------------------------------
    def _camera_pose_at(self, ts):
        """CameraPose (yaw, pitch) the camera had at time ts, from the servo history (None if unknown)."""
        a = self.servo_hist.at(ts, float(self.cfg["cam_servo_lag_s"]))
        return None if a is None else servo_to_pose(self.cfg, *a)

    def handle(self, msg, cid=None):
        t = msg.get("t")
        if t == "estop":
            self.emergency_stop("Emergency stop")
            return
        if cid != self.driver:
            return
        self.last_client = time.time()
        if t == "hb":
            return
        # === [A] messages (drive calibration from the visual odometry) ===
        if t == "apply_drive_cal":
            self._event(*self.drive_cal.apply(self.cfg))
            return
        # === [B] messages (calibration) ===
        if self.calib.handle(msg):           # calib_* messages; keeps the car still while a step runs
            return
        # === [C] messages: self_test, self_test_cancel ===
        if self.selftest.handle(msg):
            return
        # === [C1] messages (autopilot model / safety) ===
        # === [C2] messages (gaze) ===
        if t in ("cam", "cam_rate", "cam_preset"):
            self.gaze.manual(time.time())   # the user moves the camera: the gaze leaves the head alone for a while
        # === [D] messages (sessions) ===
        if t == "session_mark":
            if self.sessions.mark(msg.get("text") or "Marked from the console"):
                self._event("mark", "Moment marked in the recorded run.")
            else:
                self._event("blocked", "Nothing to mark: no autopilot run is being recorded.", "warn")
            return
        # === [U] messages (test presets: preset_apply, preset_restore, preset_plan ...) ===
        if self.presets.handle(msg):
            return
        if t == "drive":
            self.drive = {"throttle": clamp(_num(msg, "throttle"), -1, 1),
                          "steer": clamp(_num(msg, "steer"), -1, 1),
                          "nitro": bool(msg.get("nitro")), "diff": bool(msg.get("diff")), "ts": time.time()}
        elif t == "reset":
            if self.estop:
                self.estop = False
                self.sound.sfx("reset")
                self._event("reset", "Re-armed. Autopilot is off.")
        elif t == "autopilot":
            self.set_autopilot(bool(msg.get("on")))
        elif t == "join_line":                            # [M] look for a tape around the car and join it
            self.start_join()
        elif t == "cam":
            self.pan_t = _num(msg, "pan", self.pan_t)
            self.tilt_t = _num(msg, "tilt", self.tilt_t)
            self._clamp_cam()
        elif t == "cam_rate":
            self.cam_vel = (_num(msg, "dpan"), _num(msg, "dtilt"), time.time())
        elif t == "cam_preset":
            name = msg.get("name")
            if name == "center":
                self.pan_t, self.tilt_t = float(self.cfg["cam_center_pan"]), float(self.cfg["cam_center_tilt"])
            elif name == "line":
                self.pan_t, self.tilt_t = float(self.cfg["line_pan"]), float(self.cfg["line_tilt"])
            self._clamp_cam()
        elif t == "cam_set_center":
            self.cfg.set("cam_center_pan", self.pan_t)
            self.cfg.set("cam_center_tilt", self.tilt_t)
            self._event("saved", "Current camera position is now the centre.")
        elif t == "ring_marks":
            try:
                self.vision.perception.marks = [float(d) / 100.0 for d in msg.get("d_cm", [])][:2]
            except (TypeError, ValueError):
                self.vision.perception.marks = []
        # ("calibrate_pitch" / "calibrate_geometry" are handled by self.calib at the [B] hook)
        elif t == "record":
            if msg.get("on"):
                path = self.vision.start_recording()
                self._event("rec", f"Recording the camera to recordings/{os.path.basename(path)} "
                                   f"(for training the tape detector, see tools/README).")
            else:
                rec = self.vision.stop_recording()
                if rec is not None:
                    self._event("rec", f"Recording saved: recordings/{os.path.basename(rec[1])}, {rec[3]} frames.")
        elif t == "calibrate_tape" and self.cfg["vision_mode"] == "tape":
            # tape detector: forget the remembered tape colour and learn it again from what is under the camera now
            self.vision.perception.relearn_tape_colour()
            self._event("saved", "Learning the tape colour: keep the tape in view for a second.")
        elif t == "calibrate_tape":
            blur = self.vision.result.debug.get("blur")
            levels = None if blur is None else LineTracker.suggest_levels(blur)
            if self.cfg["vision_mode"] != "simple":
                self._event("blocked", "Learn tape is for the 'simple' and 'tape' detectors; the bird's-eye detector needs no learning.", "warn")
            elif levels is None:
                self._event("blocked", "Put the tape under the centre of the camera view, then try again.", "warn")
            else:
                lo, hi, med = levels
                self.cfg.set("thr_mode", "manual")
                self.cfg.set("thr_value", lo)
                self.cfg.set("thr_max", hi)
                self._event("saved", f"Tape learned: brightness {med} (accepting {lo}-{hi}).")
        elif t == "cam_save_line":
            self.cfg.set("line_pan", self.pan_t)
            self.cfg.set("line_tilt", self.tilt_t)
            self._event("saved", "Line-view camera position saved.")
        elif t == "set":
            self.cfg.set(msg.get("key"), msg.get("value"))
        elif t == "cfg_reset":
            self.cfg.reset()
            self._event("saved", "Settings reset to defaults.")
        elif t == "kart":
            self.set_kart(bool(msg.get("on")))
        elif t == "song":
            if not self.estop:
                kart = self.kart.active     # in kart mode a chosen song loops and follows the car's speed
                self.sound.song(msg.get("name"), loop=kart, dynamic=kart)
        elif t == "sfx":
            if msg.get("name") in ("horn", "nitro") and not self.estop:
                self.sound.sfx(msg["name"], interrupt=msg["name"] == "horn")
        elif t == "music_stop":
            self.sound.stop()
        elif t == "led":
            mode, color = msg.get("mode"), msg.get("color")
            self.lights.set_mode(mode if mode in USER_MODES else None, color if color in COLORS else None)

    def set_kart(self, on):
        if on and not self.kart.active:
            if self.estop or not self.link_ok:
                self._event("blocked", "Re-arm the car first (R), then switch kart mode on.", "warn")
                return
            self.kart.start(time.time())
            self._event("kart", "Kart mode on - get ready!")
        elif not on and self.kart.active:
            self.kart.stop()
            self.sound.sfx("kart_off")
            self._event("kart", "Kart mode off.")

    def emergency_stop(self, text="Emergency stop"):
        if self.estop:
            return
        self.kart.stop()                      # the stop siren is the only sound now
        self.estop = True
        self.mode = "manual"
        self.speed = 0.0
        self.hw.stop()
        self.sound.sfx("estop")
        self._event("estop", text, "danger", rumble=True)

    def _adopt_sensor_fov(self, now):
        """The Pi camera knows how much of its sensor it uses: until the camera is calibrated on this car, take the
        field of view from there instead of a guess (the first real tests had a cropped, ~22 deg picture while the
        settings assumed 60 deg: every distance was wrong)."""
        if now - getattr(self, "_fov_checked", 0.0) < 1.0:
            return
        self._fov_checked = now
        fov = (getattr(self.camera, "info", None) or {}).get("hfov_deg")
        cfg = self.cfg
        if not fov or int(cfg["cam_calib_done"] or 0) or abs(float(cfg["cam_hfov_deg"]) - fov) < 2.0:
            return
        old = float(cfg["cam_hfov_deg"])
        cfg.set("cam_hfov_deg", float(fov))
        self._event("saved", f"Field of view set from the camera sensor: {fov:.0f} deg (was {old:.0f}). "
                             f"Run Calibrate camera to measure the rest.")

    def _watch_line(self, now):
        """Is there a line the autopilot could follow? Used to refuse to start it blind, and for the UI."""
        r, cfg = self.vision.result, self.cfg
        fresh = r.frame_id >= 0 and now - r.ts < RESULT_MAX_AGE_S
        long_enough = (not r.metric) or line_length(r) >= float(cfg["min_line_cm"]) / 100.0
        self.line_usable = bool(fresh and r.found and r.conf >= float(cfg["min_conf"]) and long_enough)
        offset = r.offset_m if r.metric else r.err * 0.15
        length = line_length(r) if r.metric else 1.0
        centred = (self.line_usable and abs(offset) <= READY_OFFSET_M and abs(r.heading_deg) <= READY_ANGLE_DEG
                   and length >= READY_LINE_M)
        if not centred:
            self._ready_since = None
        elif self._ready_since is None:
            self._ready_since = now
        self.line_ready = self._ready_since is not None and now - self._ready_since >= READY_STEADY_S

    def atlas_on(self):
        """The ATLAS model is selected (its own vision and head control: car/atlas/)."""
        return self.cfg["auto_model"] == "atlas"

    def set_autopilot(self, on):
        if on and self.mode != "auto":
            if self.estop:
                self._event("blocked", "Reset the emergency stop first.", "warn")
                return
            if self.models.owns(self.pilot):
                self.pilot = self.models.select(self.cfg)        # (the model chosen now, before it is reset)
            if not self.line_ready and not self.atlas_on():      # (ATLAS looks for the line itself, head included)
                # [E] at power-up the head rests at 90 / 90 (looking at the walls), the usual reason. Round 5: the
                # autopilot then moves the head to the Line view itself and starts as soon as the line is steady
                # (within ARM_S), instead of refusing and asking for L.
                off_view = (abs(self.pan_t - float(self.cfg["line_pan"])) > 5
                            or abs(self.tilt_t - float(self.cfg["line_tilt"])) > 5)
                if off_view and self._auto_arm is None:
                    self.pan_t, self.tilt_t = float(self.cfg["line_pan"]), float(self.cfg["line_tilt"])
                    self._clamp_cam()
                    self._auto_arm = ARM_S
                    self._event("auto", "Moving the camera to the Line view: the autopilot starts as soon as it "
                                        "sees a steady line.")
                    return
                self._event("blocked", "No steady line under the car yet. Put the car on the tape, pointing along it, "
                            "and wait for \"Ready\".", "warn")
                self.sound.sfx("line_lost", interrupt=False)
                return
            self.ctrl.reset()
            self.pilot.reset()
            self.mode = "auto"
            self.sound.sfx("autopilot_on")
            self._event("auto", "Autopilot engaged.")
            if self.cfg["vision_mode"] == "simple" and not self.atlas_on():
                self._event("auto", "Simple detector: the following models, line map, speed plan and gaze are NOT "
                                    "used (old PID). Choose the 'tape' detector in Tuning > Vision.", "warn")
            # === [D] hook: session starts ===
            self.sessions.start(time.time())
        elif not on and self._auto_arm is not None:
            self._auto_arm = None
            self._event("auto", "Autopilot start cancelled.")
        elif not on and self.mode == "auto":
            self.mode = "manual"
            self.sound.sfx("autopilot_off")
            self._event("auto", "Autopilot off.")
            # === [D] hook: session ends (also when the pilot stops by itself: see _tick) ===
            self.sessions.end("user")

    def start_join(self):
        """[M] "Join a line": the car is not on a tape. It looks around (head, then the car turns), drives to the
        tape it finds and merges onto it; the autopilot then follows it (car/maneuvers.py)."""
        if self.estop:
            self._event("blocked", "Reset the emergency stop first.", "warn")
            return
        if self.cfg["vision_mode"] == "simple":
            self._event("blocked", "Join a line needs the 'tape' detector (Tuning > Vision).", "warn")
            return
        if self.maneuvers.active:
            return
        if self.mode == "auto":
            self._event("blocked", "The autopilot is already following a line.", "warn")
            return
        self._auto_arm = None
        self.ctrl.reset()
        self.pilot.reset()
        self.mode = "auto"
        self.sound.sfx("autopilot_on")
        self.sessions.start(time.time())
        self.maneuvers.start_join(time.time())

    def _clamp_cam(self):
        c = self.cfg
        self.pan_t = clamp(self.pan_t, c["cam_pan_min"], c["cam_pan_max"])
        self.tilt_t = clamp(self.tilt_t, c["cam_tilt_min"], c["cam_tilt_max"])

    # -- control loop --------------------------------------------------------
    def _control_loop(self):
        last = time.time()
        last_save = 0.0
        if self.cfg["steer_mode"] == "servo":
            self.hw.steer(90)
        self.hw.camera(self.pan, self.tilt)
        while self._alive:
            now = time.time()
            dt = min(now - last, 0.1)
            last = now
            try:
                self._tick(now, dt)
            except Exception as e:  # never let a bug leave the motors running
                print("control error:", repr(e))
                self.hw.stop()
            if self.cfg.dirty and now - last_save > 1.0:
                self.cfg.save()
                last_save = now
            time.sleep(max(0.0, 0.02 - (time.time() - now)))

    def _tick(self, now, dt):
        cfg = self.cfg
        self.link_ok = now - self.last_client < LINK_TIMEOUT_S
        if self._link_was_ok and not self.link_ok:
            self._link_lost()  # UI went silent (frozen tab, Wi-Fi drop)
        self._link_was_ok = self.link_ok

        target, nitro, diff = 0.0, False, False
        steer_cmd = 0.0
        self.auto_state = "idle"
        self.plan = {}
        self.head_request, self.vector = None, 0.0      # [T] set again below while the autopilot asks for them

        if self._auto_arm is not None:                  # the autopilot was asked while the head was moving there
            self._auto_arm -= dt
            if self.estop or not self.link_ok or self.mode == "auto":
                self._auto_arm = None
            elif self.line_ready:
                self._auto_arm = None
                self.set_autopilot(True)
            elif self._auto_arm <= 0:
                self._auto_arm = None
                self._event("blocked", "The camera is at the Line view but sees no steady line under the car. Put "
                            "the car on the tape, pointing along it, and wait for \"Ready\".", "warn")
                self.sound.sfx("line_lost", interrupt=False)
        if self.estop or not self.link_ok:
            self.steer = 0.0
        elif self.mode == "auto" and self.maneuvers.active:
            # === [M] a manoeuvre (go around an obstacle / join a line) drives instead of the following model ===
            res = self.vision.result
            fresh = res if now - res.ts < RESULT_MAX_AGE_S and res.frame_id >= 0 else None
            if (cfg["vision_mode"] != "simple" or self.atlas_on()) and self.models.owns(self.pilot):
                self.pilot = self.models.select(cfg, now, getattr(self, "vodo", None))   # (feeds the odometry too)
            self.obstacle = self._obstacle_view(now, fresh)
            out = self.maneuvers.update(now, dt, fresh)
            if out is None:                               # it has just handed back: the model drives from the next tick
                out = AutoOutput(self.steer, 0.0, "follow", plan={})
            self.auto_state, self.plan, self.vector = out.state, out.plan, float(out.vector or 0.0)
            if out.stop:
                self.mode = "manual"                      # (the manoeuvre said why; _tick's end forgets it)
            else:
                target, steer_cmd = out.speed, out.steer
                self.steer = steer_cmd
        elif self.mode == "auto":
            res = self.vision.result
            fresh = res if now - res.ts < RESULT_MAX_AGE_S and res.frame_id >= 0 else None
            nitro = bool(self.drive["nitro"]) and now - self.drive["ts"] < DRIVE_TIMEOUT_S
            # The metric detectors (tape, birdseye) drive with the path follower; only "simple" uses the PID.
            # (Before: only "birdseye" got the path follower, so the default "tape" detector ran the old PID,
            # without speed plan, line memory or latency compensation.)
            pilot = self.ctrl if cfg["vision_mode"] == "simple" and not self.atlas_on() else self.pilot
            # === [C1] hook: choose the following model (pilot) ===
            # (Param auto_model; switching while driving keeps the map and the speed. A pilot put in by hand, e.g. a
            # test double, is left alone.)
            if pilot is not self.ctrl and self.models.owns(pilot):
                pilot = self.pilot = self.models.select(cfg, now, getattr(self, "vodo", None))
            if self._look is None:
                self._watch_obstacles(now, fresh)
            else:
                self._look_step(now)
            if not self.atlas_on():
                self.gaze.limit_speed(pilot, cfg)      # [C2] slower in the close-up (glare) view; min with the obstacle limit
            # while the head is raised the camera does not see the line: wait, steering kept
            out = pilot.update(fresh, cfg, now, dt, nitro) if self._look is None else \
                AutoOutput(self.steer, 0.0, "checking", plan={})
            self.auto_state = out.state
            self.plan = out.plan
            # === [T] hook: tracking layer -> head request, torque vectoring, events (beeps before reversing ...) ===
            trk = getattr(pilot, "tracking", None)
            if trk is not None and self._look is None:
                self.head_request, self.vector = trk.head_request, float(getattr(out, "vector", 0.0) or 0.0)
                for kind, text, level, sfx in trk.pop_events():
                    self._event(kind, text, level, rumble=level == "danger")
                    if sfx:              # (the warning before reversing and the alert are never skipped)
                        self.sound.sfx(sfx, interrupt=sfx in ("reverse_beep", "recover_alert"))
            if pilot is self.ctrl and not nitro:
                # The "simple" detector's PID has no speed plan: at least respect the safety knob's cruise speed
                # (real tests ran at 55-65 % with safety 90 because of this).
                cap = safety_profile(cfg).cruise_pct
                if abs(out.speed) > cap:
                    out.speed = cap if out.speed > 0 else -cap
            if out.stop and out.state == "end" and self._obstacle_hides_end(fresh, now):
                # [E] an object standing ON the tape hides it: the tape seems to end at the object (simulator, round
                # 5: a box on the line turned the autopilot off with "End of the line reached" instead of waiting)
                out = AutoOutput(self.steer, 0.0, "blocked", plan=out.plan or {})
                self._clear_since = None              # (it is still there: _watch_obstacles must not clear it)
                if not self.blocked:
                    self.blocked, self._clear_since = True, None
                    self.sound.sfx("horn", interrupt=False)
                    d = self._hidden_by
                    self._event("obstacle", f"Something stands on the line {d * 100:.0f} cm ahead: waiting for it to "
                                            f"go.", "warn")
            if self._look is not None:
                self.auto_state = "checking"
            elif self.blocked and not out.stop:
                out.speed, out.state = 0.0, "blocked"     # wait in front of the obstacle (steering kept)
                self.auto_state = "blocked"
                if self.plan:
                    d = self.obstacle.distance_m
                    self.plan["limit"] = "obstacle gone, starting" if d is None else f"obstacle {d * 100:.0f} cm (waiting)"
            # === [M] hook: waiting in front of an obstacle on the line -> go around it (Param obstacle_action) ===
            if self.blocked and not out.stop and self._look is None:
                self.maneuvers.note_blocked(now, fresh)
            else:
                self.maneuvers.clear_confirm()
            if out.stop:
                self.mode = "manual"
                if out.state == "end":
                    if self.kart.active:
                        self.kart.on_autopilot_end(now, "end")     # finish fanfare + chequered flag
                    else:
                        self.sound.sfx("autopilot_off")
                    self._event("end", "End of the line reached - autopilot stopped.")
                else:
                    self.sound.sfx("line_lost")                    # the kart theme turns it into a spin-out
                    self.kart.on_autopilot_end(now, "lost")
                    self._event("lost", "Line lost - autopilot stopped.", "danger", rumble=True)
            else:
                target, steer_cmd = out.speed, out.steer
                self.steer = steer_cmd
        else:
            fresh = now - self.drive["ts"] < DRIVE_TIMEOUT_S
            th = self.drive["throttle"] if fresh else 0.0
            st = self.drive["steer"] if fresh else 0.0
            nitro = fresh and bool(self.drive["nitro"]) and abs(th) > 0.1
            diff = fresh and bool(self.drive["diff"])
            target = (100.0 if th > 0 else -100.0) if nitro else th * float(cfg["manual_speed"])
            step = float(cfg["steer_slew"]) * dt
            self.steer += clamp(st - self.steer, -step, step)
            steer_cmd = self.steer

        if nitro and not self.nitro_active:
            self.sound.sfx("nitro", interrupt=False)
        self.nitro_active = nitro
        self.diff_active = diff

        if self.mode != "auto":
            self.obstacle = self._obstacle_view(now, self.vision.result)
            self.blocked, self._clear_since = False, None
            self.pilot.v_limit = None
            self.maneuvers.cancel()                       # [M] (autopilot off, emergency stop, failed manoeuvre)
            self.maneuvers.clear_confirm()
        self._watch_line(now)
        self._adopt_sensor_fov(now)
        self._apply_motion(target, steer_cmd, dt, nitro, diff)
        self.pilot.observe(now, dt, cfg, self.wheels[0], self.wheels[1], self.steer)   # dead-reckoning history
        self.kart.update(now, abs(self.speed), nitro, diff)
        # === [B] hook: a running calibration step moves the head (manual mode only, never drives) ===
        self.calib.tick(now)
        # === [C] hook: the self-test moves the head / kicks the motors (manual mode only) ===
        self.selftest.tick(now)
        # === [C2] hook: in auto mode the gaze controller sets pan_t / tilt_t here ===
        if not self.atlas_on():
            self.gaze.step(self, now, dt)
        elif self.mode == "auto" and not self.maneuvers.active and self._look is None and not self.estop:
            # [ATLAS] the pilot owns the head while it drives: it looks where its floor map needs it (atlas/gaze.py)
            ht = getattr(self.pilot, "head_target", None)
            if ht is not None:
                self.pan_t, self.tilt_t = float(ht[0]), float(ht[1])
                self._clamp_cam()
        # === [T] hook: head requests of the tracking layer (fallback; a gaze that sets `obeys_requests` does it) ===
        apply_head_request(self, now)
        # === [M] hook: a running manoeuvre aims the head itself ===
        self.maneuvers.apply_head(now)
        self._apply_camera(now, dt)
        self._update_lights(nitro)
        # === [D] hook: per-tick telemetry for the session recorder ===
        self.sessions.on_tick(now)      # also ends the session after any other disengage (end, lost, e-stop, link)
        # === [U] hook: a test plan notices the end of each run (after the recorder) and applies the next preset ===
        self.presets.tick(now)

    # -- obstacles ---------------------------------------------------------------
    def _obstacle_view(self, now, res):
        cfg = self.cfg
        sonic = self.sonic.reading_cm(now) if cfg["sonic_enabled"] else None
        working = bool(cfg["sonic_enabled"]) and self.sonic.working(now)
        coverage = sonic_coverage_m(cfg, self.tilt, self.pan) if cfg["sonic_enabled"] else 0.0
        if coverage > 0:
            # [E] the reading is a median of echoes up to 0.5 s old: echoes of the FLOOR taken while the head looked
            # further down (lost-line scan, close-up) must not count as obstacles once it looks up again (simulator,
            # round 5: "Obstacle 14 cm ahead" after a search). Use the head's steepest pose of that window.
            for back in (0.1, 0.2, 0.3, 0.4, 0.5):
                a = self.servo_hist.at(now - back)
                if a is not None:
                    coverage = min(coverage, sonic_coverage_m(cfg, a[1], a[0]))
        cam = res.obstacle if (res is not None and cfg["obstacle_camera"] and now >= self._ignore_cam_until
                               and now - res.ts < RESULT_MAX_AGE_S) else None
        return fuse(sonic, working, coverage, cam)

    def _watch_obstacles(self, now, res):
        """Speed limit for the pilot from the nearest obstacle, and the wait-in-front-of-it state."""
        cfg = self.cfg
        view = self.obstacle = self._obstacle_view(now, res)
        stop_m = float(cfg["obstacle_stop_cm"]) / 100.0
        if cfg["obstacle_action"] == "bypass":            # [M] room to swing out without reversing much
            stop_m = max(stop_m, float(cfg["bypass_gap_cm"]) / 100.0)
        limit = speed_limit(view, stop_m, float(cfg["auto_decel"]))
        self.pilot.v_limit = limit
        self.pilot.limit_reason = "" if limit is None else f"obstacle {view.distance_m * 100:.0f} cm ({view.source})"
        close = view.distance_m is not None and view.confirmed and view.distance_m <= stop_m + 0.02
        if close and view.source == "camera" and now >= self._checked_until and cfg["sonic_enabled"] \
                and cfg["sonic_mount"] == "head" and self.sonic.working(now):
            # Only the camera sees it and the sensor looks at the floor: raise the head and let the sensor check.
            self._look = {"t0": now, "pan": self.pan_t, "tilt": self.tilt_t, "d": view.distance_m}
            self.pan_t, self.tilt_t = self._level_head()
            self._clamp_cam()
            self._event("obstacle", f"Camera sees something {view.distance_m * 100:.0f} cm ahead: "
                                    f"raising the head to check with the distance sensor.")
        if close:
            if not self.blocked:
                self.blocked = True
                self.sound.sfx("horn", interrupt=False)
                self._event("obstacle", f"Obstacle {view.distance_m * 100:.0f} cm ahead ({view.source}): "
                                        f"waiting for it to go.", "warn")
            self._clear_since = None
        elif self.blocked:
            if self._memo_holds(now):
                self._clear_since = None                  # [M] the sensor confirmed it right here: ask it again, wait
            elif self._clear_since is None:
                self._clear_since = now
            elif now - self._clear_since >= CLEAR_S:
                self.blocked, self._clear_since = False, None
                self._event("obstacle", "Way clear: driving on.")

    def _memo_holds(self, now):
        """[M] Is the obstacle the sensor confirmed right here still to be believed? (The car has not moved, less
        than 30 s ago.) While it is, the head is raised every few seconds to ask the sensor again."""
        memo = self._obst_memo
        if memo is None:
            return False
        if now - memo[0] > 30.0 or abs(self.models.map.odo.distance - memo[1]) > 0.05:
            self._obst_memo = None
            return False
        cfg = self.cfg
        if self._look is None and now >= self._checked_until and cfg["sonic_enabled"] \
                and cfg["sonic_mount"] == "head" and self.sonic.working(now):
            self._look = {"t0": now, "pan": self.pan_t, "tilt": self.tilt_t, "d": memo[2]}
            self.pan_t, self.tilt_t = self._level_head()
            self._clamp_cam()
        return True

    def _level_head(self):
        """[M] (pan, tilt) that point the head-mounted distance sensor straight ahead and LEVEL. (Before: the servos'
        centre, 90 / 90. With the kit's head that is 15 deg UP once the camera is calibrated: the beam passed over a
        15 cm box 38 cm away and the car said "nothing there".)"""
        return pose_to_servo(self.cfg, 0.0, 0.0)

    def _obstacle_hides_end(self, res, now=None):
        """[E] Does an obstacle (sensor, or camera seen twice) stand where the visible tape ends (within 12 cm beyond
        its last point)? Then the tape does not end there: the object hides it. Sets self._hidden_by (m).
        [P3] Also while the distance sensor has just confirmed an obstacle in front of the waiting car (the frame
        taken with the head raised for that check shows no line at all)."""
        self._hidden_by = None
        if now is not None and self.blocked and now < self._checked_until:
            self._hidden_by = self.obstacle.distance_m or float(self.cfg["obstacle_stop_cm"]) / 100.0
            return True
        # [M] An obstacle the distance sensor confirmed here, and the car has not moved since: it still hides the
        # tape even when nothing sees it right now (simulator, steep Auto view: at 25 cm the camera looks under the
        # box and the head-mounted sensor at the floor; the car said "End of the line" in front of the box). The
        # head is raised again every few seconds to ask the sensor; "free" forgets it (_look_step).
        if now is not None and self._memo_holds(now):
            self._hidden_by = self._obst_memo[2]
            return True
        pts = (getattr(res, "path_m", None) or getattr(res, "points_m", None)) if res is not None and res.found else None
        if not pts:
            return False
        z_end = max(float(p[1]) for p in pts)
        dists = []
        if self.obstacle.distance_m is not None:
            dists.append(float(self.obstacle.distance_m))
        cam = getattr(res, "obstacle", None)
        if cam and cam.get("distance_m") is not None and int(cam.get("hits", 1)) >= 2:
            dists.append(float(cam["distance_m"]))
        near = [d for d in dists if d <= z_end + 0.12]
        if near:
            self._hidden_by = min(near)
        return bool(near)

    def _look_step(self, now):
        """Head raised: after it settles, the sensor measures straight ahead. Returns True when finished."""
        look = self._look
        if now - look["t0"] < LOOK_S:
            if now - look["t0"] < LOOK_SETTLE_S:
                self.sonic.samples.clear()                 # forget the floor echoes from before
            return False
        cm = self.sonic.reading_cm(now, max_age=LOOK_S - LOOK_SETTLE_S)
        self.pan_t, self.tilt_t = look["pan"], look["tilt"]
        self._look = None
        if cm is not None and cm / 100.0 < LOOK_FREE_M:
            if self._obst_memo is None:
                self._event("obstacle", f"Confirmed by the sensor: obstacle {cm:.0f} cm ahead. Waiting.", "warn")
            self._ignore_cam_until, self._checked_until = 0.0, now + 3.0
            self._obst_memo = (now, self.models.map.odo.distance, cm / 100.0)      # [M] remembered while the car stands here
        else:
            self._ignore_cam_until = now + IGNORE_FLAT_S
            self.blocked, self._clear_since = False, None
            self.pilot.v_limit = None
            gone, self._obst_memo = self._obst_memo is not None, None
            self._event("obstacle", "The obstacle is gone: driving on." if gone else
                        "Nothing there for the sensor (something flat on the floor): driving on.")
        self.sonic.samples.clear()
        return True

    def _apply_motion(self, target, steer_cmd, dt, nitro, diff=False):
        cfg = self.cfg
        # === [A] hook: start-up assist (static friction kick / shimmy) acts on the wheel commands below ===
        if self.estop or not self.link_ok:
            self.speed = 0.0
        else:
            accel = float(cfg["accel"]) * (3.0 if nitro else 1.0)
            braking = abs(target) < abs(self.speed) or target * self.speed < 0
            step = accel * (2.5 if braking else 1.0) * dt
            self.speed += clamp(target - self.speed, -step, step)
        v = self.speed if abs(self.speed) >= 0.5 else 0.0
        min_drive = float(cfg["min_drive"])
        if cfg["steer_mode"] == "servo":
            # Steering servo on SERVO1 turns the front wheels.
            sign = 1.0 if cfg["steer_reversed"] else -1.0
            angle = 90.0 + float(cfg["steer_trim"]) + sign * steer_cmd * float(cfg["steer_max_deg"])
            if diff:
                # Hold-to-drift (like a handbrake turn in a game): the two wheels ALSO run at different speeds on
                # top of the servo, so the car turns much tighter, and spins on the spot when stopped.
                left, right = mix_differential(v, steer_cmd, float(cfg["turn_ratio"]), float(cfg["turn_floor"]))
                left, right = apply_balance(left, right, float(cfg["balance"]))
                left, right = lift_stall(left, min_drive), lift_stall(right, min_drive)
            else:
                if v:
                    v = (1 if v > 0 else -1) * max(abs(v), min_drive)
                # === [T] rear-wheel torque vectoring: the inner wheel slower, the outer faster (drive.vector_torque;
                # it includes the older diff_assist). The inner wheel keeps at least min_drive, except in the
                # sharp-corner manoeuvre (self.vector > 0), where it may slow down to a stop (pivot). Autopilot only:
                # manual driving keeps the kit's equal wheel speeds (plus diff_assist), as the driver expects. ===
                if self.mode == "auto":
                    left, right = vector_torque(v, steer_cmd, cfg, self.vector)
                    if self.vector > 0:
                        left, right = lift_stall(left, min_drive), lift_stall(right, min_drive)
                    elif v:
                        left = (1 if v > 0 else -1) * max(abs(left), min_drive)
                        right = (1 if v > 0 else -1) * max(abs(right), min_drive)
                else:
                    d = float(cfg["diff_assist"])
                    left = clamp(v * (1 + d * steer_cmd), -100, 100)
                    right = clamp(v * (1 - d * steer_cmd), -100, 100)
                left, right = apply_balance(left, right, float(cfg["balance"]))
        else:
            # Differential steering: the two front wheels turn at different speeds.
            s = -steer_cmd if cfg["steer_reversed"] else steer_cmd
            left, right = mix_differential(v, s, float(cfg["turn_ratio"]), float(cfg["turn_floor"]))
            left, right = apply_balance(left, right, float(cfg["balance"]))
            left, right = lift_stall(left, min_drive), lift_stall(right, min_drive)
        # === [A] start assist: kick the wheels out of static friction / shimmy (logic in drive.StartAssist) ===
        now, servo, enabled = time.time(), cfg["steer_mode"] == "servo", not self.estop and self.link_ok
        cmd_power = (left + right) / 2.0
        left, right = self.start_assist.apply(dt, left, right, cfg, linked=servo and not diff, servo=servo,
                                              enabled=enabled, moving=self.vodo.moving_at(now))
        if servo:
            self.hw.steer(round(self.start_assist.steer_angle(angle, cfg) * 4) / 4)
        self.drive_cal.observe(now, cmd_power, steer_cmd, self.vodo.speed_at(now),
                               assisted=self.start_assist.kicking or nitro or diff or not enabled)
        self.motion_hist.record(now, cmd_power, steer_cmd, self.vodo.speed_at(now), self.vodo.ts)   # [P]
        if self.start_assist.alert:
            self._event("stall", self.start_assist.pop_alert(), "warn", rumble=True)
        self.wheels = (left, right)
        if cfg["motor_reversed"]:
            left, right = -left, -right
        self.hw.drive(left, right)  # unchanged values are skipped, so idling costs no I2C traffic

    def _apply_camera(self, now, dt):
        dp, dtl, ts = self.cam_vel
        if now - ts < 0.25:
            self.pan_t += dp * dt
            self.tilt_t += dtl * dt
            self._clamp_cam()
        step = CAM_SLEW_DEG_S * dt
        self.pan += clamp(self.pan_t - self.pan, -step, step)
        self.tilt += clamp(self.tilt_t - self.tilt, -step, step)
        self.servo_hist.record(now, self.pan, self.tilt)
        pan = 180 - self.pan if self.cfg["cam_pan_reversed"] else self.pan
        tilt = 180 - self.tilt if self.cfg["cam_tilt_reversed"] else self.tilt
        self.hw.camera(round(pan * 2) / 2, round(tilt * 2) / 2)

    def _update_lights(self, nitro):
        if self.estop:
            state = "estop"
        elif not self.link_ok:
            state = "link"
        elif nitro:
            state = "nitro"
        elif self.mode == "auto":
            state = "search" if self.auto_state == "search" else "auto"     # ([T] lost-line recovery is "search" too)
        else:
            state = "manual" if abs(self.speed) > 1 else "idle"
        self.lights.set_state(state)

    # -- telemetry -----------------------------------------------------------
    def _sonic_cm(self):
        cm = self.sonic.reading_cm(time.time())
        return None if cm is None else round(cm)

    def hello(self, cid):
        return {"t": "hello", "id": cid, "params": params_for_ui(), "cfg": self.cfg.as_dict(),
                "songs": list(SONGS), "views": list(VIEWS),
                "led_modes": USER_MODES, "colors": [c for c in COLORS if c != "off"],
                "presets": self.presets.catalog()}     # [U]

    def snapshot(self):
        r = self.vision.result
        return {
            "t": "state",
            "mode": self.mode, "estop": self.estop, "link": self.link_ok, "driver": self.driver,
            "auto_state": self.auto_state, "nitro": self.nitro_active, "diff": self.diff_active,
            "maneuver": self.maneuvers.snapshot(),           # [M] go around an obstacle / join a line
            "speed": round(self.speed, 1), "steer": round(self.steer, 3),
            "wheels": [round(self.wheels[0]), round(self.wheels[1])],
            "steer_deg": round(self.steer * float(self.cfg["steer_max_deg"]), 1),
            "cam": {"pan": round(self.pan_t, 1), "tilt": round(self.tilt_t, 1)},
            "track": {"found": r.found, "reason": r.reason, "err": round(r.err, 3),
                      "near": round(r.err_near, 3), "far": round(r.err_far, 3),
                      "heading": round(r.heading_deg, 1), "conf": round(r.conf, 2),
                      "thr": r.thr, "white": round(r.white_frac, 3), "metric": r.metric,
                      "offset_cm": round(r.offset_m * 100, 1), "curv": round(r.curvature, 2),
                      "visible_cm": round(r.visible_m * 100), "usable": self.line_usable,
                      "junction_cm": None if r.junction_m is None else round(r.junction_m * 100)},
            "plan": self.plan,
            "autopilot": self.models.describe(self.cfg),     # [C1] following model + safety knob (web/autopilot.js)
            "line_ready": self.line_ready,
            "kart": self.kart.snapshot(),
            # the geometry follows the head (pose-aware): it is only "off" when not calibrated, or when the head
            # moved away from the calibration pose along an axis whose servo gain was never measured
            "calib_off": self.cfg["vision_mode"] != "simple"
                         and (not self.cfg["cam_calibrated"]
                              or (abs(self.tilt - float(self.cfg["cam_calib_tilt"])) > 2.5
                                  and not int(self.cfg["cam_calib_done"]) & CALIB_BIT["tilt_gain"])
                              or (abs(self.pan - float(self.cfg["cam_calib_pan"])) > 2.5
                                  and not int(self.cfg["cam_calib_done"]) & CALIB_BIT["pan_gain"])),
            "calib_known": bool(self.cfg["cam_calibrated"]),
            "calib": self.calib.snapshot(),
            "self_test": self.selftest.snapshot(),          # [C]
            "fps": round(self.vision.fps, 1), "latency": round(self.vision.latency_ms),
            "proc_ms": round(self.vision.proc_ms, 1),
            "camera": self.camera.backend, "camera_error": self.camera.error,
            "camera_info": getattr(self.camera, "info", {}),
            "playing": self.sound.now_playing,
            "led": {"mode": self.lights.mode, "color": self.lights.color},
            "cfg_version": self.cfg.version,
            "rec": self.vision.recording(),
            "session": self.sessions.status(),
            "obstacle": dict(self.obstacle.as_dict(), blocked=self.blocked, sonic_cm=self._sonic_cm()),
            "vodo": vodo_telemetry(self.vodo, self.drive_cal, self.start_assist),     # [A]
            "events": list(self.events),
            "gaze": self.gaze.snapshot(time.time()),     # [C2]
            # [T] smart tracking: speed mode, lost-line recovery phase, hypotheses, head request (also in plan.track)
            "tracking": dict(self.models.tracking.snapshot(), head_request=self.head_request),
            "presets": self.presets.snapshot(),     # [U] active presets + their changes, test plan, list revision
        }
