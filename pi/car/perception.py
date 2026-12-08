"""Camera frame -> TrackResult, plus the live views.

Two detectors share one result type:
  * "birdseye": Aymen's metric detector (line_detector.py). The floor is warped into a top view,
    a white top-hat removes reflections, and the line comes out in centimetres and degrees.
  * "simple": the plain threshold tracker (tracker.py), no camera geometry needed.

Pose-aware (November 2026): the camera sits on a pan-tilt head that the user (and the gaze controller) moves while
driving. Every frame is measured with the camera model of the pose the head had when the frame was taken
(`pose_at(ts)`, from the servo history in core.py), so offsets, distances, the path and obstacles stay in the CAR
frame (X right, Z ahead, origin on the floor under the lens at the reference pose) whatever the head does.
What depends on the pose is updated cheaply: the tape detector gets the new camera every frame (its colour memory
is kept; its image-space tracking mask is moved with the head, or dropped after a big move), the bird's-eye
homography is rebuilt only when the head moved by more than POSE_REBUILD_DEG.
"""
import math

import cv2
import numpy as np

from .atlas import views as atlas_views
from .atlas.engine import AtlasEngine
from .camera_pose import camera_for_pose, reference_pose
from .cpu_timing import Laps
from .floor_model import FloorModel
from .geometry import CameraModel, calibrate_pitch
from .ground_motion import GroundMotion
from .line_detector import LineConfig, LineDetector
from .tape_detector import TapeConfig, TapeDetector
from .obstacles import DEFAULT_COLOUR_PATH, ObstacleColour, ObstacleDetector, lateral_gap
from .tape_model import DEFAULT_MODEL_PATH, TapeClassifier
from .tracker import (LineTracker, TrackResult, _label, render_mask as simple_mask,
                      render_overlay as simple_overlay, render_pipeline as simple_pipeline)

PX_PER_M = 160            # top-view resolution (6 mm per pixel): a good speed/accuracy trade on a Pi
OFFSET_FULL_SCALE_M = 0.12  # line offset that fills the offset gauge
GRID_M = (0.25, 0.5, 0.75, 1.0)
GEOMETRY_KEYS = ("cam_hfov_deg", "cam_height_cm", "cam_pitch_deg", "tape_width_cm", "tophat_min",
                 "view_far_cm")


def solve_pitch_fov(height_m, frame_w, frame_h, marks, yaw_deg=0.0):
    """Camera tilt and field of view from two tape strips on the floor.

    marks: [(image_row_in_pixels, distance_m), (image_row, distance_m)] (or (column, row, distance_m)), the distance
    being measured on the floor, along the car, from the point right under the lens. With the head looking straight
    ahead a floor point at distance Z is seen at a depression angle atan(H / Z) below the horizontal, and its image
    row v is atan((v - cy) / fy) below the optical axis, so
        atan(H / Z) = tilt + atan((v - cy) / fy).
    Two strips give two such equations for the two unknowns (tilt, fy). The height H must be measured.
    When the head is panned (yaw_deg != 0) a strip across the car is slanted in the picture: the straight-ahead
    solution is then refined (Newton) with the column of each mark. Returns (pitch_deg, hfov_deg), or None when the
    marks cannot be right."""
    marks = [(frame_w / 2.0, m[0], m[1]) if len(m) == 2 else tuple(m) for m in marks]
    (u1, v1, z1), (u2, v2, z2) = sorted(marks, key=lambda m: m[2])      # near strip first
    if not (z1 > 0.02 and z2 > z1 and v1 > v2):                          # the farther strip must be higher in the image
        return None
    cy = frame_h / 2.0
    wanted = math.atan(height_m / z1) - math.atan(height_m / z2)

    def gap(fy):
        return math.atan((v1 - cy) / fy) - math.atan((v2 - cy) / fy) - wanted

    lo, hi = 60.0, 5000.0
    if gap(lo) * gap(hi) > 0:
        return None
    for _ in range(80):
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if gap(lo) * gap(mid) > 0 else (lo, mid)
    fy = (lo + hi) / 2.0
    pitch = math.degrees(math.atan(height_m / z1) - math.atan((v1 - cy) / fy))
    if abs(yaw_deg) > 0.05:
        pitch, fy = _refine_with_yaw(height_m, frame_w, frame_h, [(u1, v1, z1), (u2, v2, z2)], yaw_deg, pitch, fy)
        if pitch is None:
            return None
    hfov = math.degrees(2.0 * math.atan((frame_w / 2.0) / fy))
    if not (0.0 <= pitch <= 85.0 and 30.0 <= hfov <= 130.0):
        return None
    return pitch, hfov


def _refine_with_yaw(height_m, w, h, marks, yaw_deg, pitch, fy):
    """Newton iterations on (pitch, fy) so that each mark's floor distance Z equals its measured distance."""
    us = np.array([m[0] for m in marks], float)
    vs = np.array([m[1] for m in marks], float)
    zs = np.array([m[2] for m in marks], float)

    def resid(x):
        cam = CameraModel(width=w, height=h, hfov_deg=math.degrees(2 * math.atan(w / 2.0 / x[1])),
                          height_m=height_m, pitch_deg=x[0], yaw_deg=yaw_deg)
        _, Z = cam.pixel_to_ground(us, vs)
        return np.asarray(Z, float) - zs

    x = np.array([pitch, fy], float)
    for _ in range(30):
        r = resid(x)
        if not np.all(np.isfinite(r)):
            return None, None
        if np.max(np.abs(r)) < 1e-7:
            break
        J = np.empty((2, 2))
        for k, step in enumerate((1e-4, 1e-2)):
            dx = np.zeros(2)
            dx[k] = step
            J[:, k] = (resid(x + dx) - r) / step
        try:
            delta = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            return None, None
        x = x + np.clip(delta, (-5.0, -200.0), (5.0, 200.0))
        if not (60.0 < x[1] < 5000.0):
            return None, None
    r = resid(x)
    return (float(x[0]), float(x[1])) if np.all(np.isfinite(r)) and np.max(np.abs(r)) < 1e-4 else (None, None)


def _fit(img, w=640, h=480):
    """Letterbox an image into w x h (nearest-neighbour: keeps masks crisp)."""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    out = np.zeros((h, w, 3), np.uint8)
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_NEAREST)
    if small.ndim == 2:
        small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    out[(h - nh) // 2:(h - nh) // 2 + nh, (w - nw) // 2:(w - nw) // 2 + nw] = small
    return out


class Perception:
    POSE_AWARE = True          # each frame is measured with the head pose it was taken with (other modules check it)
    POSE_REBUILD_DEG = 0.2     # bird's-eye homography / obstacle camera rebuilt when the head moved more than this
    TRACK_SHIFT_DEG = 0.3      # tape detector: its tracking mask is moved with the head beyond this ...
    TRACK_RESET_DEG = 3.0      # ... and forgotten beyond this (the image changed too much to trust it)
    WIDTH_ABSURD = 10.0        # a NEW band this many times wider / thinner than the tape is rejected whatever its
                               # score while the geometry is not trusted. [P2] Was 4.5, for a calibration wrong by
                               # 2-3x with a 5 cm tape; the team's tape is 3 cm and the same wrong geometry (the
                               # saved one of the first runs) measures it 5-9x as wide.
    WIDTH_PITCH_DEG = 2.0      # [P2] pitch uncertainty of a trusted calibration, for the width tolerance (see below)
    SIMPLE_LIMIT_MARGIN = 0.04 # simple detector: also ignore this fraction of the height just below the floor
                               # limit (the skirting board and its bright rim)

    def __init__(self, cfg):
        self.cfg = cfg
        self.simple = LineTracker()
        self._det = None
        self._geom_key = None
        self._tape = None
        self._tape_key = None
        self.marks = []              # distances (m) typed in the calibration dialog, drawn in amber
        self.tape_model_path = DEFAULT_MODEL_PATH
        self.obstacle_colour_path = DEFAULT_COLOUR_PATH
        self._obs, self._obs_key, self._obs_colour = None, None, None
        self._obs_track = None       # (distance m, hits, time) of the nearest obstacle on the path
        self._tape_model = None      # TapeClassifier once loaded, False when there is no model file
        self.frame_size = (640, 480)
        # pose_at(ts) -> CameraPose or None: the camera's yaw / pitch when the frame was taken (set by core from
        # the servo history). Used by camera_model() so pixels map to the floor correctly while the head moves.
        self.pose_at = None
        self.pose = None             # CameraPose of the last processed frame
        self.probe = None            # probe(frame, res): calibration measurements, run in the vision thread
        # [P] round 4: where the floor ends in the picture, and "does it move like the floor?"
        self.floor = FloorModel()
        self.floor_limit = None      # FloorLimit of the last processed frame (None: not estimated)
        self.ground_motion = GroundMotion()
        self.motion = None           # ground_motion.MotionHistory, set and fed by core (None: no motion check)
        self.calib_draw = None       # calib_draw(img, res): calibration overlay on the camera views
        # [ATLAS] the December 2026 model: its own vision + floor map (car/atlas/); used when auto_model == "atlas"
        self.atlas = AtlasEngine(cfg)

    # -- camera geometry ---------------------------------------------------------------
    def frame_pose(self, ts):
        """Head pose when a frame was taken: from the servo history (core), else the reference pose."""
        pose = None
        if self.pose_at is not None and ts is not None:
            try:
                pose = self.pose_at(ts)
            except Exception as e:      # a bad history must never stop the vision
                print("pose error:", repr(e))
        return pose if pose is not None else reference_pose(self.cfg)

    def camera_model(self, w=None, h=None, pose=None):
        """Camera model at `pose` (default: the pose of the last processed frame, else the reference pose)."""
        w, h = w or self.frame_size[0], h or self.frame_size[1]
        pose = pose or self.pose or reference_pose(self.cfg)
        return camera_for_pose(self.cfg, pose, w, h)

    def calibrate_pitch(self, v_frac, distance_m, u_frac=0.5):
        """Camera angle (at the current head pose) from one floor mark at a known distance.
        v_frac / u_frac = image row / column of the click, 0 top/left .. 1 bottom/right."""
        cam = self.camera_model()
        return calibrate_pitch(cam, v_frac * cam.height - 0.5, distance_m, u_frac * cam.width - 0.5)

    def calibrate_geometry(self, marks):
        """marks: [(image_row_fraction 0..1, distance_m)] or [(column_fraction, row_fraction, distance_m)] x 2
        -> (pitch_deg at the current head pose, hfov_deg) or None."""
        w, h = self.frame_size
        px = [(0.5 * w - 0.5, m[0] * h - 0.5, m[1]) if len(m) == 2 else (m[0] * w - 0.5, m[1] * h - 0.5, m[2])
              for m in marks]
        yaw = (self.pose or reference_pose(self.cfg)).yaw_deg
        return solve_pitch_fov(float(self.cfg["cam_height_cm"]) / 100.0, w, h, px, yaw)

    @staticmethod
    def _cam_moved(a, b, tol_deg):
        """Has the camera changed enough to rebuild what was computed from it?"""
        return (a is None or abs(a.yaw_deg - b.yaw_deg) > tol_deg or abs(a.pitch_deg - b.pitch_deg) > tol_deg
                or abs(a.hfov_deg - b.hfov_deg) > 1e-6 or abs(a.height_m - b.height_m) > 5e-4
                or abs(a.lens_x_m - b.lens_x_m) > 5e-4 or abs(a.lens_z_m - b.lens_z_m) > 5e-4
                or abs(a.roll_deg - b.roll_deg) > tol_deg)

    def _detector(self, cam=None):
        c = self.cfg
        key = tuple(c[k] for k in GEOMETRY_KEYS)
        if key != self._geom_key:
            tape = float(c["tape_width_cm"]) / 100.0
            lc = LineConfig(px_per_m=PX_PER_M, line_width_m=tape, tophat_width_m=max(0.06, 3.3 * tape),
                            tophat_min=int(c["tophat_min"]),
                            z_range=(0.15, float(c["view_far_cm"]) / 100.0))
            last_x = self._det.last_x if self._det is not None else None
            self._det = LineDetector(cam or self.camera_model(), lc)
            self._det.last_x = last_x          # (car frame: still valid after the head moved)
            self._geom_key = key
        det = self._det
        if cam is not None and self._cam_moved(det.camera, cam, self.POSE_REBUILD_DEG):
            det.camera = cam
            det._size_cache = None             # homography and valid area are rebuilt at the next frame
        return det

    def _tape_detector(self, cam=None):
        c = self.cfg
        key = tuple(c[k] for k in ("cam_hfov_deg", "cam_height_cm", "cam_pitch_deg", "tape_width_cm",
                                   "cam_roll_deg", "cam_mount_yaw_deg", "tape_proc_height", "tape_contrast",
                                   "tape_min_score", "tape_gap_cm", "tape_learned", "tape_model_weight",
                                   "tape_colour_memory", "tape_top_start", "vision_fast", "tape_floor_jump"))
        if key != self._tape_key:
            model = None
            if c["tape_learned"]:
                if self._tape_model is None:
                    self._tape_model = TapeClassifier.load(self.tape_model_path) or False
                model = self._tape_model or None
            tc = TapeConfig(proc_height=int(c["tape_proc_height"]), contrast_min=int(c["tape_contrast"]),
                            min_score=float(c["tape_min_score"]), tape_width_m=float(c["tape_width_cm"]) / 100.0,
                            gap_max_m=float(c["tape_gap_cm"]) / 100.0, model=model,
                            model_weight=float(c["tape_model_weight"]), colour_memory=bool(c["tape_colour_memory"]),
                            top_start_policy=bool(c["tape_top_start"]), fast=bool(c["vision_fast"]),
                            floor_jump=float(c["tape_floor_jump"]) or None)
            old = self._tape
            self._tape = TapeDetector(cam or self.camera_model(), tc)
            if old is not None:
                self._tape.colour = old.colour          # what was learned about the tape colour is kept
            self._tape_key = key
        if cam is not None:
            self._move_tape_camera(self._tape, cam)
        return self._tape

    def _move_tape_camera(self, det, cam):
        """Give the tape detector the camera of this frame, keeping what it remembers (colour memory, horizon
        estimates, tracking mask) consistent with the new head pose. Cheap: no image is processed; when the
        head moved, only the small tracking mask is warped."""
        old = det.camera
        det.camera = cam
        if old is None or old is cam:
            return
        moved = max(abs(old.yaw_deg - cam.yaw_deg), abs(old.pitch_deg - cam.pitch_deg))
        if moved > self.TRACK_RESET_DEG:
            det.prev_mask = None               # image-space tracking bonus: the tape is elsewhere in the picture now
            det.h_est = []
            return
        H = int(det.cfg.proc_height)
        W = det.prev_mask.shape[1] if det.prev_mask is not None else max(8, int(cam.width * H / cam.height))
        if det.h_est and abs(old.pitch_deg - cam.pitch_deg) > 1e-4:
            # horizon estimates are image rows: they move with the pitch
            dv = cam.for_size(W, H).horizon_v() - old.for_size(W, H).horizon_v()
            det.h_est = [v + dv for v in det.h_est]
        if det.prev_mask is not None and moved > self.TRACK_SHIFT_DEG:
            a, b = old.for_size(W, H), cam.for_size(W, H)
            Hrot = b.K() @ b.R() @ a.R().T @ np.linalg.inv(a.K())    # pure head rotation: old pixel -> new pixel
            det.prev_mask = cv2.warpPerspective(det.prev_mask.astype(np.uint8), Hrot, (W, H),
                                                flags=cv2.INTER_NEAREST) > 0

    # -- obstacles ----------------------------------------------------------------------
    def obstacles(self, frame, res, now, corridor_half_m=0.12):
        """Camera obstacles (every few frames, from the vision thread). Sets res.obstacle = the nearest one in the
        corridor the car sweeps along the line, with how many detections in a row saw it ("hits"). Measured with
        the camera of res's frame (its head pose), so distances are in the car frame."""
        c = self.cfg
        h, w = frame.shape[:2]
        cam = self.view_camera(res, w, h)
        key = bool(c["obstacle_learned"])
        if key != self._obs_key or self._obs is None:
            colour = None
            if c["obstacle_learned"]:
                if self._obs_colour is None:
                    self._obs_colour = ObstacleColour.load(self.obstacle_colour_path) or False
                colour = self._obs_colour or None
            self._obs = ObstacleDetector(cam, colour=colour)
            self._obs_key = key
        if self._cam_moved(self._obs.camera, cam, self.POSE_REBUILD_DEG):
            self._obs.camera = cam
            self._obs._size = None             # its processing-size camera is rebuilt
        found = self._obs.detect(frame, now)
        path = res.path_m if res.found and res.path_m else None
        ahead = [o for o in found if lateral_gap(o, path, corridor_half_m) <= 0.0]
        res.debug["obstacles"] = found
        if not ahead:
            self._obs_track = None
            res.obstacle = None
            return
        o = ahead[0]
        hits = 1
        if self._obs_track is not None and abs(self._obs_track[0] - o.distance_m) < 0.15 and now - self._obs_track[2] < 0.6:
            hits = self._obs_track[1] + 1
        self._obs_track = (o.distance_m, hits, now)
        res.obstacle = dict(o.as_dict(), distance_m=o.distance_m, kind=o.kind, hits=hits)

    def relearn_tape_colour(self):
        """Forget the remembered tape colour: it is learned again from the next clear detections."""
        if self._tape is not None:
            self._tape.colour.reset()

    # -- detection ----------------------------------------------------------------------
    def process(self, frame, ts, frame_id):
        laps = self.ms = Laps()          # [P3] milliseconds per stage -> res.debug["ms"] (tools/bench_cpu.py)
        h, w = frame.shape[:2]
        self.frame_size = (w, h)
        pose = self.pose = self.frame_pose(ts)
        cam = self.camera_model(w, h, pose)
        mode = self.cfg["vision_mode"]
        laps.lap("camera_model")
        # [P] where the floor ends in this frame (geometry + the picture + memory): shared by every detector
        fl = self.floor_limit = self._floor_limit(frame, cam, ts)
        laps.lap("floor_model")
        if self.atlas_on():
            snap = self.atlas.process(frame, ts, cam, None if fl is None or fl.v <= 0 else fl.v, now=ts)
            res = atlas_views.to_result(snap, ts, frame_id, cam, float(self.cfg["min_line_cm"]) / 100.0)
            laps.add({k: v for k, v in snap.ms.items()}, "atlas.")
        elif mode == "simple":
            res = self.simple.process(frame, self.cfg, ts, frame_id,
                                      floor_limit=None if fl is None or fl.v <= 0 else
                                      (fl.v / h + self.SIMPLE_LIMIT_MARGIN, fl.slope))
        elif mode == "tape":
            res = self._process_tape(frame, ts, frame_id, cam)
        else:
            res = self._process_birdseye(frame, ts, frame_id, cam)
        res.cam_yaw_deg, res.cam_pitch_deg = float(pose.yaw_deg), float(pose.pitch_deg)
        res.debug["cam"], res.debug["pose"] = cam, pose
        if fl is not None:
            res.floor_limit_v = round(float(fl.v), 1)
            res.debug["floor"] = fl
        laps.lap("detector")
        if self.probe is not None:
            try:
                self.probe(frame, res)
            except Exception as e:  # a calibration bug must not stop the vision
                print("calibration probe error:", repr(e))
            laps.lap("calib_probe")
        det_ms = getattr(res.debug.get("det"), "ms", None) if res.debug else None
        if det_ms:
            laps["detector"] = max(laps["detector"] - sum(det_ms.values()), 0.0)   # (what is left: set-up, post)
            laps.add(det_ms, "tape.")
        res.debug["ms"] = laps
        return res

    def geometry_trusted(self):
        """Has the camera geometry really been calibrated on this car? `cam_calibrated` alone was True on the first
        real runs with a geometry wrong by 2-3x (old procedure, head moved afterwards); the calibration wizard
        records its steps in `cam_calib_done`. ([G] owns the calibration: adapt this one place if the flags change.)
        [G] also not when the smart calibration scored low, nor while the driving self-check (car/calib_watch.py)
        says the tape does not measure its real width (camera knocked or remounted)."""
        from .calib_watch import geometry_trusted
        return geometry_trusted(self.cfg, getattr(self, "geometry_suspect", False))

    def _floor_limit(self, frame, cam, ts):
        """The estimated end of the floor in this frame (car/floor_model.py), or None when switched off."""
        if not self.cfg["floor_limit_auto"]:
            return None
        try:
            self.floor.fast = bool(self.cfg["vision_fast"])
            return self.floor.update(frame, cam, ts, calibrated=self.geometry_trusted())
        except Exception as e:      # an estimate must never stop the vision
            print("floor limit error:", repr(e))
            return None

    def _process_birdseye(self, frame, ts, frame_id, cam):
        h, w = frame.shape[:2]
        det = self._detector(cam)
        m = det.detect(frame)
        res = TrackResult(ts=ts, frame_id=frame_id, size=(w, h), metric=True,
                          thr=int(self.cfg["tophat_min"]))
        res.debug = {"m": m, "det": det}
        res.white_frac = float(np.count_nonzero(m.mask)) / max(1, m.mask.size)
        if not m.found:
            res.reason = "no line in view"
            return res
        res.found, res.reason = True, "ok"
        res.offset_m = m.offset_cm / 100.0
        res.heading_deg = m.angle_deg
        res.curvature, res.visible_m, res.conf = m.curvature, m.visible_until_m, m.confidence
        res.junction_m, res.junction_branches = m.junction_m, m.junction_branches
        res.coef, res.z_span = m.coef, m.z_span
        res.points_m, res.points_px = m.points_m, m.points_px
        res.err = res.err_near = float(np.clip(res.offset_m / OFFSET_FULL_SCALE_M, -1, 1))
        z_far = min(m.z_span[1], det.cfg.z_ref + 0.3)
        res.err_far = float(np.clip(np.polyval(m.coef, z_far) / OFFSET_FULL_SCALE_M, -1, 1))
        return res

    def _process_tape(self, frame, ts, frame_id, cam=None):
        """Aymen's tape detector: the same measurements as the bird's-eye detector, found by scoring candidates on
        shape (sharp edges, perspective, no glare) instead of "bright and thin", so bright reflections lose."""
        h, w = frame.shape[:2]
        det = self._tape_detector(cam if cam is not None else self.camera_model(w, h))
        # [P] the floor limit and the motion check of this frame
        fl, k = self.floor_limit, det.cfg.proc_height / h
        det.floor_limit = None if fl is None else (fl.v * k, fl.slope, fl.conf)
        det.motion_scorer = None
        if self.cfg["tape_ground_motion"] and self.motion is not None and ts is not None:
            det.motion_scorer = lambda cands, mask, cam_p, top: self.ground_motion.score(
                cands, mask, cam_p, ts, lambda a, b: self.motion.between(a, b, self.cfg), top)
        m = det.detect(frame)
        res = TrackResult(ts=ts, frame_id=frame_id, size=(w, h), metric=True, thr=int(self.cfg["tape_contrast"]))
        res.debug = {"m": m, "det": det, "tape": True}
        res.blur = float(getattr(m, "blur", 0.0))
        res.alternatives = list(getattr(m, "alternatives", []))
        res.evidence = dict(getattr(m, "evidence", {}) or {"blur": round(res.blur, 2)})
        # [C2] image quality (scattered reflections, burnt-out floor) for the gaze controller and the logs
        res.clutter, res.glare_frac = float(getattr(m, "clutter", 0.0)), float(getattr(m, "glare_frac", 0.0))
        tape_mask = getattr(m, "tape_mask", None)
        res.white_frac = 0.0 if tape_mask is None else float(np.count_nonzero(tape_mask)) / tape_mask.size
        if not m.found or len(m.points_m) < 2:
            best = max((c.score for c in getattr(m, "candidates", [])), default=None)
            res.reason = "no tape in view" if best is None else f"no candidate looks like tape (best score {best:.1f})"
            if getattr(m, "hypothesis", None):
                res.reason = m.hypothesis
            return res
        # [P] The metric width is EVIDENCE, not a veto: on the first real runs the calibration was wrong by 2-3x and
        # the real tape was thrown away as "a 12-19 cm wide band". The measured width is always reported
        # (evidence.width_m: the calibration can correct itself with it). While the geometry is NOT trusted
        # (geometry_trusted(): the calibration wizard has not run), the band is rejected only when it is not the
        # line of the last frames AND is a weak candidate or absurdly wide / thin (WIDTH_ABSURD). With a trusted
        # geometry the check is strict, as before.
        width = self._tape_width_m(m, det)
        tape, tol = float(self.cfg["tape_width_cm"]) / 100.0, float(self.cfg["tape_width_tol"])
        # [P2] A width measured far away, seen at a grazing angle, is only as good as the camera pitch: a pitch
        # error dp scales floor distances by about 1 + dp / tan(view angle). With a narrow lens looking only ~15 deg
        # down (the first recordings: a cropped 22 deg picture), tape 50 cm ahead is seen 7 deg down: 1 deg of pitch
        # is 15 % of width. The tolerance widens accordingly (a steep view, 30 deg and more, barely changes it).
        view = getattr(m, "width_view_deg", None)
        if view is not None:
            tol *= 1.0 + math.radians(self.WIDTH_PITCH_DEG) / max(math.tan(math.radians(view)), 0.05)
        ev = res.evidence
        if width is not None:
            ev["width_m"] = round(width, 4)
            # [P2] too thin: the bright band across the tape (a lower bound only when the band runs out of the
            # picture: then unknown); too wide: the band, but at most 1.5x the selected pixels alone (a glow
            # attached to the tape is not counted; the selected piece is often a trimmed part of the band)
            core = getattr(m, "width_core", None)
            partial = bool(getattr(m, "width_partial", False))
            wide = width if core is None else min(width, 1.5 * core)
            ev["width_ok"] = True
            if wide > tape * tol:
                ev["width_ok"], width = False, wide         # (the reason names the width that failed)
            elif width < tape / tol:
                ev["width_ok"] = None if partial else False  # partial: part of the band is out of the picture
            if partial:
                ev["width_partial"] = True
        if self.cfg["check_tape_width"] and self.cfg["cam_calibrated"] and ev.get("width_ok") is False:
            ratio = max(width / tape, tape / max(width, 1e-4))
            weak = not ev.get("tracked") and (ev.get("score", 0.0) < det.cfg.min_score + 0.5
                                              or ratio > self.WIDTH_ABSURD)
            if weak or self.geometry_trusted():
                res.reason = f"a {width * 100:.0f} cm wide band is not the {tape * 100:g} cm tape"
                det.forget_line()
                res.alternatives = ([{"path_m": [(round(float(x), 3), round(float(z), 3)) for x, z in m.points_m],
                                      "score": ev.get("score"), "p_tape": None, "why": "wrong width"}]
                                    + res.alternatives)[:3]
                return res
        P = np.array(m.points_m)                       # (X, Z) on the floor
        path = getattr(m, "path_m", None)
        if path is not None and len(path) >= 3:
            # The traced tape is ordered along the line and may turn a corner (then X is no function of Z).
            # The polynomial (offset, heading, curvature for the gauges) uses the part before it turns sideways;
            # the pilot uses the whole polyline.
            dz = np.diff(path[:, 1])
            k = int(np.argmax(dz < 0.004)) + 1 if np.any(dz < 0.004) else len(path)
            if path[k - 1, 1] - path[0, 1] >= 0.06:      # enough of it heads away from the car
                P = path[:k]
            res.path_m = [(round(float(x), 4), round(float(z), 4)) for x, z in path]
            res.gaps_m = list(getattr(m, "gaps_m", []))
            res.end_in_view = getattr(m, "end_in_view", None)
        near = P[P[:, 1] <= float(self.cfg["view_far_cm"]) / 100.0]   # tight bends are fitted better over a short range
        P = near if len(near) >= 3 else P
        # [E] A parabola through a short piece, evaluated beyond it, is wild: the simulator's low camera (8 cm) saw
        # the tape only from 11 to 17 cm, and the parabola gave "offset +25 cm, angle 73 deg" at z_ref = 30 cm for a
        # tape straight under the car, so the autopilot refused to start ("no steady line"). Degree 2 needs 15 cm of
        # tape; angle and curvature are read where the tape was seen, the offset at z_ref along that tangent.
        span = float(np.ptp(P[:, 1]))
        deg = 2 if len(P) >= 5 and span >= 0.15 else 1
        coef = np.polyfit(P[:, 1], P[:, 0], deg)
        poly, z_ref = np.poly1d(coef), det.cfg.z_ref
        z_eval = min(max(z_ref, float(P[:, 1].min())), float(P[:, 1].max()))
        slope = float(poly.deriv()(z_eval))
        res.found, res.reason = True, "ok"
        res.offset_m = float(poly(z_eval)) + slope * (z_ref - z_eval)
        res.heading_deg = math.degrees(math.atan(slope))
        res.curvature = float(poly.deriv(2)(z_eval)) / (1 + slope ** 2) ** 1.5 if deg == 2 else 0.0
        res.visible_m, res.conf = float(P[:, 1].max()), m.confidence
        if ev.get("width_ok") is False:
            res.conf *= 0.8          # followed, but the geometry and the band disagree: a little less sure
        res.coef, res.z_span = tuple(float(v) for v in coef), (float(P[:, 1].min()), float(P[:, 1].max()))
        res.points_m, res.points_px = m.points_m, m.points_px
        res.turn_ahead = bool(getattr(m, "turn_ahead", False))
        res.err = res.err_near = float(np.clip(res.offset_m / OFFSET_FULL_SCALE_M, -1, 1))
        z_far = min(res.z_span[1], det.cfg.z_ref + 0.3)
        res.err_far = float(np.clip(np.polyval(res.coef, z_far) / OFFSET_FULL_SCALE_M, -1, 1))
        return res

    @staticmethod
    def _tape_width_m(m, det):
        """Real width of the selected band, from the calibrated camera (None if it cannot be measured).

        A reflection streak is usually much wider (or thinner) than the tape; this is only meaningful once the
        camera geometry is calibrated.
        [P2] Measured ACROSS the traced tape on the floor when the detector traced it (TapeDetector._cross_width:
        right on bends and on bands that cross the picture sideways); else from horizontal rows of pixels."""
        if getattr(m, "path_m", None) is not None:
            w = getattr(m, "width_m", None)
            return None if w is None else float(w)     # (too short a piece to measure across: unknown)
        tape, pts = getattr(m, "tape_mask", None), m.points_px
        if tape is None or len(pts) < 3:
            return None
        h = tape.shape[0]
        widths = []
        for _, py in pts[:max(3, len(pts) // 2)]:                 # the near half of the tape: best resolution
            row = int(min(max(py / m.scale, 0), h - 1))
            cols = np.nonzero(tape[row])[0]
            if cols.size < 3 or cols.min() <= 1 or cols.max() >= tape.shape[1] - 2:
                continue                                           # ([P2] cut by the picture's side: not a width)
            X, Z = det.cam.pixel_to_ground(np.array([cols.min(), cols.max() + 1.0]), np.array([row, row], float))
            if np.all(np.isfinite(Z)):
                widths.append(abs(float(X[1] - X[0])))
        if len(widths) < 2:
            return None
        slant = max(math.cos(math.radians(getattr(m, "image_angle_deg", 0.0))), 0.3)   # a slanted band cuts wider
        return float(np.median(widths)) * slant

    # -- views --------------------------------------------------------------------------
    def render(self, view, frame, res):
        img = self._render(view, frame, res)
        if view == "overlay" and res.debug.get("obstacles"):
            for o in res.debug["obstacles"]:
                x, y, bw, bh = o.box_px
                on = res.obstacle is not None and abs(res.obstacle["distance_m"] - o.distance_m) < 1e-6
                col = (40, 40, 255) if on else (0, 160, 255)
                cv2.rectangle(img, (x, y), (x + bw, y + bh), col, 2)
                cv2.putText(img, f"{o.kind} {o.distance_m * 100:.0f} cm", (x, max(y - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        if view in ("raw", "overlay") and (self.cfg["show_rings"] or self.marks):
            img = self._distance_rings(img if view == "overlay" else img.copy(), grid=bool(self.cfg["show_rings"]),
                                       res=res)
        if view in ("raw", "overlay") and self.calib_draw is not None:
            img = img.copy() if img is frame else img
            try:
                self.calib_draw(img, res)
            except Exception as e:
                print("calibration overlay error:", repr(e))
        return img

    def view_camera(self, res, w, h):
        """Camera model of the frame `res` came from (its head pose), at the size of the picture drawn on."""
        cam = res.debug.get("cam") if res is not None and res.debug else None
        return cam.for_size(w, h) if cam is not None else self.camera_model(w, h)

    def atlas_on(self):
        try:
            return self.cfg["auto_model"] == "atlas"
        except KeyError:
            return False

    def _render(self, view, frame, res):
        if res.debug.get("atlas") is not None:
            if view == "raw":
                return frame
            if view == "overlay":
                return atlas_views.overlay(frame, res, self.atlas)
            if view == "mask":
                return atlas_views.mask(res, self.atlas)
            return atlas_views.topview(res, self.atlas) if self.cfg["atlas_views"] else atlas_views.mask(res, self.atlas)
        if not res.metric:
            if view == "raw":
                return frame
            return {"overlay": lambda: simple_overlay(frame, res), "mask": lambda: simple_mask(res),
                    "pipeline": lambda: simple_pipeline(res)}[view]()
        if view == "raw":
            return frame
        tape = res.debug.get("tape")
        if view == "overlay":
            return self._tape_candidates(self._overlay(frame, res), res) if tape else self._overlay(frame, res)
        if view == "mask":
            return self._tape_mask_view(res) if tape else self._topview(res, "mask")
        return self._tape_pipeline(frame, res) if tape else self._pipeline(frame, res)

    # -- views of the tape detector -----------------------------------------------------
    def _tape_candidates(self, out, res):
        """Outline every candidate with its score: green = accepted as the tape, red = rejected."""
        m, det = res.debug["m"], res.debug["det"]
        for cand in getattr(m, "candidates", [])[:6]:
            if cand.contour is None:
                continue
            color = (0, 255, 0) if cand.score >= det.cfg.min_score else (70, 70, 255)
            cc = (cand.contour * m.scale).astype(np.int32)
            cv2.drawContours(out, [cc], -1, color, 1)
            cv2.putText(out, f"{cand.score:.1f}", (int(cc[:, 0, 0].min()), int(cc[:, 0, 1].min()) + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        return out

    def _tape_mask_view(self, res):
        m = res.debug["m"]
        img = cv2.cvtColor(m.mask, cv2.COLOR_GRAY2BGR)
        tape = getattr(m, "tape_mask", None)
        if tape is not None:
            img[tape] = (60, 230, 90)
        out = _fit(img)
        _label(out, "BRIGHTER THAN THE FLOOR (grey)  -  SELECTED TAPE (green)")
        return out

    def _tape_pipeline(self, frame, res):
        m, det = res.debug["m"], res.debug["det"]
        tile = (320, 240)
        tape = getattr(m, "tape_mask", None)
        lit = np.clip(m.loc.astype(np.int16) * 4, 0, 255).astype(np.uint8)
        sel = m.img.copy()
        if tape is not None:
            sel[tape] = (0.4 * sel[tape] + 0.6 * np.array((60, 230, 90))).astype(np.uint8)
        scored = cv2.resize(self._tape_candidates(frame.copy(), res), tile, interpolation=cv2.INTER_AREA)
        tiles = [
            ("1 CAMERA + WHITE BALANCE", cv2.resize(m.img, tile, interpolation=cv2.INTER_AREA)),
            ("2 BRIGHTER THAN THE FLOOR", _fit(lit, *tile)),
            ("3 CANDIDATES (sharp edges cut)", _fit(m.mask, *tile)),
            ("4 SCORED: green = tape, red = rejected", scored),
            ("5 SELECTED TAPE", cv2.resize(sel, tile, interpolation=cv2.INTER_AREA)),
            (f"6 off {res.offset_m * 100:+.1f} cm  conf {res.conf:.2f}",
             cv2.resize(self._overlay(frame, res), tile, interpolation=cv2.INTER_AREA)),
        ]
        for name, img in tiles:
            _label(img, name)
        return np.vstack([np.hstack([t[1] for t in tiles[:3]]), np.hstack([t[1] for t in tiles[3:]])])

    def _distance_rings(self, img, grid=True, res=None):
        """Lines across the floor at known distances from the point under the lens, drawn with the camera of THIS
        frame (its head pose): where the car believes 25, 50, 75, 100 cm are. They stay on the same floor spots
        while the head moves (if the calibration is right). Lay a tape strip at a measured distance: if the
        calibration is right, it sits on the ring. The thicker orange lines are D1 / D2, the distances typed in the
        calibration dialog; one that falls outside the picture is shown by an arrow at the edge."""
        h, w = img.shape[:2]
        cam = self.view_camera(res, w, h)
        rings = [(z, (255, 200, 60), 1, f"{int(z * 100)} cm", None) for z in GRID_M] if grid else []
        rings += [(d, (0, 150, 255), 3, f"D{i + 1} = {d * 100:g} cm", f"D{i + 1}") for i, d in enumerate(self.marks)]
        xs = np.linspace(-0.6, 0.6, 49)
        for z, color, thick, text, tag in rings:
            zs = np.full_like(xs, z)
            front = cam.ground_depth(xs, zs) > 0.03            # points behind the lens would come back mirrored
            uv = cam.ground_to_pixel(xs[front], zs[front]) if front.sum() >= 2 else np.zeros((0, 2))
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            if inside.any():
                pts = np.clip(uv, -5000, 5000).astype(np.int32)
                cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, color, thick, cv2.LINE_AA)
                u1, v1 = uv[inside][-1]
                cv2.putText(img, text, (int(min(u1, w - 130)) + 4, int(min(max(v1, 18.0), h - 4.0)) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55 if tag else 0.45, color, 2 if tag else 1, cv2.LINE_AA)
            elif tag:
                above = bool(len(uv) == 0 or uv[len(uv) // 2, 1] < h / 2)
                where = "above" if above else "below"
                row = 16 + 18 * int(tag[1:]) if above else h - 14 - 18 * (len(self.marks) - int(tag[1:]))
                cv2.putText(img, f"{'^' if above else 'v'} {tag} ({z * 100:g} cm) is {where} the picture: "
                                 f"tilt the camera {'up' if above else 'down'} or check the calibration",
                            (8, row), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        return img

    def _project(self, res, X, Z):
        # (the tape detector's own camera is at its processing size: project with the frame's camera)
        cam = self.view_camera(res, *res.size)
        return cam.ground_to_pixel(np.asarray(X, float), np.asarray(Z, float))

    def _overlay(self, frame, res):
        out = frame.copy()
        det = res.debug["det"]
        h, w = out.shape[:2]
        # the car's axis on the floor (it is the image centre only when the head looks straight ahead)
        cam = self.view_camera(res, w, h)
        za = np.linspace(0.05, 2.0, 40)
        front = cam.ground_depth(np.zeros_like(za), za) > 0.03
        if front.sum() >= 2:
            axis = np.clip(cam.ground_to_pixel(np.zeros(int(front.sum())), za[front]), -5000, 5000).astype(np.int32)
            cv2.polylines(out, [axis.reshape(-1, 1, 2)], False, (255, 220, 0), 1, cv2.LINE_AA)
        if res.found and res.coef is not None:
            zs = np.linspace(res.z_span[0], res.z_span[1], 24)
            xs = np.polyval(res.coef, zs)
            tint = out.copy()
            contours = res.debug["m"].contours[:1] if res.debug.get("tape") and getattr(res.debug["m"], "contours", None) else None
            if contours:            # the tape detector knows the real outline: show it, whatever the calibration
                cv2.drawContours(tint, contours, -1, (60, 230, 90), -1)
            else:                   # otherwise the tape band as the calibrated geometry predicts it
                half = float(self.cfg["tape_width_cm"]) / 200.0
                left = self._project(res, xs - half, zs)
                right = self._project(res, xs + half, zs)
                cv2.fillPoly(tint, [np.vstack([left, right[::-1]]).astype(np.int32)], (60, 230, 90))
            out = cv2.addWeighted(tint, 0.5, out, 0.5, 0)
            center = self._project(res, xs, zs).astype(np.int32)
            cv2.polylines(out, [center.reshape(-1, 1, 2)], False, (0, 220, 255), 2, cv2.LINE_AA)
            for p in res.points_px:
                cv2.circle(out, (int(p[0]), int(p[1])), 5, (0, 220, 255), -1, cv2.LINE_AA)
            _label(out, f"off {res.offset_m * 100:+.1f} cm  ang {res.heading_deg:+.0f}  "
                        f"curv {res.curvature:+.2f}  seen {res.visible_m * 100:.0f} cm", (8, h - 10))
        else:
            _label(out, "LINE LOST - " + res.reason, (10, h - 12), (80, 80, 255), 0.55)
        return out

    def _topview_canvas(self, res, base):
        """Top-view image with the fitted path drawn on it (top-view pixel = (X - x0, zmax - Z) * px_per_m)."""
        det = res.debug["det"]
        c = det.cfg
        img = base if base.ndim == 3 else cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
        img = img.copy()

        def px(X, Z):
            return int((X - c.x_range[0]) * c.px_per_m), int((c.z_range[1] - Z) * c.px_per_m)

        for z in GRID_M:
            if z < c.z_range[1]:
                cv2.line(img, px(c.x_range[0], z), px(c.x_range[1], z), (120, 90, 30), 1)
        cv2.line(img, px(0, c.z_range[0]), px(0, c.z_range[1]), (120, 90, 30), 1)
        if res.found and res.coef is not None:
            zs = np.linspace(res.z_span[0], res.z_span[1], 24)
            pts = np.array([px(np.polyval(res.coef, z), z) for z in zs], np.int32)
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (0, 220, 255), 1, cv2.LINE_AA)
            for X, Z in res.points_m:
                cv2.circle(img, px(X, Z), 3, (60, 90, 255), -1)
        return img

    def _topview(self, res, which):
        m = res.debug["m"]
        base = m.mask if which == "mask" else m.topview
        out = _fit(self._topview_canvas(res, base))
        _label(out, f"TOP VIEW {which.upper()}  1 m grid in 25 cm steps")
        return out

    def _pipeline(self, frame, res):
        m = res.debug["m"]
        tile = (320, 240)
        small = cv2.resize(frame, tile, interpolation=cv2.INTER_AREA)
        tophat = cv2.convertScaleAbs(m.tophat, alpha=4.0)
        tiles = [
            ("1 CAMERA", small),
            ("2 BIRD'S-EYE FLOOR", _fit(m.topview, *tile)),
            ("3 TOP-HAT (thin bright)", _fit(tophat, *tile)),
            ("4 MASK", _fit(m.mask, *tile)),
            ("5 PATH (metres)", _fit(self._topview_canvas(res, m.topview), *tile)),
            (f"6 off {res.offset_m * 100:+.1f} cm  conf {res.conf:.2f}",
             cv2.resize(self._overlay(frame, res), tile, interpolation=cv2.INTER_AREA)),
        ]
        for name, img in tiles:
            _label(img, name)
        return np.vstack([np.hstack([t[1] for t in tiles[:3]]), np.hstack([t[1] for t in tiles[3:]])])
