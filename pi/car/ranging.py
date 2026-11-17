"""Distance sensor ("radar") + camera obstacles -> one obstacle distance for the pilot (Aymen KHECHINE, Nov 2026).

The sensor is the kit's ultrasonic module, read through the shield (register CMD_SONIC, as Freenove's mDev.py;
Freenove's own client sweeps it with the head servo in its "RADAR" mode). It is mounted on the camera head, so:
  * when the camera looks down at the line, the sensor looks down too and its beam hits the FLOOR at
    height / sin(tilt + half-beam). Echoes from that far (or farther) are the floor, not an obstacle; the sensor
    only covers the distance before that ("coverage");
  * when the head is panned away from straight ahead, the sensor does not look along the path.

Each source is good at something else:
  sensor  sees any solid object (glass, black, any colour), measures distance precisely, but not where or what;
  camera  sees far, knows where (on the line or beside it) and what, but can be fooled (a brown stain, a shadow).
Fusion:
  * both agree -> obstacle, distance mostly from the sensor;
  * sensor only -> obstacle (the camera missed it: unknown colour, a person's legs ...);
  * camera only, BEYOND the sensor's coverage -> obstacle: the car slows down to be able to stop before it, and
    when it gets within the coverage, the sensor decides;
  * camera only, WITHIN the coverage of a working sensor -> not confirmed (a flat thing on the floor): ignored.
"""
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

from .camera_pose import servo_to_pose

BEAM_HALF_DEG = 8.0          # effective half-angle of the HC-SR04 beam for floor echoes
MIN_CM, MAX_CM = 2.0, 300.0


class SonicSensor(threading.Thread):
    """Reads the ultrasonic sensor about 15 times a second; median of the last 5 good readings."""

    def __init__(self, hw, cfg, period_s=0.065):
        super().__init__(daemon=True, name="sonic")
        self.hw, self.cfg, self.period = hw, cfg, period_s
        self.samples = deque(maxlen=5)       # (time, cm)
        self.last_echo = 0.0                 # time of the last valid echo (floor echoes included)
        self._alive = True

    def stop(self):
        self._alive = False

    def run(self):
        while self._alive:
            if self.cfg["sonic_enabled"]:
                self.poll(time.time())
            time.sleep(self.period)

    def poll(self, now):
        try:
            cm = self.hw.sonic_cm()
        except Exception as e:      # a sensor error must never stop the car's other threads
            print("sonic error:", repr(e))
            cm = None
        if cm is not None and MIN_CM <= cm <= MAX_CM:
            self.samples.append((now, float(cm)))
            self.last_echo = now

    def reading_cm(self, now, max_age=0.5):
        vals = sorted(cm for t, cm in self.samples if now - t <= max_age)
        return vals[len(vals) // 2] if vals else None

    def working(self, now):
        return now - self.last_echo < 2.0


def sonic_coverage_m(cfg, tilt_deg=None, pan_deg=None):
    """How far the sensor can see an obstacle before its beam reaches the floor (m), or 0 if it does not look
    along the path. Head-mounted: it tilts and pans with the camera."""
    h = max(float(cfg["sonic_height_cm"]) / 100.0, 0.01)
    if cfg["sonic_mount"] == "head":
        # the sensor looks where the camera looks: same pose mapping as the camera (car/camera_pose.py)
        pose = servo_to_pose(cfg, float(cfg["cam_calib_pan"]) if pan_deg is None else pan_deg,
                             float(cfg["cam_calib_tilt"]) if tilt_deg is None else tilt_deg)
        if abs(pose.yaw_deg) > 15:
            return 0.0
        pitch = pose.pitch_deg
    else:
        pitch = 0.0
    down = math.radians(pitch + BEAM_HALF_DEG)
    floor = h / math.sin(down) if down > math.radians(1.0) else MAX_CM / 100.0
    return min(0.85 * floor, MAX_CM / 100.0)


@dataclass
class ObstacleView:
    distance_m: Optional[float] = None
    source: str = ""                 # "sensor", "camera", "camera+sensor", or "" (nothing)
    kind: str = ""
    confirmed: bool = False          # may stop the car
    note: str = ""

    def as_dict(self):
        return {"cm": None if self.distance_m is None else round(self.distance_m * 100), "source": self.source,
                "kind": self.kind, "confirmed": self.confirmed, "note": self.note}


def fuse(sonic_cm, sensor_working, coverage_m, camera_obstacle):
    """camera_obstacle: {"distance_m", "kind", "hits"} of the nearest obstacle on the path, or None."""
    d_s = None
    if sonic_cm is not None and coverage_m > 0:
        d = sonic_cm / 100.0
        if d < coverage_m:
            d_s = d                                     # (a longer echo is the floor, or nothing)
    d_c = camera_obstacle["distance_m"] if camera_obstacle else None
    kind = camera_obstacle.get("kind", "") if camera_obstacle else ""
    if d_s is not None and d_c is not None and abs(d_s - d_c) < 0.3 * max(d_c, 0.1) + 0.05:
        return ObstacleView(0.7 * d_s + 0.3 * d_c, "camera+sensor", kind, True)
    if d_s is not None and (d_c is None or d_s < d_c):
        return ObstacleView(d_s, "sensor", "unknown", True)
    if d_c is not None:
        if sensor_working and coverage_m > 0 and d_c < coverage_m - 0.05:
            return ObstacleView(None, "", "", False, f"camera saw a {kind} at {d_c * 100:.0f} cm, "
                                                     f"the sensor does not: ignored (flat?)")
        return ObstacleView(d_c, "camera", kind, camera_obstacle.get("hits", 1) >= 2)
    return ObstacleView()


HEADWAY_S = 0.8              # and never closer than 0.8 s of driving to the stopping point: a gentle approach
                             # that also absorbs the sensor's delay (median filter, ~0.2 s)


def speed_limit(view: ObstacleView, stop_m, decel):
    """Fastest speed (m/s) that can still stop `stop_m` before the obstacle, braking at `decel`, and that keeps
    a 0.8 s margin to the stopping point (so the car slows down progressively instead of braking at the end)."""
    if view.distance_m is None:
        return None
    room = max(view.distance_m - stop_m, 0.0)
    return min(math.sqrt(2.0 * max(decel, 0.05) * room), room / HEADWAY_S)
