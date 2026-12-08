"""Settings of the rear camera module (pi/rear). One dataclass, saved as JSON.

Frames used everywhere in pi/rear:
  REAR frame, on the floor under the rear camera: z = distance BEHIND the car (m, away from the camera),
  x = to the right in the rear camera's picture (m). The guided person walks towards the car, so FACING the
  camera: x > 0 (picture right) is the PERSON's LEFT. Guide hints are given from the person's point of view.
"""
import json
from dataclasses import asdict, dataclass, fields


@dataclass
class RearConfig:
    # ---- camera (Pi 4: the only CSI port carries the head camera, so the rear one is a USB webcam) ----------
    width: int = 320
    height: int = 240
    hfov_deg: float = 100.0          # wide-angle camera recommended: the whole person from ~1.1 m (see README)
    cam_height_m: float = 0.12       # lens above the floor
    cam_pitch_up_deg: float = 22.0   # camera tilted UP (feet seen from ~0.6 m, head from ~1.1 m)
    cam_lateral_m: float = 0.0       # lens to the right (picture right) of the car axis

    # ---- distances (human walking behind a guide car) ---------------------------------------------------------
    close_m: float = 0.65            # nearer: loud warning (the person could step on the car)
    close_clear_m: float = 0.80      # warning ends beyond this
    far_m: float = 2.0               # further: the car stops and waits
    far_clear_m: float = 1.5         # ... until the person is nearer than this
    close_confirm_s: float = 0.25
    far_confirm_s: float = 1.0

    # ---- following the line (a human never walks exactly on it) ---------------------------------------------
    sway_ok_m: float = 0.15          # within this: on the line, nothing said
    drift_m: float = 0.25            # beyond this for drift_s: "drifting" (gentle hint, the car goes on slowly)
    drift_s: float = 1.5
    off_line_m: float = 0.40         # beyond this for off_line_s (or 0.6 m for 0.5 s): lost the line -> car stops
    off_line_s: float = 2.0
    off_line_hard_m: float = 0.60
    back_on_s: float = 1.0           # within sway_ok_m this long: back on the line

    # ---- person lost / fall ------------------------------------------------------------------------------------
    lost_s: float = 1.0              # not seen this long: stop
    fall_drop_mps: float = 0.8       # head height falling faster than this ...
    fall_low_m: float = 0.65         # ... down below this ...
    fall_stay_s: float = 0.8         # ... and staying low this long = FALL
    standing_m: float = 1.1          # "seen standing": head above this within the last 3 s

    # ---- person model ------------------------------------------------------------------------------------------
    hist_h_bins: int = 30
    hist_s_bins: int = 32
    bp_threshold: int = 60           # back-projection level (0..255) counted as "person colour"
    identity_min: float = 0.45       # 1 - Bhattacharyya distance needed to accept a region as THE person
    min_area_px: int = 70
    adapt_rate: float = 0.0       # slow colour-model update (0 = off: in tests it let the wall leak in)

    # ---- tape behind the car (seen by the rear camera) ---------------------------------------------------------
    tape_width_m: float = 0.03
    tape_search_z: tuple = (0.25, 2.4)
    tape_search_x: float = 0.8

    # ---- output ------------------------------------------------------------------------------------------------
    process_every: int = 1           # analyse 1 frame out of N (Pi 4: 2 at 15 fps)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=1)

    @classmethod
    def load(cls, path=None, **over):
        data = {}
        if path:
            with open(path) as f:
                data = json.load(f)
        names = {f.name for f in fields(cls)}
        data = {k: (tuple(v) if isinstance(v, list) else v) for k, v in data.items() if k in names}
        data.update(over)
        return cls(**data)
