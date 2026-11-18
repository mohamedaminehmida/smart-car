"""The safety / speed knob (Param `auto_safety`, 0..100 %): one number that sets how carefully the autopilot drives.

Every following model (car/pilots.py) asks `safety_profile(cfg)` for its effective parameters, so one slider moves
them all together, consistently. 50 % is "as tuned": every value equals the team's own Param, so the tuning done on
the track keeps its meaning. Towards 0 % the car trusts more and drives faster; towards 100 % it trusts less and
drives slower. Between the three anchor points (0, 50, 100) the values are interpolated linearly, so the knob is
continuous and monotonic.

| Effective value (field)                  | from Param          | 0 % (fast)   | 50 % | 100 % (safe)  |
|------------------------------------------|---------------------|--------------|------|---------------|
| cruise speed (cruise_pct)                | auto_speed          | x 1.30       | x 1  | x 0.45        |
| sideways acceleration in bends (lat_accel)| lat_accel          | x 1.35       | x 1  | x 0.55        |
| planned braking for bends (decel)        | auto_decel          | x 1.30       | x 1  | x 0.60        |
| speeding up (accel)                      | auto_accel          | x 1.30       | x 1  | x 0.60        |
| braking to stop within the seen line (brake) | -               | 1.3 m/s2     | 1.0  | 0.6 m/s2      |
| look-ahead growth (look_gain)            | look_gain_s         | x 1.10       | x 1  | x 0.85        |
| corner cutting allowed (corner_tol_cm)   | corner_tol_cm       | x 1.40       | x 1  | x 0.60        |
| min. detection confidence (min_conf)     | min_conf            | - 0.10       | + 0  | + 0.20        |
| shortest line accepted (min_line_m)      | min_line_cm         | x 0.85       | x 1  | x 1.40        |
| plausibility gate (gate_base, gate_per_s)| -                   | 11 cm, 40 cm/s | 8, 30 | 5 cm, 20 cm/s |
| rejections before a new line takes over  | -                   | 3            | 4    | 6             |
| how long to drive on memory (memory_s)   | lost_stop_s         | x 1.30       | x 1  | x 0.50        |
| how fast on memory (memory_factor)       | -                   | x 0.85       | x 0.7| x 0.45        |
| slow-down when unsure (unsure_floor: speed factor at the lowest confidence) | - | x 0.80 | x 0.65 | x 0.40 |
| line predicted beyond what was seen (predict_m) | -            | 0.40 m       | 0.30 | 0.20 m        |
| map memory fades over (forget_s)         | -                   | 4 s          | 3 s  | 2 s           |
| "stop and look" below confidence (look_conf, cautious model) | - | 0.25      | 0.35 | 0.50          |

`nitro` still bypasses the speed plan (it is the driver's explicit request).

Speed modes ([T], round 4, Param `drive_profile`), applied on top of the knob by the same `safety_profile()`, so every
model, the speed plan and the UI see ONE set of effective values:

| mode   | cruise speed                                   | dynamics                                                        |
|--------|------------------------------------------------|-----------------------------------------------------------------|
| guide  | `guide_speed_mps` (walking pace, 0.35 m/s)     | accel <= 0.30, planned braking <= 0.50, sideways <= 0.60 m/s2, jerk limit 1.5 m/s3 (smooth starts and stops), slower on memory |
| normal | Autopilot cruise x the knob (the table above)  | the table above                                                 |
| race   | 100 % power x (knob factor / 1.30): 100 % at 0, 77 % at 50, 35 % at 100 % safe | sideways x 2.0, planned braking x 1.8, accel x 2.2, stop-within-view braking x 1.6 |

`speed_override_mps` > 0 replaces the cruise speed of any mode (the user's explicit choice); the bends, the braking
distance within the seen line, the detection confidence and the obstacles still apply, in every mode.
"""
from dataclasses import asdict, dataclass

# name: (value at 0 %, at 50 %, at 100 %, how: "mul" = multiplies the Param, "add" = added to it, "abs" = absolute)
TABLE = {
    "cruise_pct":    (1.30, 1.00, 0.45, "mul", "auto_speed"),
    "lat_accel":     (1.35, 1.00, 0.55, "mul", "lat_accel"),
    "decel":         (1.30, 1.00, 0.60, "mul", "auto_decel"),
    "accel":         (1.30, 1.00, 0.60, "mul", "auto_accel"),
    "brake":         (1.30, 1.00, 0.60, "abs", None),
    "look_gain":     (1.10, 1.00, 0.85, "mul", "look_gain_s"),
    "corner_tol_cm": (1.40, 1.00, 0.60, "mul", "corner_tol_cm"),
    "min_conf":      (-0.10, 0.00, 0.20, "add", "min_conf"),
    "min_line_m":    (0.85, 1.00, 1.40, "mul", "min_line_cm"),
    "gate_base":     (0.11, 0.08, 0.05, "abs", None),
    "gate_per_s":    (0.40, 0.30, 0.20, "abs", None),
    "relock_rejects": (3, 4, 6, "abs", None),
    "memory_s":      (1.30, 1.00, 0.50, "mul", "lost_stop_s"),
    "memory_factor": (0.85, 0.70, 0.45, "abs", None),
    "unsure_floor":  (0.80, 0.65, 0.40, "abs", None),
    "predict_m":     (0.40, 0.30, 0.20, "abs", None),
    "forget_s":      (4.0, 3.0, 2.0, "abs", None),
    "look_conf":     (0.25, 0.35, 0.50, "abs", None),
}


@dataclass
class SafetyProfile:
    pct: float
    cruise_pct: float      # % motor power
    cruise_mps: float
    lat_accel: float       # m/s2
    decel: float           # m/s2
    accel: float           # m/s2
    brake: float           # m/s2
    look_gain: float       # s
    corner_tol_cm: float
    min_conf: float
    min_line_m: float
    gate_base: float       # m
    gate_per_s: float      # m/s
    relock_rejects: int
    memory_s: float
    memory_factor: float
    unsure_floor: float
    predict_m: float
    forget_s: float
    look_conf: float
    mode: str = "normal"    # [T] speed mode (drive_profile)
    jerk: float = 0.0       # m/s3, 0 = no jerk limit (guide mode: smooth starts and stops)
    override: bool = False  # the cruise speed is the user's speed_override_mps

    def summary(self):
        """The few numbers worth showing in the UI / logs (rounded)."""
        return {"pct": round(self.pct), "cruise": round(self.cruise_pct, 1), "v": round(self.cruise_mps, 2),
                "lat": round(self.lat_accel, 2), "min_conf": round(self.min_conf, 2),
                "memory_s": round(self.memory_s, 2), "gate_cm": round(self.gate_base * 100, 1),
                "mode": self.mode + ("*" if self.override else "")}

    def as_dict(self):
        return asdict(self)


def _interp(a0, a50, a100, s):
    return a0 + (a50 - a0) * (s / 0.5) if s <= 0.5 else a50 + (a100 - a50) * ((s - 0.5) / 0.5)


def safety_profile(cfg, safety=None):
    """Effective autopilot parameters for a safety level (0..100 %, default: the Param `auto_safety`). See the table
    in the module docstring (also in README, "Autopilot models and the safety knob")."""
    pct = float(cfg["auto_safety"] if safety is None else safety)
    pct = min(max(pct, 0.0), 100.0)
    s = pct / 100.0
    out = {}
    for name, (a0, a50, a100, how, key) in TABLE.items():
        f = _interp(a0, a50, a100, s)
        if how == "mul":
            base = float(cfg[key])
            if key == "min_line_cm":
                base /= 100.0
            out[name] = base * f
        elif how == "add":
            out[name] = float(cfg[key]) + f
        else:
            out[name] = f
    out["relock_rejects"] = int(round(out["relock_rejects"]))
    out["min_conf"] = min(max(out["min_conf"], 0.05), 0.9)
    out["cruise_pct"] = min(max(out["cruise_pct"], float(cfg["min_drive"])), 100.0)
    out["cruise_mps"] = out["cruise_pct"] / 100.0 * float(cfg["car_speed_mps"])
    _apply_drive_profile(out, cfg, _interp(*TABLE["cruise_pct"][:3], s))
    return SafetyProfile(pct=pct, **out)


DRIVE_PROFILES = ("guide", "normal", "race")
GUIDE_LIMITS = {"accel": 0.30, "decel": 0.50, "lat_accel": 0.60, "memory_factor": 0.60}   # upper bounds, guide mode
GUIDE_JERK = 1.5                                                                           # m/s3
RACE_GAINS = {"lat_accel": 2.0, "decel": 1.8, "accel": 2.2, "brake": 1.6}                  # multipliers, race mode


def _opt(cfg, key, default):
    try:
        return cfg[key]
    except KeyError:
        return default


def _apply_drive_profile(out, cfg, knob_factor):
    """[T] speed modes on top of the knob's values (see the module docstring). `knob_factor`: the knob's cruise
    factor (1.30 fast .. 1 .. 0.45 safe), which still scales the race speed."""
    mode = _opt(cfg, "drive_profile", "normal")
    vmax = float(cfg["car_speed_mps"])
    lo = float(cfg["min_drive"])
    v = None
    if mode == "guide":
        v = float(_opt(cfg, "guide_speed_mps", 0.35))
        for k, top in GUIDE_LIMITS.items():
            out[k] = min(out[k], top)
        out["jerk"] = GUIDE_JERK
    elif mode == "race":
        v = vmax * knob_factor / TABLE["cruise_pct"][0]
        for k, g in RACE_GAINS.items():
            out[k] = out[k] * g
    else:
        mode = "normal"
    over = float(_opt(cfg, "speed_override_mps", 0.0) or 0.0)
    if over > 0.0:
        v, out["override"] = over, True
    if v is not None:
        out["cruise_pct"] = min(max(v / max(vmax, 1e-6) * 100.0, lo), 100.0)
        out["cruise_mps"] = out["cruise_pct"] / 100.0 * vmax
    out["mode"] = mode


class CfgView:
    """A config seen through a safety profile: the Params the original PathFollower reads are replaced by their
    effective values, everything else comes from the real config (read-only)."""

    def __init__(self, cfg, prof):
        self.cfg = cfg
        self.over = {"auto_speed": prof.cruise_pct, "lat_accel": prof.lat_accel, "auto_decel": prof.decel,
                     "auto_accel": prof.accel, "look_gain_s": prof.look_gain, "corner_tol_cm": prof.corner_tol_cm,
                     "min_conf": prof.min_conf, "min_line_cm": prof.min_line_m * 100.0, "lost_stop_s": prof.memory_s}

    def __getitem__(self, key):
        v = self.over.get(key)
        return self.cfg[key] if v is None else v

    def get(self, key):
        return self[key]
