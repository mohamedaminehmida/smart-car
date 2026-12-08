"""FollowerGuard: decides, from what the rear camera sees, whether the guided person is fine.

States (highest priority first):
  FALLEN     the person fell                       -> car stops, VERY LOUD alarm (latched until he stands up)
  TOO_CLOSE  he is about to walk into the car      -> car KEEPS GOING (stopping would make him trip), LOUD alarm
  LOST       he is not seen any more               -> car stops, notify
  TOO_FAR    he is too far behind                  -> car stops until he comes closer
  OFF_LINE   he left the line (human tolerance)    -> car stops, notify, guide hint (which side to step to)
  DRIFTING   he is drifting away from the line     -> car slows down, guide hint
  OK         on the line, at a good distance       -> go
  WAITING    nobody enrolled yet                   -> car stops

Human tolerance: a walking person sways; the deviation is the Kalman-filtered foot position against the tape, and
every warning needs a deviation that LASTS (drift_s, off_line_s), with hysteresis to clear it (back_on_s).

The guide hint is given from the PERSON's point of view: he faces the car, so the picture's right is his left.

This module only DECIDES. It does not drive the car (no link with the autopilot yet): `speed_cap` / `action` are
what the autopilot should apply once both parts are joined. Listeners get every report, for later feedback
algorithms (sound guidance, logging, the blind race).
"""
from dataclasses import dataclass, field

OK, DRIFTING, OFF_LINE, TOO_FAR, LOST, TOO_CLOSE, FALLEN, WAITING = (
    "OK", "DRIFTING", "OFF_LINE", "TOO_FAR", "LOST", "TOO_CLOSE", "FALLEN", "WAITING")

ACTION = {OK: ("go", 1.0), DRIFTING: ("slow", 0.5), OFF_LINE: ("stop", 0.0), TOO_FAR: ("stop", 0.0),
          LOST: ("stop", 0.0), TOO_CLOSE: ("keep_going", None), FALLEN: ("stop", 0.0), WAITING: ("stop", 0.0)}
SOUND = {FALLEN: ("alarm_fall", 3), TOO_CLOSE: ("alarm_close", 2), LOST: ("notify_lost", 1),
         OFF_LINE: ("notify_off_line", 1), TOO_FAR: ("notify_far", 1)}


@dataclass
class RearReport:
    t: float
    state: str
    prev_state: str
    changed: bool
    action: str                       # go | slow | stop | keep_going
    speed_cap: float = None           # 0..1 of the autopilot speed, None = no limit
    sound: str = None                 # sound event while in this state (None = silent)
    sound_level: int = 0              # 0 silent, 1 notify, 2 loud, 3 very loud
    guide_side: str = None            # "left" | "right" from the person's point of view, None = on the line
    guide_m: float = 0.0              # how far to step (m)
    person_seen: bool = False
    identity: float = 0.0
    distance_m: float = None
    deviation_m: float = None         # + = person on the picture's right of the tape (= his left)
    head_m: float = None
    line_source: str = "axis"
    events: list = field(default_factory=list)

    def to_dict(self):
        d = dict(self.__dict__)
        for k in ("distance_m", "deviation_m", "head_m", "guide_m", "identity"):
            if d[k] is not None:
                d[k] = round(float(d[k]), 3)
        return d


class FollowerGuard:
    def __init__(self, cfg):
        self.cfg = cfg
        self.listeners = []
        self.reset()

    def reset(self):
        self.state = WAITING
        self.last_seen_t = None
        self.last_dev = None
        self.close_since = self.far_since = None
        self.too_close = self.too_far = False
        self.drift_since = self.off_since = self.hard_since = self.back_since = None
        self.off_line = self.drifting = False

    def add_listener(self, fn):
        """fn(report) is called on every update (check report.changed for transitions)."""
        self.listeners.append(fn)

    # ------------------------------------------------------------------ one update
    def update(self, t, obs, line, fallen, enrolled=True):
        c = self.cfg
        events = []
        dist = dev = None
        if obs.seen:
            self.last_seen_t = t
            dist = obs.z_m
            dev = obs.x_m - line.x_at(obs.z_m)
            self.last_dev = dev

        # distance, with confirmation times and hysteresis
        close_now = obs.seen and (obs.base_hidden or dist < c.close_m)
        self.close_since = (self.close_since if self.close_since is not None else t) if close_now else None
        if close_now and t - self.close_since >= c.close_confirm_s:
            self.too_close = True
        elif self.too_close and obs.seen and not obs.base_hidden and dist > c.close_clear_m:
            self.too_close = False
        far_now = obs.seen and dist > c.far_m
        self.far_since = (self.far_since if self.far_since is not None else t) if far_now else None
        if far_now and t - self.far_since >= c.far_confirm_s:
            self.too_far = True
        elif self.too_far and obs.seen and dist < c.far_clear_m:
            self.too_far = False

        # line keeping (human tolerance)
        if dev is not None:
            a = abs(dev)
            self.drift_since = (self.drift_since if self.drift_since is not None else t) if a > c.drift_m else None
            self.off_since = (self.off_since if self.off_since is not None else t) if a > c.off_line_m else None
            self.hard_since = (self.hard_since if self.hard_since is not None else t) if a > c.off_line_hard_m else None
            self.back_since = (self.back_since if self.back_since is not None else t) if a < c.sway_ok_m else None
            if (self.off_since is not None and t - self.off_since >= c.off_line_s) or \
               (self.hard_since is not None and t - self.hard_since >= 0.5):
                self.off_line = True
            if self.drift_since is not None and t - self.drift_since >= c.drift_s:
                self.drifting = True
            if self.back_since is not None and t - self.back_since >= c.back_on_s:
                if self.off_line or self.drifting:
                    events.append("back_on_line")
                self.off_line = self.drifting = False
            if self.drifting and a < c.drift_m * 0.8 and not self.off_line:
                self.drifting = False

        lost = self.last_seen_t is None or (t - self.last_seen_t) > c.lost_s
        if not enrolled:
            new = WAITING
        elif fallen:
            new = FALLEN
        elif self.too_close and not lost:
            new = TOO_CLOSE
        elif lost:
            new = LOST
        elif self.too_far:
            new = TOO_FAR
        elif self.off_line:
            new = OFF_LINE
        elif self.drifting:
            new = DRIFTING
        else:
            new = OK

        prev, self.state = self.state, new
        changed = new != prev
        if changed:
            events.append("%s->%s" % (prev, new))
        action, cap = ACTION[new]
        sound, level = SOUND.get(new, (None, 0))
        side, amount = None, 0.0
        hint_dev = dev if dev is not None else self.last_dev       # a frame without him: keep the last hint
        if new in (DRIFTING, OFF_LINE) and hint_dev is not None and abs(hint_dev) >= c.sway_ok_m:
            # the person must move by -dev in the picture's x; picture right = HIS left
            side = "left" if -hint_dev > 0 else "right"
            amount = abs(hint_dev)
        rep = RearReport(t=t, state=new, prev_state=prev, changed=changed, action=action, speed_cap=cap,
                         sound=sound, sound_level=level, guide_side=side, guide_m=amount,
                         person_seen=obs.seen, identity=obs.identity, distance_m=dist if obs.seen else obs.z_m,
                         deviation_m=dev, head_m=obs.head_m, line_source=line.source, events=events)
        for fn in self.listeners:
            fn(rep)
        return rep
