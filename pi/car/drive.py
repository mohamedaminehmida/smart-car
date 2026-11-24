"""Wheel-speed mixing for steering with the two driven wheels (no steering servo), and the start-up assist."""
import math


def mix_differential(v, steer, ratio, floor):
    """Left/right wheel percent for forward speed v and steering -1..+1 (+ = turn right).

    The speed difference is steer * (ratio * |v| + floor): proportional to speed, so a given
    steering value follows the same curve at any speed, plus a floor so the car can turn on
    the spot when it is stopped. If a wheel would exceed 100 %, both are scaled down together
    so the turn radius is kept.
    """
    d = steer * (ratio * abs(v) + floor)
    left, right = v + d, v - d
    peak = max(abs(left), abs(right))
    if peak > 100.0:
        left, right = left * 100.0 / peak, right * 100.0 / peak
    return left, right


def apply_balance(left, right, balance):
    """Compensate unequal motors: balance > 0 gives the right wheel more power (and the left less)."""
    left, right = left * (1.0 - balance), right * (1.0 + balance)
    peak = max(abs(left), abs(right))
    if peak > 100.0:
        left, right = left * 100.0 / peak, right * 100.0 / peak
    return left, right


def lift_stall(w, min_drive):
    """Motors stall below a minimum power: switch a slow wheel off, or lift it to the minimum."""
    if abs(w) < 0.5 * min_drive:
        return 0.0
    return (1.0 if w > 0 else -1.0) * max(abs(w), min_drive)


def vector_torque(v, steer, cfg, boost=0.0):
    """[T] Rear-wheel torque vectoring with the steering servo: (left, right) wheel percent for speed v (signed
    percent) and steering -1..+1.

    Why: the two rear motors are driven separately. With the same power on both they act like a locked axle and
    push the car straight on in a bend (understeer). In a bend of curvature k (from the steering angle, bicycle
    model) the wheels are track/2 either side of the car's axis, so the outer one must run at v (1 + k track / 2)
    and the inner one at v (1 - k track / 2): an electronic differential. Param `torque_vector` is the gain on that
    difference (1 = exact, 0 = off, more = the wheels help the turn). `boost` 0..1 (the sharp-corner manoeuvre)
    moves the inner wheel further towards standstill (1 = stopped: the car pivots about it). The older
    `diff_assist` Param (difference proportional to the steering command) is still added. The mean power is kept;
    if a wheel would exceed 100 % both are scaled down together (the turn radius is kept)."""
    if not v:
        return 0.0, 0.0
    span = math.radians(float(cfg["steer_max_deg"]))
    wheelbase = max(float(cfg["wheelbase_cm"]) / 100.0, 0.05)
    half = float(cfg["track_width_cm"]) / 200.0
    kappa = math.tan(max(-1.0, min(1.0, steer)) * span) / wheelbase
    d = float(cfg["torque_vector"]) * kappa * half + float(cfg["diff_assist"]) * steer
    d = max(-1.0, min(1.0, d))
    if boost > 0.0 and abs(steer) > 0.05:
        side = 1.0 if steer > 0 else -1.0
        if d * side >= 0:
            d = side * (abs(d) + min(boost, 1.0) * (1.0 - abs(d)))
    left, right = v * (1.0 + d), v * (1.0 - d)
    peak = max(abs(left), abs(right))
    if peak > 100.0:
        left, right = left * 100.0 / peak, right * 100.0 / peak
    return left, right


def vectored_yaw_gain(left, right, steer, cfg):
    """[T] How much faster than the steering geometry alone the car turns when the rear wheels are driven with a
    bigger speed difference than the bend needs: yaw rate = geometry x this factor (>= 1). Only the EXCESS counts
    (`axle_yaw_share` of it): an exact or missing differential leaves the bicycle model as it was."""
    try:
        share = float(cfg["axle_yaw_share"])
    except KeyError:
        return 1.0
    mean = (left + right) / 2.0
    if share <= 0.0 or abs(mean) < 1e-6 or abs(steer) < 0.02 or left == right:
        return 1.0
    kappa = math.tan(steer * math.radians(float(cfg["steer_max_deg"]))) / max(float(cfg["wheelbase_cm"]) / 100.0, 0.05)
    kappa_w = (left - right) / mean / (float(cfg["track_width_cm"]) / 100.0)     # curvature the wheels alone ask for
    if kappa_w * kappa <= 0 or abs(kappa_w) <= abs(kappa):
        return 1.0
    return 1.0 + share * (kappa_w / kappa - 1.0)


# ---- start-up assist: getting the car out of static friction -------------------------------------------------
KICK_RAMP_S = 0.12        # after the kick the power glides down to the command over this time (no jerk)
REST_S = 0.3              # without odometry: a wheel commanded 0 for this long is taken to be standing still
BRAKE_FRACTION = 0.5      # a command falling below this fraction of its value during the kick = braking: stop now
SHIMMY_HZ = 8.0           # steering wiggle (servo mode) / wheel alternation (differential mode) frequency
SHIMMY_DIFF = 0.4         # differential-mode shimmy: the two wheels alternate kick x (1 +/- this)
RETRY_STEP_PCT = 8.0      # each stall retry kicks this much harder ...
RETRY_MAX_PCT = 90.0      # ... up to this
RETRY_COOLDOWN_S = 0.5    # after a kick, wait at least this long before the next one
RETRY_RESET_S = 1.0       # the car rolling this long forgets the past retries
SEEN_MOVING_S = 1.0       # [E] seen moving this recently: not stuck (the odometry may doubt for a moment)
ALERT_TEXT = ("Car does not move: check the battery, or raise 'Min. motor power' / 'Start kick power' "
              "(Tuning > Speed).")


class _Wheel:
    """Kick bookkeeping for one motor (or for both rear motors together in servo mode)."""

    def __init__(self):
        self.prev = 0.0             # last signed command
        self.rest_since = -1e9      # when its command became 0 (at power-up it has been standing forever)
        self.t0 = None              # kick start (StartAssist clock), None = no kick
        self.level = 0.0            # kick power (%)
        self.peak = 0.0             # largest command seen during the kick

    def abort(self):
        self.t0 = None


class StartAssist:
    """Static friction ("breakaway"): a motor needs much more power to START turning than to KEEP turning.

    At 10-30 % the car stays put, although once rolling it would keep going at that power. So when a wheel goes from
    standing to a small command, it gets a short kick (start_kick_pct for start_kick_ms), then the power glides
    down to the command over KICK_RAMP_S. The command itself is never lowered: a big command (nitro) passes
    unchanged. min_drive keeps meaning the minimum power that keeps the car ROLLING.

    start_mode "shimmy": during the kick the steering servo wiggles (+/- start_shimmy_deg at SHIMMY_HZ), or in
    differential mode the two wheels alternate, which unsticks the tyres with less forward lurch.

    With the visual odometry (moving = True / False / None from VisualOdometry.moving_at): "standing" means the
    floor does not move under the camera; when the car stays stuck for stall_s although the wheels are powered, it
    is kicked again, a little harder each time, at most stall_retries times; then one alert is raised. Without
    odometry data (None), only starts from rest are kicked.

    Never kicks when disabled (e-stop, link lost) or at command 0. Braking (command falling during a kick) and
    direction reversal stop the kick at once. Timing uses its own clock (sum of dt), so tests are deterministic.
    """

    def __init__(self):
        self.t = 0.0
        self._w = {"L": _Wheel(), "R": _Wheel(), "P": _Wheel()}     # P = the pair, servo mode
        self.steer_offset_deg = 0.0
        self.retries = 0
        self.kicks = 0               # how many kicks so far (telemetry)
        self.alert = None            # text for the UI, taken with pop_alert()
        self._stall_since = None
        self._moving_since = None
        self._seen_moving = -1e9
        self._last_kick = -1e9
        self._gave_up = False

    # -- state ---------------------------------------------------------------------------------------------------
    @property
    def kicking(self):
        return any(w.t0 is not None for w in self._w.values())

    def pop_alert(self):
        a, self.alert = self.alert, None
        return a

    def reset(self):
        """Stopped from outside (e-stop, link lost): no kick in progress, the car is standing."""
        for w in self._w.values():
            w.abort()
            w.prev, w.rest_since = 0.0, self.t - REST_S
        self.steer_offset_deg = 0.0
        self._stall_since = self._moving_since = None
        self.retries, self._gave_up = 0, False

    def steer_angle(self, angle, cfg):
        """Servo angle with the shimmy wiggle added, kept within the steering range."""
        if not self.steer_offset_deg:
            return angle
        centre = 90.0 + float(cfg["steer_trim"])
        span = float(cfg["steer_max_deg"])
        return min(max(angle + self.steer_offset_deg, centre - span), centre + span)

    # -- one control tick ----------------------------------------------------------------------------------------
    def apply(self, dt, left, right, cfg, linked=True, servo=True, enabled=True, moving=None):
        """Wheel commands (%) -> wheel commands with the start kick. linked: both motors kicked together (servo mode
        without drift); servo: the shimmy wiggles the steering servo instead of the wheels."""
        self.t += dt
        self.steer_offset_deg = 0.0
        mode = cfg["start_mode"]
        if not enabled:
            self.reset()
            return left, right
        kick_pct = float(cfg["start_kick_pct"])
        allow = mode != "off" and kick_pct > 0 and float(cfg["start_kick_ms"]) > 0
        hold = float(cfg["start_kick_ms"]) / 1000.0
        if linked:
            pair = left if abs(left) >= abs(right) else right
            self._track(self._w["L"], left, False, kick_pct, moving)      # keep their history for a later switch
            self._track(self._w["R"], right, False, kick_pct, moving)
            self._track(self._w["P"], pair, allow, kick_pct, moving)
            active = [self._w["P"]]
        else:
            self._track(self._w["P"], left if abs(left) >= abs(right) else right, False, kick_pct, moving)
            self._track(self._w["L"], left, allow, kick_pct, moving)
            self._track(self._w["R"], right, allow, kick_pct, moving)
            active = [self._w["L"], self._w["R"]]
        cmds = [max(abs(left), abs(right))] if linked else [abs(left), abs(right)]
        if allow:
            self._watch_stall(active, cmds, kick_pct, hold, int(cfg["stall_retries"]), float(cfg["stall_s"]), moving)
        # kick envelope per channel: 1 during the hold, gliding to 0 over KICK_RAMP_S
        boosted = []
        for w, mag in zip(active, cmds):
            weight = self._weight(w, hold)
            boosted.append(max(mag, mag + (w.level - mag) * weight) if weight > 0 else mag)
        if linked:
            mag = cmds[0]
            if boosted[0] > mag > 0:
                scale = boosted[0] / mag
                left, right = _clamp100(left * scale), _clamp100(right * scale)
        else:
            left = math.copysign(_clamp100(boosted[0]), left) if left else 0.0
            right = math.copysign(_clamp100(boosted[1]), right) if right else 0.0
        if mode == "shimmy":
            left, right = self._shimmy(active, hold, left, right, servo, float(cfg["start_shimmy_deg"]))
        return left, right

    def _track(self, w, cmd, allow, kick_pct, moving):
        """Update one channel with its new signed command; start a kick when it leaves standstill.
        allow = False: only the bookkeeping (a channel not in use now, or the assist is off)."""
        mag = abs(cmd)
        was = abs(w.prev) >= 0.5
        if not allow:
            w.abort()
        if mag < 0.5:                                    # stopped: no kick, start counting the rest
            w.abort()
            if was:
                w.rest_since = self.t
            w.prev = 0.0
            return
        if was and (cmd > 0) != (w.prev > 0):            # reversal: immediate, never kicked (the car is rolling)
            w.abort()
        elif w.t0 is not None:
            w.peak = max(w.peak, mag)
            if mag < BRAKE_FRACTION * w.peak:            # the driver / pilot brakes: let go at once
                w.abort()
        if not was and allow and mag < kick_pct:
            standing = moving is False or (moving is None and self.t - w.rest_since >= REST_S)
            if standing:
                self._start(w, kick_pct, mag)
        w.prev = cmd

    def _start(self, w, level, mag):
        w.t0, w.level, w.peak = self.t, level, mag
        self.kicks += 1
        self._last_kick = self.t

    @staticmethod
    def _weight_at(w, t, hold):
        if w.t0 is None:
            return 0.0
        el = t - w.t0
        if el < hold:
            return 1.0
        if el < hold + KICK_RAMP_S:
            return 1.0 - (el - hold) / KICK_RAMP_S
        return 0.0

    def _weight(self, w, hold):
        weight = self._weight_at(w, self.t, hold)
        if weight <= 0.0:
            w.abort()
        return weight

    def _watch_stall(self, active, cmds, kick_pct, hold, max_retries, stall_s, moving):
        """Powered but the floor does not move: kick again (harder), then give up with one alert."""
        powered = any(m >= 0.5 for m in cmds)
        if moving is True:
            self._seen_moving = self.t
        if moving is True and powered:
            if self._moving_since is None:
                self._moving_since = self.t
            elif self.t - self._moving_since >= RETRY_RESET_S:
                self.retries, self._gave_up = 0, False
        else:
            self._moving_since = None
        if not powered:
            self._stall_since = None
            self.retries, self._gave_up = 0, False
            return
        if moving is not False or any(w.t0 is not None for w in active):
            self._stall_since = None                     # unknown, rolling, or a kick in progress: no verdict
            return
        if self.t - self._seen_moving < SEEN_MOVING_S:
            # [E] A stuck car never reads "moving"; a rolling one over a glossy floor sometimes reads "standing" for a
            # frame or two (still reflections). Simulator, round 5: the rolling car was kicked again and again
            # (speed surges to 0.3 m/s) and finally "car does not move" was raised.
            self._stall_since = None
            return
        if self._stall_since is None:
            self._stall_since = self.t
            return
        if self.t - self._stall_since < stall_s or self.t - self._last_kick < hold + KICK_RAMP_S + RETRY_COOLDOWN_S:
            return
        self._stall_since = None
        if self.retries < max_retries:
            self.retries += 1
            level = min(kick_pct + RETRY_STEP_PCT * self.retries, RETRY_MAX_PCT)
            for w, mag in zip(active, cmds):
                if mag >= 0.5:
                    self._start(w, max(level, mag), mag)
        elif not self._gave_up:
            self._gave_up = True
            self.alert = ALERT_TEXT

    def _shimmy(self, active, hold, left, right, servo, amp_deg):
        holding = [w for w in active if w.t0 is not None and self.t - w.t0 < hold]
        if not holding:
            return left, right
        phase = 2.0 * math.pi * SHIMMY_HZ * (self.t - min(w.t0 for w in holding))
        if servo:
            self.steer_offset_deg = amp_deg * math.sin(phase)
        elif len(holding) == len(active) == 2:
            sq = 1.0 if math.sin(phase) >= 0 else -1.0
            left = _clamp100(left * (1.0 + SHIMMY_DIFF * sq))
            right = _clamp100(right * (1.0 - SHIMMY_DIFF * sq))
        return left, right


def _clamp100(v):
    return min(max(v, -100.0), 100.0)
