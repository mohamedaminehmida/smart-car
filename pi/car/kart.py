"""Kart mode: an arcade-racing theme for the car's sounds, music and lights.

Switched on with a checkbox (or the `kart` message). Off again when unchecked, on the emergency stop
(Space), or when the connection to the console is lost.

  * 3 - 2 - 1 - GO!  countdown: traffic-light colours and beeps, then the music starts.
  * The music loops and speeds up (and rises a little in pitch) as the car goes faster.
  * Gear-shift blips when the speed crosses a threshold; a turbo jingle for NITRO.
  * Drifting (hold X): tyre screech, and sparks that CHARGE - blue after 0.7 s, orange after 1.6 s.
    Release a charged drift for a boost fanfare, as in the arcade games.
  * Autopilot on = "item box" roulette, line lost = spin-out, end of the line = finish fanfare.
  * LEDs: rainbow whose speed follows the car, flickering sparks while drifting, checkered flag at the finish.

All tunes are original. The module has no hardware access of its own: it drives `Sound` and `Lights`, and
`update` takes the time as an argument so it can be tested without waiting.
"""
import math

from .lights import COLORS

GEARS = (0.33, 0.66, 0.92)          # speed fractions that make a gear-shift blip
SPARK_1_S, SPARK_2_S = 0.7, 1.6      # drift time for the blue / orange sparks
COUNTDOWN_S = 3.0
THEME_SONG = "Kart Circuit (original)"
_RAINBOW = ("red", "yellow", "green", "cyan", "blue", "magenta")


class KartMode:
    def __init__(self, sound, lights):
        self.sound, self.lights = sound, lights
        self.active = False
        self.phase = "off"            # off | countdown | race | finished
        self._t0 = 0.0
        self._count_step = -1
        self._speed = 0.0
        self._gear = 0
        self._drift_t = 0.0           # how long the current drift has lasted
        self._charge = 0              # 0 none, 1 blue, 2 orange
        self._fx_until = {}           # effect name -> time it ends ("boost", "spin", "finish")
        self._now = 0.0
        self._nitro = False
        self._last_tick = None
        self._last_screech = -1.0
        self._finished_at = 0.0

    # -- switching ---------------------------------------------------------
    def start(self, now):
        if self.active:
            return
        self.active, self.phase, self._count_step = True, "countdown", -1
        self._t0 = now + 0.7             # the start-up jingle plays first, then the countdown
        self._now = now
        self._gear, self._drift_t, self._charge, self._fx_until = 0, 0.0, 0, {}
        self.sound.stop(with_sting=False)
        self.sound.theme = "kart"
        self.sound.sfx("kart_on")
        self.lights.set_override(self._pattern)

    def stop(self):
        if not self.active:
            return
        self.active, self.phase = False, "off"
        self.sound.theme = "normal"
        self.sound.set_speed(0.0)
        self.sound.stop(with_sting=False)       # the caller plays its own sound (e.g. the emergency stop)
        self.lights.set_override(None)

    # -- events from the car -----------------------------------------------
    def on_autopilot_end(self, now, reason):
        """reason: "end" (finish line) or "lost" (spun out)."""
        if not self.active or self.phase != "race":
            return
        if reason == "end":
            self._fx_until["finish"] = now + 3.0
            self.phase = "finished"
            self.sound.stop(with_sting=False)
            self.sound.sfx("finish")
            self.sound.song("Victory Lap (original)")
            self._finished_at = now
        else:
            self._fx_until["spin"] = now + 1.6

    # -- every control tick ---------------------------------------------------
    def update(self, now, speed_pct, nitro, drifting):
        """speed_pct: |speed| of the car, 0..100. nitro / drifting: booleans."""
        if not self.active:
            return
        self._now = now
        self._speed = min(max(speed_pct / 100.0, 0.0), 1.0)
        self._nitro = nitro
        if self.phase == "countdown":
            self._countdown(now)
            return
        if self.phase == "finished":
            if now - self._finished_at > 6.0:            # after the victory tune, back to racing
                self.phase = "race"
                self.sound.song(THEME_SONG, loop=True, dynamic=True)
            return
        self.sound.set_speed(self._speed)
        self._gears(speed_pct)
        self._drift(now, drifting and speed_pct > 8.0)

    def _countdown(self, now):
        if now < self._t0:
            return
        step = int((now - self._t0) // 1.0)                 # 0, 1, 2 = "3", "2", "1"; 3 = GO
        if step != self._count_step:
            self._count_step = step
            if step < 3:
                self.sound.sfx("cd_beep")
            else:
                self.sound.sfx("cd_go")
                self.phase = "race"
                self.sound.song(THEME_SONG, loop=True, dynamic=True)

    def _gears(self, speed_pct):
        gear = sum(1 for g in GEARS if self._speed >= g)
        if gear > self._gear:
            self.sound.sfx("gear_up", interrupt=False)
        elif gear < self._gear:
            self.sound.sfx("gear_down", interrupt=False)
        self._gear = gear

    def _drift(self, now, drifting):
        dt = 0.0 if self._last_tick is None else now - self._last_tick
        self._last_tick = now
        if drifting:
            self._drift_t += dt
            if self._charge == 0 and self._drift_t >= SPARK_1_S:
                self._charge = 1
                self.sound.sfx("spark1")
            elif self._charge == 1 and self._drift_t >= SPARK_2_S:
                self._charge = 2
                self.sound.sfx("spark2")
            elif now - self._last_screech > 0.17:
                self._last_screech = now
                self.sound.sfx("screech", interrupt=False)
            return
        if self._drift_t > 0.0 and self._charge > 0:        # released a charged drift: boost!
            self._fx_until["boost"] = now + (0.8 if self._charge == 1 else 1.4)
            self.sound.sfx("boost")
        self._drift_t, self._charge = 0.0, 0

    # -- what the UI shows -----------------------------------------------------
    def snapshot(self):
        count = ""
        if self.active and self.phase == "countdown" and self._now >= self._t0:
            count = ("3", "2", "1", "GO!")[min(int((self._now - self._t0) // 1.0), 3)]
        elif self.active and self.phase == "race" and self._now - self._t0 < COUNTDOWN_S + 0.8:
            count = "GO!"
        return {"active": self.active, "phase": self.phase, "count": count, "charge": self._charge,
                "drift": round(self._drift_t, 2)}

    # -- LEDs --------------------------------------------------------------------
    def _pattern(self, t):
        """LED colour at time t (seconds since the lights started)."""
        now = self._now
        if self.phase == "countdown":
            if now < self._t0:                                          # start-up jingle: rainbow flash
                return COLORS[_RAINBOW[int(t * 20) % len(_RAINBOW)]]
            step = min(int((now - self._t0) // 1.0), 3)
            return COLORS[("red", "yellow", "green", "white")[step]]
        if self._fx_until.get("finish", 0) > now:                       # checkered flag
            return COLORS["white"] if int(t * 8) % 2 == 0 else COLORS["off"]
        if self._fx_until.get("spin", 0) > now:                         # spin-out
            return COLORS["red"] if int(t * 6) % 2 == 0 else COLORS["yellow"]
        if self._fx_until.get("boost", 0) > now:                        # boost flash
            return COLORS["white"] if int(t * 14) % 2 == 0 else COLORS["magenta"]
        if self._drift_t > 0.0:                                         # sparks: red/yellow -> blue -> orange
            a, b = (("red", "yellow"), ("blue", "cyan"), ("yellow", "red"))[self._charge]
            return COLORS[a] if int(t * 16) % 2 == 0 else COLORS[b]
        if self._nitro:                                                 # "star": fast rainbow with white flashes
            i = int(t * 18)
            return COLORS["white"] if i % 3 == 0 else COLORS[_RAINBOW[i % len(_RAINBOW)]]
        hz = 1.5 + 11.0 * self._speed                                   # colours per second follow the speed
        return COLORS[_RAINBOW[int(t * hz) % len(_RAINBOW)]]
