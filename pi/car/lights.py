"""RGB LED. The shield only switches each colour on/off, so there are 7 colours + off."""
import threading
import time

COLORS = {
    "off": (0, 0, 0), "red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1),
    "yellow": (1, 1, 0), "cyan": (0, 1, 1), "magenta": (1, 0, 1), "white": (1, 1, 1),
}
_RAINBOW = ["red", "yellow", "green", "cyan", "blue", "magenta"]


def _blink(color, hz, duty=0.5):
    def f(t):
        return COLORS[color] if (t * hz) % 1.0 < duty else COLORS["off"]
    return f


def _alt(a, b, hz):
    def f(t):
        return COLORS[a] if (t * hz) % 1.0 < 0.5 else COLORS[b]
    return f


def _solid(color):
    return lambda t: COLORS[color]


def _rainbow(hz):
    return lambda t: COLORS[_RAINBOW[int(t * hz) % len(_RAINBOW)]]


# State-driven patterns used when the LED mode is "auto".
STATE_PATTERNS = {
    "boot": _rainbow(8),
    "idle": _blink("blue", 0.7, 0.12),
    "manual": _solid("cyan"),
    "auto": _solid("green"),
    "search": _blink("yellow", 4),
    "lost": _blink("red", 5),
    "estop": _alt("red", "off", 8),
    "nitro": _alt("magenta", "blue", 10),
    "link": _alt("red", "yellow", 3),
}

# Patterns the user can pick in the UI together with a colour.
USER_MODES = ["auto", "solid", "blink", "rainbow", "police", "off"]


class Lights:
    def __init__(self, hardware):
        self.hw = hardware
        self.mode = "auto"
        self.color = "white"
        self.state = "boot"
        self._override = None
        self._boot_until = time.time() + 2.0
        self._alive = True
        threading.Thread(target=self._run, daemon=True, name="lights").start()

    def set_state(self, state):
        self.state = state

    def set_override(self, fn):
        """Give the LED to a theme (kart mode): fn(seconds) -> (r, g, b). None gives it back."""
        self._override = fn

    def set_mode(self, mode, color=None):
        if mode in USER_MODES:
            self.mode = mode
        if color in COLORS:
            self.color = color

    def close(self):
        self._alive = False

    def _pattern(self):
        if self._override is not None:
            return self._override
        if self.mode == "off":
            return _solid("off")
        if self.mode == "solid":
            return _solid(self.color)
        if self.mode == "blink":
            return _blink(self.color, 2)
        if self.mode == "rainbow":
            return _rainbow(5)
        if self.mode == "police":
            return _alt("red", "blue", 6)
        state = "boot" if time.time() < self._boot_until else self.state
        return STATE_PATTERNS.get(state, _solid("white"))

    def _run(self):
        t0 = time.time()
        last = None
        while self._alive:
            rgb = self._pattern()(time.time() - t0)
            if rgb != last:
                self.hw.led(*rgb)
                last = rgb
            time.sleep(0.04)
