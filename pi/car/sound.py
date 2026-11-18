"""Buzzer sound effects, songs and a small mixer.

The shield buzzer takes a frequency in Hz (0 = silent). It is a small piezo that is
loudest around 1-4 kHz, so songs are written in normal pitch and shifted up an
octave before playing. Public-domain tunes plus original jingles only.

The buzzer plays one note at a time, so the "mixer" works like a game with one voice:
  * a SONG (one-shot or looping) is the background layer;
  * a sound effect takes the buzzer immediately, and when it ends the song carries on
    from the note it was interrupted on;
  * `set_speed` makes a looping song faster and slightly higher as the car speeds up.
`theme = "kart"` swaps some effects for their arcade-racing versions (see KART_SFX).
"""
import threading
import time

_SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def note_freq(name):
    """'C#5' -> Hz. 'R' is a rest."""
    if name == "R":
        return 0
    n = _SEMI[name[0]]
    i = 1
    if name[i] == "#":
        n, i = n + 1, i + 1
    elif name[i] == "b":
        n, i = n - 1, i + 1
    octave = int(name[i:])
    return 440.0 * 2 ** ((n + 12 * (octave - 4) - 9) / 12.0)


def parse(text, unit_s, shift=0):
    """'E4:1 R:.5 G4:2' -> [(hz, seconds)]; durations are in units of unit_s."""
    out = []
    for tok in text.split():
        name, _, dur = tok.partition(":")
        hz = note_freq(name)
        if hz:
            hz *= 2 ** shift
        out.append((hz, float(dur or 1) * unit_s))
    return out


def sweep(f0, f1, steps, step_s):
    return [(f0 + (f1 - f0) * i / (steps - 1), step_s) for i in range(steps)]


SONGS = {
    "Ode to Joy": (0.34, 1,
        "E4 E4 F4 G4 G4 F4 E4 D4 C4 C4 D4 E4 E4:1.5 D4:.5 D4:2 "
        "E4 E4 F4 G4 G4 F4 E4 D4 C4 C4 D4 E4 D4:1.5 C4:.5 C4:2 "
        "D4 D4 E4 C4 D4 E4:.5 F4:.5 E4 C4 D4 E4:.5 F4:.5 E4 D4 C4 D4 G3:2 "
        "E4 E4 F4 G4 G4 F4 E4 D4 C4 C4 D4 E4 D4:1.5 C4:.5 C4:3"),
    "Fur Elise": (0.13, 1,
        "E5 D#5 E5 D#5 E5 B4 D5 C5 A4:3 C4 E4 A4 B4:3 E4 G#4 B4 C5:3 E4 E5 D#5 "
        "E5 D#5 E5 B4 D5 C5 A4:3 C4 E4 A4 B4:3 E4 C5 B4 A4:4 R:2 "
        "E5 D#5 E5 D#5 E5 B4 D5 C5 A4:3 C4 E4 A4 B4:3 E4 G#4 B4 C5:4 R:2 "
        "E5 D#5 E5 B4 D5 C5 A4:3 C4 E4 A4 B4:3 E4 C5 B4 A4:6"),
    "Happy Birthday": (0.42, 1,
        "G4:.75 G4:.25 A4 G4 C5 B4:2 G4:.75 G4:.25 A4 G4 D5 C5:2 "
        "G4:.75 G4:.25 G5 E5 C5 B4 A4 F5:.75 F5:.25 E5 C5 D5 C5:2"),
    "Pit Lane (original)": (0.11, 1,
        "A4 C5 E5 A5 G5 E5 C5 E5 F5 A5 C6 A5 G5 E5 D5 E5 "
        "A4 C5 E5 A5 G5 E5 C5 E5 D5 F5 A5 F5 E5:2 R "
        "C5 E5 G5 C6 B5 G5 E5 G5 A5 C6 E6 C6 B5 G5 E5 G5 A5:4 R:2 "
        "A5:.5 A5:.5 A5 E5 A5 E6:4"),
    # --- arcade racing set: original tunes, written for this car --------------------------
    "Kart Circuit (original)": (0.13, 1,
        "E5:1 E5:1 G5:2 E5:1 G5:1 C6:2 B5:1 G5:1 D5:2 G5:2 R:1 "
        "D5:1 D5:1 F5:2 D5:1 F5:1 A5:2 G5:1 E5:1 C5:2 E5:2 R:1 "
        "A5:1 A5:1 C6:2 A5:1 C6:1 E6:2 D6:1 B5:1 G5:2 B5:2 R:1 "
        "C6:1 B5:1 A5:1 G5:1 F5:2 E5:2 D5:2 C5:4 R:2 "
        "E5:1 E5:1 G5:2 E5:1 G5:1 C6:2 B5:1 G5:1 D5:2 G5:2 R:1 "
        "D5:1 D5:1 F5:2 D5:1 F5:1 A5:2 G5:1 E5:1 C5:2 E5:2 R:1 "
        "C5 D5 E5 F5 G5 A5 B5 C6:3 R:3"),
    "Boost Lane (original)": (0.09, 1,
        "D5 F5 A5 F5 D6 A5 F5 A5 Bb4 D5 F5 D5 Bb5 F5 D5 F5 "
        "C5 E5 G5 E5 C6 G5 E5 G5 A4 C#5 E5 C#5 A5 E5 C#5 E5 "
        "D6:2 C6:1 Bb5:1 A5:2 F5:2 G5:2 A5:1 Bb5:1 A5:4 R:2 "
        "D5 F5 A5 F5 D6 A5 F5 A5 Bb4 D5 F5 D5 Bb5 F5 D5 F5 "
        "G5 Bb5 D6 Bb5 G6 D6 Bb5 D6 A5 C#6 E6 C#6 A6:4 R:2"),
    "Victory Lap (original)": (0.13, 1,
        "C5:1 E5:1 G5:1 C6:3 R:1 G5:1 C6:1 E6:4 R:1 D6:1 E6:1 F6:1 G6:7"),
}

SFX = {
    "startup": parse("C5:.5 E5:.5 G5:.5 C6:1.5", 0.09),
    "connect": parse("G5:1 C6:1.5", 0.07),
    "autopilot_on": parse("C5:1 G5:1 C6:1 E6:2", 0.07),
    "autopilot_off": parse("E6:1 C6:1 G5:1 C5:2", 0.07),
    "line_lost": parse("A5:1 E5:1 A5:1 E5:1 A5:1 E5:1", 0.12),
    "link_lost": parse("A5:1 R:1 A5:1 R:1 A5:3 R:1 A5:3 R:1 A5:3", 0.09),
    "estop": sweep(2800, 500, 14, 0.035) + parse("R:1 G4:6", 0.05),
    "music_stop": parse("G5:1 E5:1 C5:3", 0.1),
    "reset": parse("C5:1 G5:2", 0.07),
    "nitro": sweep(700, 3000, 12, 0.025),
    "horn": parse("A5:3", 0.08),
    "finish": parse("C5:1 E5:1 G5:1 C6:3", 0.09),
    # [T] lost-line recovery (car/tracking.py): the car tells the person it guides what it is doing
    "recover_stop": parse("E5:1 C5:2", 0.09),                        # "I am stopping to look for the line"
    "reverse_beep": parse("B5:2 R:1 B5:2 R:1 B5:2", 0.1),            # like a truck: BEFORE any movement backwards
    "recover_alert": parse("A5:1 R:1 A5:1 R:3 A5:1 R:1 A5:1", 0.1),  # "line not found, I stay here"
    "recovered": parse("C5:1 E5:1 G5:2", 0.08),                      # "line found, going on"
}

# --- arcade racing effects (used by the kart mode) -----------------------------------------
_SCREECH = [2400, 1900, 2700, 2100, 3000, 2200, 2600, 1800]          # tyres: a rough, jumpy chirp
_ROULETTE = [1046, 1319, 1175, 1568, 1319, 1760, 1397, 1976, 1568, 2093]   # the item box spinning

KART_SFX = {
    "cd_beep": [(660, 0.28)],                                        # 3 - 2 - 1
    "cd_go": [(1320, 0.16), (1760, 0.55)],                           # GO!
    "kart_on": parse("C5:.5 E5:.5 G5:.5 C6:.5 E6:.5 G6:1.5", 0.05),
    "kart_off": parse("G5:1 E5:1 C5:3", 0.07),
    "screech": [(f, 0.02) for f in _SCREECH],                        # looped while drifting
    "spark1": parse("E6:1 A6:2", 0.045),                             # blue sparks: first charge
    "spark2": parse("C7:1 E7:1 G7:2", 0.04),                         # orange sparks: full charge
    "boost": parse("C5:1 E5:1 G5:1 C6:1 E6:1 G6:1 C7:1", 0.035) + sweep(1200, 3300, 8, 0.02),
    "gear_up": [(1000, 0.03), (1500, 0.05)],
    "gear_down": [(1500, 0.03), (950, 0.05)],
    "item_get": [(f, 0.04) for f in _ROULETTE] + parse("R:1 G5:1 C6:1 E6:1 G6:4", 0.07),
    "spin_out": [(f, 0.06) for f in (1500, 1100, 1400, 1000, 1300, 900, 1200, 800, 1100, 700, 900, 600, 700, 500)],
    "kart_horn": parse("C5:1 R:.5 C5:1 R:.5 C5:1 R:.5 G5:4", 0.075),
    "finish": parse("C5:1 E5:1 G5:1 C6:2 R:1 G5:1 C6:1 E6:2 R:1 G6:5", 0.075),
}
# What the car's normal sound events become while the kart theme is on.
KART_THEME = {
    "autopilot_on": "item_get", "autopilot_off": "gear_down", "line_lost": "spin_out",
    "nitro": "boost", "horn": "kart_horn", "finish": "finish",
}


class Sound:
    TEMPO_MIN, TEMPO_MAX = 0.9, 1.4      # looping song speed (x) at standstill / full speed
    PITCH_MAX = 0.06                     # looping song is up to ~1 semitone higher at full speed

    def __init__(self, hardware):
        self.hw = hardware
        self.theme = "normal"
        self.now_playing = ""
        self._cond = threading.Condition()
        self._sfx = None            # (notes, name) waiting to play; takes the buzzer at once
        self._sfx_busy = False
        self._bg = None             # dict(name, notes, loop, dynamic)
        self._bg_i = 0              # next note of the background song
        self._epoch = 0             # bumped by stop(): aborts whatever is sounding
        self._speed = 0.0
        self._alive = True
        threading.Thread(target=self._run, daemon=True, name="sound").start()

    # -- public ------------------------------------------------------------
    def sfx(self, name, interrupt=True):
        if self.theme == "kart":
            name = KART_THEME.get(name, name)
            notes = KART_SFX.get(name) or SFX.get(name)
        else:
            notes = SFX.get(name) or KART_SFX.get(name)
        if not notes:
            return
        with self._cond:
            if not interrupt and (self._sfx is not None or self._sfx_busy):
                return                     # (a song does not block it: the song just pauses)
            self._sfx = (notes, name)
            self._cond.notify()

    def song(self, name, loop=False, dynamic=False):
        spec = SONGS.get(name)
        if not spec:
            return
        unit, shift, text = spec
        with self._cond:
            self._bg = {"name": name, "notes": parse(text, unit, shift), "loop": loop, "dynamic": dynamic}
            self._bg_i = 0
            self.now_playing = name
            self._cond.notify()

    def set_speed(self, ratio):
        """0..1: how fast the car goes; a dynamic looping song follows it."""
        self._speed = min(max(ratio, 0.0), 1.0)

    def stop(self, with_sting=True):
        with self._cond:
            was_song = self._bg is not None
            self._bg, self._sfx, self._bg_i = None, None, 0
            self._epoch += 1
            self.now_playing = ""
        self.hw.buzzer(0)
        if with_sting and was_song:
            self.sfx("music_stop")

    def song_names(self):
        return list(SONGS)

    def close(self):
        self._alive = False
        self.stop(with_sting=False)
        with self._cond:
            self._cond.notify_all()

    # -- worker --------------------------------------------------------------
    def _tone(self, hz, seconds, abort):
        """Sound one note (hz = 0: rest) for `seconds`; False if it was cut short."""
        end = time.time() + seconds
        if hz:
            self.hw.buzzer(hz)
        while True:
            left = end - time.time()
            if left <= 0:
                break
            if abort():
                self.hw.buzzer(0)
                return False
            time.sleep(min(left, 0.01))
        if hz:
            self.hw.buzzer(0)
        return True

    def _run(self):
        while self._alive:
            with self._cond:
                self._cond.wait_for(lambda: self._sfx is not None or self._bg is not None or not self._alive)
                if not self._alive:
                    break
                sfx, self._sfx = self._sfx, None
                self._sfx_busy = sfx is not None
                epoch = self._epoch
            if sfx is not None:
                self._play_sfx(sfx[0], epoch)
                self._sfx_busy = False
                continue
            self._play_next_background_note(epoch)

    def _play_sfx(self, notes, epoch):
        def abort():
            return self._epoch != epoch or self._sfx is not None or not self._alive   # stop, or a newer effect
        for hz, dur in notes:
            if not self._tone(hz, max(dur - 0.012, 0.008), abort):
                return
            time.sleep(0.012)                      # short gap separates repeated notes
        self.hw.buzzer(0)

    def _play_next_background_note(self, epoch):
        bg, i = self._bg, self._bg_i
        if bg is None:
            return
        hz, dur = bg["notes"][i]
        if bg["dynamic"]:
            tempo = self.TEMPO_MIN + (self.TEMPO_MAX - self.TEMPO_MIN) * self._speed
            dur /= tempo
            hz *= 1.0 + self.PITCH_MAX * self._speed

        def abort():
            return self._epoch != epoch or self._sfx is not None or not self._alive
        if not self._tone(hz, max(dur - 0.012, 0.008), abort):
            return                                  # an effect took over: this note is played again afterwards
        time.sleep(0.012)
        with self._cond:
            if self._epoch != epoch or self._bg is not bg:
                return
            self._bg_i += 1
            if self._bg_i >= len(bg["notes"]):
                self._bg_i = 0
                if not bg["loop"]:
                    self._bg = None
                    self.now_playing = ""
