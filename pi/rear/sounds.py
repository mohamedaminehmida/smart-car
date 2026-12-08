"""Alarm sounds of the rear guard, on the car's buzzer.

The piezo cannot change its volume; it is loudest near its resonance (~2.7 kHz) and when it sounds all the time.
So "loud" = fast pulses at the resonance, "very loud" = a continuous two-tone siren around it, "notify" = short,
softer mid tones. Guidance sounds (telling the person which way to step) come later: guide_side / guide_m are
already in every report.

`AlarmPlayer` runs in its own thread and repeats the pattern of the CURRENT state until the state changes.
Sink: any object with `buzzer(freq_hz)` (the car's hardware object), or None to only log.
"""
import threading
import time

PATTERNS = {
    # (freq_hz, seconds) ... repeated while the state lasts
    "alarm_fall": [(2700, 0.25), (2200, 0.25)],                       # very loud: continuous siren
    "alarm_close": [(2700, 0.08), (0, 0.06)],                         # loud: fast beeping "stop, stop, stop"
    "notify_lost": [(1320, 0.15), (0, 0.15), (880, 0.3), (0, 1.4)],   # notify: down-going "where are you?"
    "notify_off_line": [(1100, 0.12), (0, 0.12), (1100, 0.12), (0, 1.6)],
    "notify_far": [(990, 0.2), (0, 1.8)],
}


class AlarmPlayer:
    def __init__(self, sink=None, log=None):
        self.sink = sink
        self.log = log
        self.current = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._th = None

    def __call__(self, report):
        """Use as a guard listener."""
        self.set(report.sound)

    def set(self, name):
        with self._lock:
            if name == self.current:
                return
            self.current = name
        if self.log:
            self.log("sound: %s" % (name or "off"))
        if self.sink is None:
            return
        if self._th is None or not self._th.is_alive():
            self._stop.clear()
            self._th = threading.Thread(target=self._run, daemon=True)
            self._th.start()

    def _run(self):
        while not self._stop.is_set():
            name = self.current
            pat = PATTERNS.get(name)
            if not pat:
                self._buzz(0)
                time.sleep(0.05)
                continue
            for hz, dur in pat:
                if self._stop.is_set() or self.current != name:
                    break
                self._buzz(hz)
                time.sleep(dur)
        self._buzz(0)

    def _buzz(self, hz):
        try:
            self.sink.buzzer(hz)
        except Exception:
            pass

    def close(self):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=1.0)
