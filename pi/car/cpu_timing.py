"""Where does the CPU time of a vision frame go? ([P3], round 5b, November 2026)

The Pi 4 is about 3x slower than the dev container, and "the car does not work as intended" was partly a car that
saw the line 6 times a second. To know what to speed up, every stage of the vision step adds its own duration to a
small dict (milliseconds), at a cost of about a microsecond per stage:

    laps = Laps()
    ... resize ...
    laps.lap("prep")          # time since the previous lap (or since Laps() was made)
    ... background ...
    laps.lap("background")

The perception puts the detector's laps and its own into `TrackResult.debug["ms"]`; `tools/bench_cpu.py` prints
them (mean / 95th percentile) for the recorded real videos, on the Pi itself.
"""
import time

# The clock of every Laps. perf_counter = wall time, what the car lives by. On a busy development machine (other
# programs share the CPU) the thread's own CPU time is steadier: tools/bench_cpu.py --cpu-clock switches to it.
clock = time.perf_counter


def use_thread_clock(on=True):
    global clock
    clock = time.thread_time if on else time.perf_counter


class Laps(dict):
    """{stage: milliseconds} filled by lap(); a stage timed twice adds up."""

    def __init__(self):
        super().__init__()
        self._t = clock()

    def lap(self, name):
        t = clock()
        self[name] = self.get(name, 0.0) + (t - self._t) * 1000.0
        self._t = t
        return t

    def restart(self):
        """Start the next lap now (time spent since the last lap is not counted anywhere)."""
        self._t = clock()

    def add(self, other, prefix=""):
        """Merge another {stage: ms} into this one (stages prefixed)."""
        for k, v in (other or {}).items():
            self[prefix + k] = self.get(prefix + k, 0.0) + float(v)
        return self
