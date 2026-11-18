"""Health of the Raspberry Pi, for the session recordings: CPU temperature, throttling, load, memory.

Why: "the car got slow / missed the bend after two minutes" is often the Pi, not the code: above ~80 C the CPU slows
itself down, and a weak battery makes the firmware throttle ("under-voltage"). These numbers are read from files
(no subprocess, a few microseconds each) by the session writer thread every couple of seconds - never by the 50 Hz
control loop or the vision thread. On a PC (no such files) the values are None.
"""
import os
import shutil
import subprocess
import time

THERMAL = "/sys/class/thermal/thermal_zone0/temp"
THROTTLED_FILES = ("/sys/devices/platform/soc/soc:firmware/get_throttled",
                   "/sys/devices/platform/soc/soc:firmware/raspberrypi-hwmon/throttled")
# bits of the firmware's throttled word (vcgencmd get_throttled)
THROTTLE_BITS = {0: "under-voltage now", 1: "frequency capped now", 2: "throttled now", 3: "soft temperature limit now",
                 16: "under-voltage happened", 17: "frequency cap happened", 18: "throttling happened",
                 19: "soft temperature limit happened"}
_VCGENCMD_EVERY_S = 10.0
_last_vc = [0.0, None]


def _read(path):
    try:
        with open(path, "r", encoding="ascii") as f:
            return f.read().strip()
    except (OSError, ValueError):
        return None


def cpu_temp_c():
    v = _read(THERMAL)
    try:
        return None if v is None else round(int(v) / 1000.0, 1)
    except ValueError:
        return None


def throttled():
    """The firmware's throttled bit word (int) or None. sysfs first; `vcgencmd` at most every 10 s as a fallback."""
    for p in THROTTLED_FILES:
        v = _read(p)
        if v:
            try:
                return int(v, 16)          # the firmware prints the word in hex ("50005"), with or without 0x
            except ValueError:
                pass
    now = time.time()
    if now - _last_vc[0] < _VCGENCMD_EVERY_S:
        return _last_vc[1]
    _last_vc[0] = now
    if shutil.which("vcgencmd") is None:
        return None
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=1.0).stdout
        _last_vc[1] = int(out.strip().split("=")[-1], 16)
    except (OSError, ValueError, subprocess.SubprocessError):
        _last_vc[1] = None
    return _last_vc[1]


def throttle_flags(word):
    if not word:
        return []
    return [text for bit, text in THROTTLE_BITS.items() if word & (1 << bit)]


def mem_available_mb():
    v = _read("/proc/meminfo")
    if not v:
        return None
    for line in v.splitlines():
        if line.startswith("MemAvailable:"):
            try:
                return round(int(line.split()[1]) / 1024.0)
            except (IndexError, ValueError):
                return None
    return None


def sample():
    """One health sample (JSON-able)."""
    try:
        load = [round(x, 2) for x in os.getloadavg()]
    except (OSError, AttributeError):
        load = None
    word = throttled()
    return {"cpu_c": cpu_temp_c(), "throttled": None if word is None else hex(word), "flags": throttle_flags(word),
            "load": load, "mem_mb": mem_available_mb()}
