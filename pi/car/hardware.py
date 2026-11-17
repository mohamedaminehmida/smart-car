"""Shield access. Register map and wiring follow Freenove's mDev.py (CC BY-NC-SA 3.0).

Steering servo = SERVO1 (90 deg = straight, >90 = left), camera pan = SERVO2,
camera tilt = SERVO3. Motors: PWM 0..1000, DIR 1 = forward. RGB LED and buzzer
are driven through the same I2C shield; the LED is active-low.
"""
import threading
import time

try:
    from smbus2 import SMBus
except ImportError:  # pragma: no cover - older images ship python3-smbus
    try:
        from smbus import SMBus
    except ImportError:
        SMBus = None

I2C_ADDR = 0x18
CMD_SERVO1, CMD_SERVO2, CMD_SERVO3, CMD_SERVO4 = 0, 1, 2, 3
CMD_PWM1, CMD_PWM2, CMD_DIR1, CMD_DIR2 = 4, 5, 6, 7
CMD_BUZZER = 8
CMD_IO1, CMD_IO2, CMD_IO3 = 9, 10, 11  # R, G, B (active-low)
CMD_SONIC = 12
SONIC_MAX_HIGH_BYTE = 50   # mDev.py: a high byte above this is a corrupted read


def _angle_to_pulse(angle):
    angle = min(max(angle, 0), 180)
    return 500 + (2500 - 500) * angle / 180.0


class Hardware:
    """Real shield. Every write is skipped when the value did not change."""

    def __init__(self, addr=I2C_ADDR):
        if SMBus is None:
            raise RuntimeError("smbus2 is not installed (pip install smbus2)")
        self.addr = addr
        self.bus = SMBus(1)
        self._lock = threading.Lock()
        self._last = {}

    def _write(self, cmd, value, force=False):
        value = int(value)
        if not force and self._last.get(cmd) == value:
            return
        with self._lock:
            try:
                data = [value >> 8, value & 0xFF]
                # Freenove repeats each write 3x: the shield's I2C is flaky.
                for _ in range(3):
                    self.bus.write_i2c_block_data(self.addr, cmd, data)
                    time.sleep(0.001)
                self._last[cmd] = value
            except OSError as e:
                print("I2C error:", e)

    # -- actuators ---------------------------------------------------------
    def steer(self, angle_deg):
        self._write(CMD_SERVO1, _angle_to_pulse(angle_deg))

    def camera(self, pan_deg, tilt_deg):
        self._write(CMD_SERVO2, _angle_to_pulse(pan_deg))
        self._write(CMD_SERVO3, _angle_to_pulse(tilt_deg))

    def drive(self, left_pct, right_pct):
        """Signed percent per rear wheel, -100..100."""
        for pct, dir_cmd, pwm_cmd in ((left_pct, CMD_DIR2, CMD_PWM2),
                                      (right_pct, CMD_DIR1, CMD_PWM1)):
            self._write(dir_cmd, 1 if pct >= 0 else 0)
            self._write(pwm_cmd, min(abs(pct), 100) * 10)

    def stop(self):
        # Forced so an emergency stop is never swallowed by the change filter.
        self._write(CMD_PWM1, 0, force=True)
        self._write(CMD_PWM2, 0, force=True)

    def buzzer(self, freq_hz):
        self._write(CMD_BUZZER, max(0, int(freq_hz)))

    def led(self, r, g, b):
        # Shield LED pins are active-low: 0 = lit.
        self._write(CMD_IO1, 0 if r else 1)
        self._write(CMD_IO2, 0 if g else 1)
        self._write(CMD_IO3, 0 if b else 1)

    # -- sensor --------------------------------------------------------------
    def sonic_cm(self):
        """Ultrasonic distance in cm, or None (no echo / no sensor / bad read).

        Same register and the same read-back check as Freenove's mDev.readReg / getSonic: the shield's I2C is
        flaky, so the echo time is read twice in two ways and accepted only when both high bytes agree.
        distance = echo time (us) x 17 / 1000 (speed of sound, there and back)."""
        with self._lock:
            for _ in range(10):
                try:
                    self.bus.write_i2c_block_data(self.addr, CMD_SONIC, [0])
                    a = self.bus.read_i2c_block_data(self.addr, CMD_SONIC, 1)
                    self.bus.write_byte(self.addr, CMD_SONIC + 1)
                    self.bus.read_i2c_block_data(self.addr, CMD_SONIC + 1, 1)
                    self.bus.write_byte(self.addr, CMD_SONIC)
                    c = self.bus.read_byte_data(self.addr, CMD_SONIC)
                    self.bus.write_byte(self.addr, CMD_SONIC + 1)
                    d = self.bus.read_byte_data(self.addr, CMD_SONIC + 1)
                except OSError:
                    continue
                if a[0] == c and c < SONIC_MAX_HIGH_BYTE:
                    echo = c << 8 | d
                    return echo * 17.0 / 1000.0 if echo > 0 else None
        return None

    def close(self):
        self.stop()
        self.buzzer(0)
        self.led(0, 0, 0)
        self.steer(90)
        try:
            self.bus.close()
        except OSError:
            pass


class NullHardware:
    """Used with --dev on a PC: same interface, only remembers what was asked."""

    def __init__(self):
        self.state = {}

    def steer(self, angle_deg):
        self.state["steer"] = angle_deg

    def camera(self, pan_deg, tilt_deg):
        self.state["cam"] = (pan_deg, tilt_deg)

    def drive(self, left_pct, right_pct):
        self.state["drive"] = (left_pct, right_pct)

    def stop(self):
        self.state["drive"] = (0, 0)

    def buzzer(self, freq_hz):
        self.state["buzzer"] = freq_hz

    def led(self, r, g, b):
        self.state["led"] = (r, g, b)

    def sonic_cm(self):
        return self.state.get("sonic_cm")      # tests set it; None = no sensor

    def close(self):
        pass
