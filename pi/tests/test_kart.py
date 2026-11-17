import pytest

from car.kart import COUNTDOWN_S, SPARK_1_S, SPARK_2_S, THEME_SONG, KartMode
from car.lights import COLORS


class FakeSound:
    def __init__(self):
        self.theme = "normal"
        self.calls = []

    def sfx(self, name, interrupt=True):
        self.calls.append(("sfx", name))

    def song(self, name, loop=False, dynamic=False):
        self.calls.append(("song", name, loop, dynamic))

    def set_speed(self, ratio):
        self.calls.append(("speed", round(ratio, 2)))

    def stop(self, with_sting=True):
        self.calls.append(("stop", with_sting))

    def names(self, kind="sfx"):
        return [c[1] for c in self.calls if c[0] == kind]


class FakeLights:
    def __init__(self):
        self.override = None

    def set_override(self, fn):
        self.override = fn


def make():
    sound, lights = FakeSound(), FakeLights()
    return KartMode(sound, lights), sound, lights


def run(kart, t0, seconds, speed=0.0, nitro=False, drifting=False, step=0.02):
    t = t0
    while t < t0 + seconds:
        kart.update(t, speed, nitro, drifting)
        t += step
    return t


def started(now=100.0):
    kart, sound, lights = make()
    kart.start(now)
    t = run(kart, now, 0.7 + COUNTDOWN_S + 0.1)     # jingle, 3-2-1, GO
    return kart, sound, lights, t


def test_switching_on_takes_over_the_sound_and_the_lights():
    kart, sound, lights = make()
    kart.start(10.0)
    assert kart.active and sound.theme == "kart" and lights.override is not None
    assert ("sfx", "kart_on") in [c for c in sound.calls if c[0] == "sfx"]


def test_countdown_beeps_three_times_then_go_and_the_music_starts():
    kart, sound, lights, t = started()
    assert sound.names().count("cd_beep") == 3
    assert "cd_go" in sound.names()
    assert ("song", THEME_SONG, True, True) in sound.calls          # loops, and follows the car's speed
    assert kart.phase == "race"


def test_the_countdown_numbers_shown_on_screen():
    kart, sound, lights = make()
    kart.start(50.0)
    seen = []
    t = 50.0
    while t < 50.0 + 0.7 + 3.4:
        kart.update(t, 0.0, False, False)
        c = kart.snapshot()["count"]
        if c and (not seen or seen[-1] != c):
            seen.append(c)
        t += 0.05
    assert seen == ["3", "2", "1", "GO!"]


def test_the_countdown_lights_are_red_then_yellow_then_green():
    kart, sound, lights = make()
    kart.start(0.0)
    colours = []
    for t in (0.8, 1.8, 2.8):
        kart.update(t, 0.0, False, False)
        colours.append(lights.override(0.0))
    assert colours == [COLORS["red"], COLORS["yellow"], COLORS["green"]]


def test_the_music_follows_the_speed_of_the_car():
    kart, sound, lights, t = started()
    run(kart, t, 0.1, speed=80.0)
    assert ("speed", 0.8) in sound.calls


def test_gear_shift_blips_up_and_down():
    kart, sound, lights, t = started()
    for pct in (20, 40, 70, 95):
        t = run(kart, t, 0.1, speed=pct)
    assert sound.names().count("gear_up") == 3
    run(kart, t, 0.1, speed=5)
    assert sound.names().count("gear_down") == 1


def test_a_short_drift_screeches_but_gives_no_boost():
    kart, sound, lights, t = started()
    t = run(kart, t, 0.5, speed=50, drifting=True)
    run(kart, t, 0.2, speed=50, drifting=False)
    assert "screech" in sound.names()
    assert "boost" not in sound.names() and "spark1" not in sound.names()


def test_drift_sparks_charge_blue_then_orange_and_release_gives_a_boost():
    kart, sound, lights, t = started()
    t = run(kart, t, SPARK_1_S + 0.1, speed=50, drifting=True)
    assert "spark1" in sound.names() and kart.snapshot()["charge"] == 1
    assert lights.override(0.0) in (COLORS["blue"], COLORS["cyan"])
    t = run(kart, t, SPARK_2_S - SPARK_1_S + 0.1, speed=50, drifting=True)
    assert "spark2" in sound.names() and kart.snapshot()["charge"] == 2
    assert lights.override(0.0) in (COLORS["yellow"], COLORS["red"])
    run(kart, t, 0.1, speed=50, drifting=False)
    assert "boost" in sound.names() and kart.snapshot()["charge"] == 0


def test_drifting_when_stopped_charges_nothing():
    kart, sound, lights, t = started()
    run(kart, t, 2.0, speed=0, drifting=True)
    assert "spark1" not in sound.names()


def test_the_lights_speed_up_with_the_car():
    kart, sound, lights, t = started()
    run(kart, t, 0.1, speed=0)
    slow = {lights.override(x / 100.0) for x in range(0, 100)}
    run(kart, t + 0.1, 0.1, speed=100)
    fast = {lights.override(x / 100.0) for x in range(0, 100)}
    assert len(fast) >= len(slow) and len(fast) >= 4


def test_finish_line_plays_the_fanfare_checkered_flag_then_back_to_racing():
    kart, sound, lights, t = started()
    kart.on_autopilot_end(t, "end")
    assert kart.phase == "finished"
    assert ("song", "Victory Lap (original)", False, False) in sound.calls
    assert {lights.override(x / 100.0) for x in range(100)} <= {COLORS["white"], COLORS["off"]}
    run(kart, t, 6.5)
    assert kart.phase == "race"
    assert sound.calls[-1][:2] == ("speed", 0.0) or ("song", THEME_SONG, True, True) in sound.calls[-6:]


def test_spinning_out_flashes_red_and_yellow():
    kart, sound, lights, t = started()
    kart.on_autopilot_end(t, "lost")
    assert {lights.override(x / 100.0) for x in range(100)} == {COLORS["red"], COLORS["yellow"]}


def test_stop_gives_everything_back():
    kart, sound, lights, t = started()
    kart.stop()
    assert not kart.active and sound.theme == "normal" and lights.override is None
    assert kart.snapshot()["count"] == "" and kart.snapshot()["active"] is False
    n = len(sound.calls)
    kart.update(t + 1, 50, False, True)         # an inactive kart mode ignores the car
    assert len(sound.calls) == n
