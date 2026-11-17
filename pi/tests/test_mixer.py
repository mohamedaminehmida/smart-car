import time

import pytest

from car import sound as snd
from car.sound import KART_SFX, SFX, SONGS, Sound


class FakeBuzzer:
    """Records every frequency sent to the buzzer (0 = silence)."""

    def __init__(self):
        self.log = []

    def buzzer(self, hz):
        self.log.append(int(round(hz)))

    def tones(self):
        return [f for f in self.log if f]


def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def short_songs(monkeypatch):
    songs = dict(SONGS)
    songs["T"] = (0.06, 0, "C5 E5 G5")                       # three 60 ms notes, no octave shift
    songs["L"] = (0.12, 0, "C5 E5 G5 C6")                    # four 120 ms notes (looped in some tests)
    monkeypatch.setattr(snd, "SONGS", songs)
    return songs


@pytest.fixture
def sound():
    hw = FakeBuzzer()
    s = Sound(hw)
    yield s, hw
    s.close()


def test_a_song_plays_its_notes_in_order_then_ends(sound, short_songs):
    s, hw = sound
    s.song("T")
    assert s.now_playing == "T"
    assert wait_for(lambda: s.now_playing == "" and len(hw.tones()) >= 3)
    assert hw.tones() == [523, 659, 784]


def test_an_effect_interrupts_the_song_and_the_song_resumes_on_the_same_note(sound, short_songs):
    s, hw = sound
    s.song("L", loop=False)
    assert wait_for(lambda: 523 in hw.tones())               # first note sounding
    time.sleep(0.05)
    s.sfx("cd_beep")                                         # 660 Hz effect, 0.28 s
    assert wait_for(lambda: 660 in hw.tones())
    assert wait_for(lambda: s.now_playing == "" and 1047 in hw.tones(), timeout=4)
    tones = hw.tones()
    i = tones.index(660)
    assert tones[i - 1] == 523                               # the interrupted note...
    assert tones[i + 1] == 523                               # ...is played again once the effect is over
    assert tones[-3:] == [659, 784, 1047]


def test_a_looping_song_wraps_around(sound, short_songs):
    s, hw = sound
    s.song("T", loop=True)
    assert wait_for(lambda: len(hw.tones()) >= 7)
    assert hw.tones()[:6] == [523, 659, 784, 523, 659, 784]
    assert s.now_playing == "T"


def test_stop_silences_everything(sound, short_songs):
    s, hw = sound
    s.song("T", loop=True)
    assert wait_for(lambda: len(hw.tones()) >= 2)
    s.stop(with_sting=False)
    time.sleep(0.15)
    n = len(hw.log)
    time.sleep(0.25)
    assert len(hw.log) == n and hw.log[-1] == 0 and s.now_playing == ""


def test_the_kart_theme_swaps_effects(sound):
    s, hw = sound
    s.theme = "kart"
    s.sfx("horn")                                            # normal horn is one A5; the kart horn is pa-pa-pa-paaa
    assert wait_for(lambda: len(hw.tones()) >= 4)
    assert hw.tones()[:3] == [523, 523, 523]
    s.theme = "normal"
    hw.log.clear()
    s.sfx("finish")                                          # the normal one is shorter than the kart one
    assert wait_for(lambda: len(hw.tones()) >= 4)
    assert len(SFX["finish"]) < len(KART_SFX["finish"])


def test_a_second_non_interrupting_effect_does_not_cut_the_first(sound):
    s, hw = sound
    s.sfx("cd_beep")
    assert wait_for(lambda: 660 in hw.tones())
    s.sfx("cd_go", interrupt=False)
    time.sleep(0.4)
    assert 1320 not in hw.tones() or hw.tones().index(660) < hw.tones().index(1320)
    assert hw.tones().count(660) == 1


def test_every_tune_and_effect_stays_in_the_buzzer_range():
    for name, (unit, shift, text) in SONGS.items():
        for hz, dur in snd.parse(text, unit, shift):
            assert dur > 0 and (hz == 0 or 300 <= hz <= 4500), (name, hz)
    for table in (SFX, KART_SFX):
        for name, notes in table.items():
            assert notes and all(d > 0 and (f == 0 or 300 <= f <= 4500) for f, d in notes), name


def test_the_racing_tunes_are_in_the_music_list():
    for name in ("Kart Circuit (original)", "Boost Lane (original)", "Victory Lap (original)"):
        assert name in SONGS
