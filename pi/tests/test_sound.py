import pytest

from car.sound import SFX, SONGS, note_freq, parse


def test_reference_pitches():
    assert note_freq("A4") == pytest.approx(440.0)
    assert note_freq("C5") == pytest.approx(523.25, abs=0.01)
    assert note_freq("R") == 0


def test_every_song_parses_and_stays_in_buzzer_range():
    for name, (unit, shift, text) in SONGS.items():
        notes = parse(text, unit, shift)
        assert len(notes) > 10, name
        for hz, dur in notes:
            assert dur > 0
            assert hz == 0 or 300 <= hz <= 4500, (name, hz)


def test_sound_effects_are_defined():
    for name in ("startup", "autopilot_on", "autopilot_off", "line_lost", "estop", "music_stop", "nitro", "horn"):
        assert SFX[name]
