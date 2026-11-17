import json

from car.config import CONFIG_VERSION, Config


def write(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def test_an_old_settings_file_picks_up_the_new_default_detector(tmp_path):
    p = str(tmp_path / "old.json")
    write(p, {"vision_mode": "birdseye", "kp": 1.3, "steer_slew": 5.0})        # saved by an older version
    c = Config(p)
    assert c["vision_mode"] == "tape"                  # the new default reaches the car
    assert c["steer_slew"] == 8.0
    assert c["kp"] == 1.3                              # everything else the user set is kept


def test_a_choice_made_after_the_migration_is_kept(tmp_path):
    p = str(tmp_path / "c.json")
    write(p, {"vision_mode": "birdseye"})
    c = Config(p)
    c.set("vision_mode", "birdseye")
    c.save()
    assert json.load(open(p))["_version"] == CONFIG_VERSION
    assert Config(p)["vision_mode"] == "birdseye"


def test_unknown_or_broken_files_do_not_stop_the_car(tmp_path):
    p = str(tmp_path / "bad.json")
    open(p, "w").write("{not json")
    assert Config(p)["vision_mode"] == "tape"
