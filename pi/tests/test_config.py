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


def test_round5_defaults_reach_old_files_but_team_choices_and_measurements_stay(tmp_path):
    p = str(tmp_path / "v6.json")
    write(p, {"_version": 6, "view_look_min_cm": 45, "guide_speed_mps": 0.35, "cam_servo_lag_s": 0.08})
    c = Config(p)
    assert c["view_look_min_cm"] == 70 and c["guide_speed_mps"] == 0.30 and c["cam_servo_lag_s"] == 0.15
    write(p, {"_version": 6, "view_look_min_cm": 50, "guide_speed_mps": 0.4, "cam_servo_lag_s": 0.08,
              "cam_calib_done": 31})
    c = Config(p)                                      # chosen values and a calibrated lag are kept
    assert c["view_look_min_cm"] == 50 and c["guide_speed_mps"] == 0.4 and c["cam_servo_lag_s"] == 0.08
