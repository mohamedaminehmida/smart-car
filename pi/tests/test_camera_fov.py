"""The Pi camera must use its whole sensor, and report the real field of view (real test 18 Nov 2026: ~22 deg)."""
import time

from car.camera import fov_from_crop, full_fov_mode
from car.core import CarCore
from car.hardware import NullHardware

IMX708 = [{"size": (1536, 864), "crop_limits": (768, 432, 3072, 1728), "bit_depth": 10},
          {"size": (2304, 1296), "crop_limits": (0, 0, 4608, 2592), "bit_depth": 10},
          {"size": (4608, 2592), "crop_limits": (0, 0, 4608, 2592), "bit_depth": 10}]


def test_the_smallest_full_sensor_mode_is_chosen():
    assert full_fov_mode(IMX708, 640, 480)["size"] == (2304, 1296)
    assert full_fov_mode([], 640, 480) is None


def test_field_of_view_from_the_used_sensor_area():
    assert 52 < fov_from_crop("imx708", 4608, 2592, 640, 480) < 56          # Camera Module 3, 4:3 out of 16:9
    assert 36 < fov_from_crop("imx708", 3072, 1728, 640, 480) < 39          # the cropped 1536x864 mode
    assert 25 < fov_from_crop("imx219", 1280, 960, 640, 480) < 28           # Module 2 VGA mode: "zoomed in"
    assert 80 < fov_from_crop("imx708_wide", 4608, 2592, 640, 480) < 85
    assert fov_from_crop("unknown", 100, 100, 640, 480) is None


def test_an_uncalibrated_car_adopts_the_sensor_field_of_view(tmp_path):
    core = CarCore(str(tmp_path / "c.json"), NullHardware(), "synthetic")
    core.camera.info = {"model": "imx708", "hfov_deg": 54.1}
    core._adopt_sensor_fov(time.time())
    assert core.cfg["cam_hfov_deg"] == 54.1
    core.cfg.set("cam_calib_done", 1)                     # once calibrated, the calibration wins
    core.camera.info["hfov_deg"] = 30.0
    core._fov_checked = 0.0
    core._adopt_sensor_fov(time.time())
    assert core.cfg["cam_hfov_deg"] == 54.1
