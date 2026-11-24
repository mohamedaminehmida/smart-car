import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# The simulator draws a 5 cm tape (sim_world.TAPE_M), the size most closed-loop tests were tuned with, while the
# car's default tape width is now the team's real 3 cm. Tests build their Config from the defaults: give them the
# simulator's tape width (tests that care set tape_width_cm explicitly).
import dataclasses  # noqa: E402

from car import config as _config  # noqa: E402

_config.PARAMS[:] = [dataclasses.replace(p, default=5.0) if p.key == "tape_width_cm" else p for p in _config.PARAMS]
if hasattr(_config, "SPEC"):
    _config.SPEC.update({p.key: p for p in _config.PARAMS})


# [T2] the long end-to-end driving matrix (tests/test_end_to_end_driving.py, ~25 min on 2 cores) runs on request:
#   python -m pytest -q tests --runslow        (or E2E_SLOW=1)
def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="also run the tests marked slow")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long end-to-end runs (skipped unless --runslow or E2E_SLOW=1)")


def pytest_collection_modifyitems(config, items):
    import pytest
    if config.getoption("--runslow") or os.environ.get("E2E_SLOW"):
        return
    skip = pytest.mark.skip(reason="slow: run with --runslow (or E2E_SLOW=1)")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
