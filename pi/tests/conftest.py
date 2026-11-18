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
