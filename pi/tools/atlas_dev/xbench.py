"""atlas_bench with an experiment: ATLAS_PATCH='python code' python3 tools/atlas_dev/xbench.py [atlas_bench args]
(the patch runs before the workers fork, so every run sees it)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.dirname(HERE))
import atlas_bench  # noqa: E402

if os.environ.get("ATLAS_PATCH"):
    exec(os.environ["ATLAS_PATCH"], {})
sys.exit(atlas_bench.main())
