"""Plugin discovery in an interpreter with no imported frameworks."""

import os
import subprocess
import sys


def test_vllm_discovery_disabled():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from importlib.metadata import entry_points
import sys
entry, = entry_points(group="vllm.general_plugins", name="jacquard")
entry.load()()
assert "vllm" not in sys.modules and "torch" not in sys.modules
""",
        ],
        env={**os.environ, "JQ_VLLM": "0"},
        check=True,
    )
