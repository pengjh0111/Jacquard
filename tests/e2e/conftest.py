import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def checkpoint() -> Path:
    return Path(os.environ["JQ_QWEN3_30B_A3B_PATH"])
