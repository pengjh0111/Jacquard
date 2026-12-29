"""Separate the measurement checkout from the native checkout under test."""

import hashlib
import re
import subprocess
from pathlib import Path

from evidence import digest, require


def origin(script: str) -> dict:
    path = Path(script).resolve()

    def git(*args):
        return subprocess.check_output(["git", "-C", path.parent, *args], text=True).strip()

    return dict(
        driver=git("rev-parse", "HEAD"),
        driver_dirty=bool(git("status", "--porcelain")),
        driver_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def check(stamp: dict, *, pilot: bool = False) -> None:
    require(
        re.fullmatch("[0-9a-f]{40}", stamp["driver"])
        and digest(stamp["driver_sha256"])
        and (pilot or stamp["driver_dirty"] is False)
        and stamp["command"],
        "measurement driver",
    )
