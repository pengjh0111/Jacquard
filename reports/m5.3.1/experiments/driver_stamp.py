"""Separate the measurement checkout from the native checkout under test."""

import hashlib
import re
import shlex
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
        isinstance(stamp.get("driver"), str)
        and re.fullmatch("[0-9a-f]{40}", stamp["driver"])
        and digest(stamp.get("driver_sha256"))
        and (pilot or stamp.get("driver_dirty") is False)
        and stamp.get("command"),
        "measurement driver",
    )


def bind(point: dict, drivers: dict) -> None:
    """Bind one measurement to its invocation and all peers from this checkout."""
    from matrix import CEILINGS

    check(point)
    driver = point["driver"]
    require(point["suite"] in CEILINGS or driver == point["commit"], "foreign suite driver")
    sha = point["driver_sha256"]
    require(drivers.setdefault(driver, sha) == sha, "mixed measurement driver digests")
    argv = shlex.split(point["command"])
    options = {}
    # Match both --name value and --name=value. Do not use a path in the
    # collector's filesystem to authenticate an archived invocation.
    args = iter(argv)
    for arg in args:
        if Path(arg).name == "measure.py":
            break
    else:
        require(False, "measurement command")
    for arg in args:
        name, sep, value = arg.partition("=")
        require(
            name in ("--suite", "--seed", "--out", "--workload", "--pilot-index")
            and name not in options,
            "measurement option",
        )
        options[name] = value if sep else next(args, None)
    require(
        options.get("--suite") == point["suite"]
        and options.get("--seed") == str(point["seed"])
        and options.get("--workload", point["key"][0]) == point["key"][0]
        and options.get("--pilot-index", "0") == "0"
        and options.get("--out")
        and Path(options["--out"]).is_absolute(),
        "measurement command",
    )
