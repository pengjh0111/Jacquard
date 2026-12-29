"""Bind one as-yet unused holdout to the measured revision and qualification."""

import argparse
import hashlib
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from archive import serial, write_once
from evidence import require
from peers.catalog import classify

ROOT = Path(__file__).resolve().parents[3]
FILES = (
    "compiler/config/policy.yaml",
    "calibration/*.json",
    "bench/compare/configs/*/*.json",
    "bench/compare/run.py",
    "bench/jqbench/routing.py",
    "reports/m5.3.1/experiments/matrix.py",
    "reports/m5.3.1/experiments/release.py",
    "reports/m5.3.1/experiments/measure.py",
)


def inputs() -> dict:
    result = {}
    for pattern in FILES:
        paths = sorted(ROOT.glob(pattern))
        require(paths, "missing freeze input " + pattern)
        for path in paths:
            result[path.relative_to(ROOT).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return result


def validate(doc: dict, seed: int, catalog: dict) -> str:
    require(
        type(seed) is int
        and 0 < seed < 2**63 - 1024
        and seed not in (42, 919, 7301, 15913)
        and doc["seed"] == seed
        and doc["commit"] == catalog["commit"]
        and doc["dirty"] is False
        and doc["qualification"] == catalog["digest"]
        and doc["files"] == inputs()
        and doc["command"]
        and datetime.fromisoformat(doc["time"]).tzinfo is not None,
        "holdout registration",
    )
    return hashlib.sha256(serial(doc)).hexdigest()


def register(lab: Path, seed: int) -> None:
    require(
        lab.is_absolute()
        and not lab.resolve().is_relative_to(ROOT)
        and not (lab / "holdout").exists(),
        "fresh external holdout",
    )
    catalog = classify((lab / "qualification.json.xz").read_bytes())

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    doc = dict(
        commit=git("rev-parse", "HEAD"),
        dirty=bool(git("status", "--porcelain")),
        command=shlex.join(sys.orig_argv),
        time=datetime.now(timezone.utc).isoformat(),
        seed=seed,
        qualification=catalog["digest"],
        files=inputs(),
    )
    digest = validate(doc, seed, catalog)
    write_once(lab / "freeze.json", serial(doc))
    print(digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    register(args.lab, args.seed)
