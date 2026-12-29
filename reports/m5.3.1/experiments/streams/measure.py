"""Run identical delayed-read tests against isolated native installations."""

import argparse
import hashlib
import lzma
import re
import subprocess
import sys
from pathlib import Path

from archive import serial, strict, write_once
from driver_stamp import check, origin
from evidence import require

ROOT = Path(__file__).resolve().parents[4]
TESTS = {
    "diagnostic": "tests/python/test_projection_stream.py::test_projection_descriptor_order",
    "runtime": "tests/e2e/test_layers.py::test_native_descriptor_reuse",
}


def verify(doc: dict, revision: str, *, negative: bool) -> dict:
    stamp = doc["stamp"]
    check(stamp)
    require(
        stamp["commit"] == revision
        and stamp["dirty"] is False
        and stamp["uuid"]
        and not stamp["gpu"]["other_processes"]
        and doc["cases"].keys() == TESTS.keys(),
        "stream control origin",
    )
    result = {}
    for name, case in doc["cases"].items():
        test = TESTS[name]
        source = ROOT / test.split("::")[0]
        require(
            case["command"][-1].endswith("/" + test)
            and case["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest(),
            "stream control source",
        )
        log = case["output"]
        if negative:
            hits = re.findall(r"^E\s+AssertionError: (\d+) bytes overwritten", log, re.M)
            require(
                case["exit"] == 1
                and len(hits) == 1
                and int(hits[0]) > 0
                and test.split("::")[1] in log
                and re.search(r"^1 failed in ", log, re.M),
                "expected a delayed read failure for " + name,
            )
            result[name] = int(hits[0])
        else:
            require(
                case["exit"] == 0 and re.search(r"^1 passed in ", log, re.M),
                "delayed read failed for " + name,
            )
            result[name] = 0
    return result


def pair(before: Path, after: Path) -> dict:
    a, b = [strict(lzma.decompress(p.read_bytes())) for p in (before, after)]
    old, new = a["stamp"], b["stamp"]
    require(
        all(old[k] == new[k] for k in ("uuid", "driver", "driver_sha256", "torch", "cuda"))
        and old["commit"] != new["commit"]
        and a["binary"] != b["binary"]
        and a["library"] != b["library"],
        "different stream comparison conditions or repeated binary",
    )
    return dict(
        before=verify(a, old["commit"], negative=True),
        after=verify(b, new["commit"], negative=False),
        revisions=[old["commit"], new["commit"]],
    )


def collect(out: Path, negative: bool) -> None:
    import jacquard
    import torch
    from compare.diagnostics import projections
    from jacquard import _C
    from jqbench import env

    native = Path.cwd()
    require(
        out.is_absolute()
        and not out.exists()
        and not any(out.resolve().is_relative_to(base) for base in (ROOT, native)),
        "fresh external stream results",
    )
    require(
        Path(jacquard.__file__).resolve().is_relative_to(native)
        and Path(projections.__file__).resolve().is_relative_to(native),
        "different native checkout",
    )
    env.require_idle(0)
    stamp = (
        env.stamp() | origin(__file__) | dict(uuid=str(torch.cuda.get_device_properties(0).uuid))
    )
    check(stamp)
    require(not stamp["dirty"], "dirty stream control")
    cases = {}
    for name, test in TESTS.items():
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            "/dev/null",
            "-q",
            "-s",
            "--tb=short",
            str(ROOT / test),
        ]
        proc = subprocess.run(
            command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=540
        )
        cases[name] = dict(
            command=command,
            sha256=hashlib.sha256((ROOT / test.split("::")[0]).read_bytes()).hexdigest(),
            output=proc.stdout,
            exit=proc.returncode,
        )
    payload = serial(
        dict(
            stamp=stamp,
            cases=cases,
            library=str(_C.__file__),
            binary=hashlib.sha256(Path(_C.__file__).read_bytes()).hexdigest(),
        )
    )
    write_once(out, lzma.compress(payload))
    print(verify(strict(payload), stamp["commit"], negative=negative))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expect-overwrite", action="store_true")
    args = parser.parse_args()
    collect(args.out, args.expect_overwrite)
