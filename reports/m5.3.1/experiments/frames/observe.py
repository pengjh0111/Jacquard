"""Withdraw only the intra-warp handoff in the worker fixture."""

import argparse
import hashlib
import itertools
import lzma
import subprocess
import tempfile
from pathlib import Path

from archive import serial, strict, write_once
from barriers.check import inspect
from driver_stamp import check, origin
from evidence import require

HEADER = Path("jq/l2/ctrl/worker.cuh")
FIXTURE = Path("tests/lib/test_worker.cu")
SYNC = "  if (index != UINT_MAX)\n    __syncwarp(fullWarpMask);\n"
MODES = ("native", "shuffle")
TOOLS = ("ordinary", "synccheck", "racecheck")


def fingerprints(root: Path) -> dict:
    code = (root / "lib" / HEADER).read_text()
    require(code.count(SYNC) == 1, "unexpected frame publication")
    return {
        name: hashlib.sha256(source).hexdigest()
        for name, source in [
            ("native", code.encode()),
            ("shuffle", code.replace(SYNC, "").encode()),
            ("fixture", (root / FIXTURE).read_bytes()),
        ]
    }


def verify(data: dict, revision: str) -> dict:
    stamp = data["stamp"]
    check(stamp)
    require(
        stamp["commit"] == revision
        and not stamp["dirty"]
        and stamp["uuid"]
        and not stamp["gpu"]["other_processes"]
        and data["tool"]
        and data["sources"] == fingerprints(Path(__file__).resolve().parents[4]),
        "frame control provenance",
    )
    images = data["images"]
    require(
        images.keys() == set(MODES) and images["native"]["sha256"] != images["shuffle"]["sha256"],
        "frame control images",
    )
    result = {}
    for row, (mode, tool) in zip(data["runs"], itertools.product(MODES, TOOLS), strict=True):
        key = mode + "-" + tool
        cmd = row["command"]
        require(
            (row["mode"], row["tool"]) == (mode, tool)
            and cmd[-1] == images[mode]["path"]
            and images[mode]["command"][-1] == cmd[-1],
            "frame control command",
        )
        if tool == "ordinary":
            require(
                row["exit"] == 0 and not row["output"].strip() and len(cmd) == 1, "frame payload"
            )
            continue
        require(
            cmd[:-1]
            == [
                "compute-sanitizer",
                "--tool",
                tool,
                "--kernel-name",
                "kns=frameHandoff",
                "--error-exitcode",
                "1",
            ]
            and "No kernels" not in row["output"],
            "frame detector",
        )
        counts = inspect(row, key)
        negative = (mode, tool) == ("shuffle", "racecheck")
        require(
            any(counts) == negative
            and (
                not negative
                or all(
                    t in row["output"]
                    for t in ("frameHandoff", "test_worker.cu", "Read access", "Write access")
                )
            ),
            "frame ordering " + key,
        )
        result[key] = counts
    return result


def collect(out: Path) -> None:
    import torch
    from jqbench import env

    require(
        out.is_absolute() and not out.exists() and not out.resolve().is_relative_to(Path.cwd()),
        "frame output",
    )
    env.require_idle(0)
    stamp = (
        env.stamp() | origin(__file__) | dict(uuid=str(torch.cuda.get_device_properties(0).uuid))
    )
    check(stamp)
    require(not stamp["dirty"], "dirty worker")
    tool = subprocess.check_output(["compute-sanitizer", "--version"], text=True)
    sources = fingerprints(Path.cwd())
    images, runs = {}, []
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        include = root / "include"
        replacement = include / HEADER
        replacement.parent.mkdir(parents=True)
        replacement.write_text((Path("lib") / HEADER).read_text().replace(SYNC, ""))
        for mode in MODES:
            binary = str(root / mode)
            command = [
                "nvcc",
                "-O3",
                "-std=c++20",
                "-lineinfo",
                "-arch=sm_90a",
                "--expt-relaxed-constexpr",
                *([f"-I{include}"] if mode == "shuffle" else []),
                "-Ilib",
                "-Ithird_party/cutlass/include",
                str(FIXTURE),
                "-o",
                binary,
            ]
            subprocess.run(command, check=True, timeout=120)
            images[mode] = dict(
                path=binary,
                command=command,
                sha256=hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
            )
            for action in TOOLS:
                cmd = (
                    []
                    if action == "ordinary"
                    else [
                        "compute-sanitizer",
                        "--tool",
                        action,
                        "--kernel-name",
                        "kns=frameHandoff",
                        "--error-exitcode",
                        "1",
                    ]
                )
                cmd.append(binary)
                proc = subprocess.run(
                    cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60
                )
                runs.append(
                    dict(
                        mode=mode,
                        tool=action,
                        command=cmd,
                        output=proc.stdout,
                        exit=proc.returncode,
                    )
                )
    record = serial(dict(stamp=stamp, tool=tool, images=images, sources=sources, runs=runs))
    write_once(out, lzma.compress(record))
    print(verify(strict(record), stamp["commit"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    collect(parser.parse_args().out)
