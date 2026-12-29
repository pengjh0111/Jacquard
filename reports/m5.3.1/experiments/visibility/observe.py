"""Reproduce tool sensitivity to memory ordering outside the executor."""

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

SOURCE = Path(__file__).with_name("exchange.cu")
CASES = tuple(itertools.product(range(4), ("plain", "synccheck", "racecheck")))


def verify(data: dict, revision: str, *, pilot: bool = False) -> dict:
    stamp = data["stamp"]
    check(stamp, pilot=pilot)
    require(
        stamp["commit"] == revision
        and (pilot or not stamp["dirty"])
        and stamp["uuid"]
        and not stamp["gpu"]["other_processes"]
        and stamp["pilot"] == pilot
        and data["source"] == hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        and data["tool"]
        and data["build"]["exit"] == 0,
        "visibility provenance",
    )
    require(len(data["observations"]) == len(CASES), "visibility controls")
    failures = {}
    for row, (mode, detector) in zip(data["observations"], CASES, strict=True):
        name = f"{mode}-{detector}"
        payload = f"exchange {mode} verified 65 generations"
        require(
            row["mode"] == mode
            and row["tool"] == detector
            and row["command"][-1] == str(mode)
            and row["output"].splitlines().count(payload) == 1,
            "visibility payload " + name,
        )
        if detector == "plain":
            require(row["exit"] == 0 and row["output"].strip() == payload, "ordinary exchange")
        else:
            require(
                row["command"][:3] == ["compute-sanitizer", "--tool", detector], "visibility mode"
            )
            errors, warnings = inspect(row, name)
            if errors or warnings:
                failures[name] = [errors, warnings]
    return failures


def observe(args) -> None:
    import torch
    from jqbench import env

    require(
        args.out.is_absolute()
        and not args.out.exists()
        and not args.out.resolve().is_relative_to(Path.cwd()),
        "fresh external output",
    )
    env.require_idle(0)
    stamp = (
        env.stamp()
        | origin(__file__)
        | dict(pilot=args.pilot, uuid=str(torch.cuda.get_device_properties(0).uuid))
    )
    check(stamp, pilot=args.pilot)
    require(args.pilot or not stamp["dirty"], "dirty native build")

    def invoke(command):
        try:
            proc = subprocess.run(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240
            )
            return dict(command=command, exit=proc.returncode, output=proc.stdout)
        except subprocess.TimeoutExpired as exc:
            return dict(
                command=command, exit=124, output=(exc.stdout or b"").decode(errors="replace")
            )

    with tempfile.TemporaryDirectory() as folder:
        binary = str(Path(folder) / "exchange")
        tool = subprocess.check_output(["compute-sanitizer", "--version"], text=True)
        build = invoke(
            [
                "nvcc",
                "-std=c++20",
                "-Ilib",
                "-Ithird_party/cutlass/include",
                "-O3",
                "-DNDEBUG",
                "--generate-code=arch=compute_90a,code=[sm_90a]",
                "--expt-relaxed-constexpr",
                "-lineinfo",
                "-Xptxas=-v",
                str(SOURCE),
                "-o",
                binary,
            ]
        )
        rows = []
        if not build["exit"]:
            for mode, detector in CASES:
                command = (
                    []
                    if detector == "plain"
                    else ["compute-sanitizer", "--tool", detector, "--error-exitcode", "1"]
                )
                rows.append(dict(mode=mode, tool=detector, **invoke([*command, binary, str(mode)])))
        record = dict(
            stamp=stamp,
            source=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            tool=tool,
            build=build,
            observations=rows,
        )
        write_once(args.out, lzma.compress(serial(record)))
        failures = verify(
            strict(lzma.decompress(args.out.read_bytes())), stamp["commit"], pilot=args.pilot
        )
        print(failures)
        require(not failures, "visibility detector failures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    observe(parser.parse_args())
