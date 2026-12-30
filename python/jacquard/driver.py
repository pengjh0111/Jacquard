"""Compile one layer against the selected device and the installed leaf registry."""

import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

from . import _C
from .frontend import import_layer
from .spec import MoESpec


@dataclass(frozen=True)
class Artifact:
    spec: MoESpec
    device: int
    cubin: bytes
    layout: dict[str, int]


def _run(args: list) -> str:
    result = subprocess.run(args, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed\n{result.stdout}{result.stderr}")
    return result.stdout + result.stderr


def compile(
    spec: MoESpec,
    gpu: str,
    *,
    link: str | None = None,
    tile: str | None = None,
    schedule: str | Path | None = None,
    device: int | None = None,
) -> Artifact:
    root = Path(_C.__file__).parent
    desc = root / "targets/gpu" / f"{gpu}.yaml"
    if device is None:
        device = torch.cuda.current_device()
    major, minor, sms, smem, regs = _C.properties(device)
    with TemporaryDirectory(prefix="jacquard-") as tmp:
        layer = Path(tmp) / "layer.mlir"
        source = layer.with_suffix(".cu")
        cubin = layer.with_suffix(".cubin")
        layer.write_text(import_layer(spec))
        args = [
            root / "bin/jq-compile",
            layer,
            "--gpu",
            desc,
            "--sms",
            str(sms),
            "--ranks",
            str(spec.ranks),
            "--ops",
            root / "data/ops.json",
            "--output",
            source,
        ]
        if link:
            args.extend(["--link", root / "targets/link" / f"{link}.yaml"])
        if schedule:
            args.extend(["--schedule", schedule])
        if tile:
            args.extend(["--tile", tile])
        layout = json.loads(_run(args))
        target = yaml.safe_load(desc.read_text())
        for field, expected, actual in (
            ("compute_capability", target["compute_capability"], [major, minor]),
            ("memory.smem", target["memory"]["smem"], smem),
            ("registers.per_block", target["registers"]["per_block"], regs),
        ):
            if expected != actual:
                raise ValueError(f"{desc}: {field}={expected}, device {device} has {actual}")
        cuda = os.environ.get("CUDA_HOME")
        log = _run(
            [
                Path(cuda) / "bin/nvcc" if cuda else "nvcc",
                "--cubin",
                "-std=c++20",
                "--expt-relaxed-constexpr",
                "-O3",
                "-arch=" + target["arch"],
                "-I",
                root / "include",
                "-Xptxas=-v",
                source,
                "-o",
                cubin,
            ]
        )
        if re.search(
            r"\bC75(?:09|10)\b|\b[1-9]\d* bytes (?:stack frame|spill)", log
        ) or not re.search(r"0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads", log):
            raise RuntimeError(f"jacquard: unsafe or missing ptxas resource report\n{log}")
        return Artifact(spec, device, cubin.read_bytes(), layout)
