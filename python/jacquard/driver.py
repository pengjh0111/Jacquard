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
    device: int
    cubin: bytes
    layout: dict


def _run(args: list) -> str:
    result = subprocess.run(args, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed\n{result.stdout}{result.stderr}")
    return result.stdout + result.stderr


def compile(
    spec: MoESpec | str,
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
    target = yaml.safe_load(desc.read_text())
    for field, expected, actual in (
        ("compute_capability", target["compute_capability"], [major, minor]),
        ("memory.smem", target["memory"]["smem"], smem),
        ("registers.per_block", target["registers"]["per_block"], regs),
    ):
        if expected != actual:
            raise ValueError(f"{desc}: {field}={expected}, device {device} has {actual}")
    with TemporaryDirectory(prefix="jacquard-") as tmp:
        layer = Path(tmp) / "layer.mlir"
        source = layer.with_suffix(".cu")
        cubin = layer.with_suffix(".cubin")
        graph = import_layer(spec) if isinstance(spec, MoESpec) else spec
        match = re.search(r"jq\.ranks\s*=\s*(\d+)", graph)
        if not match:
            raise ValueError("dynamic_graph: expected jq.ranks")
        if "jq.names" not in graph:
            signature = graph.split("attributes", 1)[0]
            names = re.findall(r"%([a-zA-Z0-9_]+)\s*:", signature)
            graph = re.sub(
                r"attributes\s*\{",
                "attributes {jq.names = " + json.dumps(names) + ", ",
                graph,
                count=1,
            )
        layer.write_text(graph)
        args = [
            root / "bin/jq-compile",
            layer,
            "--gpu",
            desc,
            "--sms",
            str(sms),
            "--ranks",
            match[1],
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
        cuda = os.environ.get("CUDA_HOME")
        # A precise division is a call, and every live accumulator would be saved around it. A leaf
        # op that needs exact rounding asks for it.
        log = _run(
            [
                Path(cuda) / "bin/nvcc" if cuda else "nvcc",
                "--cubin",
                "-std=c++20",
                "--expt-relaxed-constexpr",
                "-O3",
                "-prec-div=false",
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
        return Artifact(device, cubin.read_bytes(), layout)
