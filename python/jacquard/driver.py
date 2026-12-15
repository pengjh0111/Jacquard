"""Compile a captured MoE layer to a device-specific CUDA artifact."""

import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib.metadata import distribution
from pathlib import Path
from typing import Any

import yaml
from torch.export import ExportedProgram

from .frontend import JqMoEBlock, export
from .frontend.importer import to_graph_ir
from .spec import MoESpec, SpecError, calibration_key, load_policy, query_device


class CompileError(RuntimeError):
    """The compiler or CUDA assembler failed."""


@dataclass(frozen=True)
class Artifact:
    dir: Path
    manifest: dict[str, Any]
    _temporary: tempfile.TemporaryDirectory[str] | None = field(default=None, repr=False)

    @property
    def schedule(self) -> dict[str, Any]:
        return json.loads((self.dir / "schedule.json").read_text())


def package_dir() -> Path:
    return Path(distribution("jacquard").locate_file("jacquard"))


def _run(command: list[str]) -> str:
    try:
        process = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise CompileError(f"{command[0]}: {exc}") from exc
    if process.returncode:
        raise CompileError(
            f"{command[0]} exited with status {process.returncode}\n{process.stderr}"
        )

    if os.environ.get("JQ_DEBUG") == "1" and process.stderr:
        import sys

        sys.stderr.write(process.stderr)
    return process.stdout + process.stderr


def _resources(manifest: dict[str, Any], diagnostics: str) -> None:
    """Attach the assembler usage of each entry, keeping diagnostic builds measurable."""
    pattern = re.compile(
        r"Function properties for (\w+)\s+(\d+) bytes stack frame, (\d+) bytes spill stores, "
        r"(\d+) bytes spill loads\s+ptxas info\s+: Used (\d+) registers"
    )
    keys = ("stack_bytes", "spill_store_bytes", "spill_load_bytes", "registers")
    rows = {
        name: dict(zip(keys, map(int, values), strict=True))
        for name, *values in pattern.findall(diagnostics)
    }
    for kernel in manifest["kernels"]:
        name = kernel["name"]
        if name not in rows:
            raise CompileError(f"jacquard compile missing ptxas resource record for {name}")
        kernel["resources"] = rows[name]


def compile(
    block: JqMoEBlock | MoESpec | ExportedProgram,
    *,
    target: str = "sm90a",
    buckets: Sequence[int] | None = None,
    device: int = 0,
    policy_overrides: dict[str, Any] | None = None,
    schedule: str | Path | dict[str, Any] | None = None,
    chooser: str = "rule",
    calibration: str | None = None,
    debug: bool = False,
    trace: bool = False,
    out_dir: str | None = None,
) -> Artifact:
    if isinstance(block, ExportedProgram):
        if buckets is None:
            raise SpecError("compile ExportedProgram requires explicit token buckets")
        program = block
    else:
        if buckets is not None:
            raise SpecError("compile takes buckets from the MoESpec for a JqMoEBlock or MoESpec")
        if isinstance(block, MoESpec):
            block = JqMoEBlock.meta(block)
        buckets = block.spec.buckets
        program = export(block)
    ir = to_graph_ir(program, buckets)
    pkg = package_dir()
    target_path = pkg / "targets" / f"{target}.yaml"
    if Path(target).name != target or not target_path.is_file():
        raise CompileError(f"jacquard compile target {target!r} is unavailable")
    temporary = None if out_dir is not None else tempfile.TemporaryDirectory(prefix="jacquard-")
    directory = Path(out_dir if temporary is None else temporary.name).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "input.mlir").write_text(ir)
    info = query_device(device, target=target_path)
    (directory / "device.json").write_text(json.dumps(info))
    key = calibration_key(info)
    costs = (
        Path(calibration)
        if calibration is not None
        else pkg / "data" / "calibration" / f"{key}.json"
    )
    if not costs.is_file():
        raise CompileError(
            f"jacquard compile missing calibration {costs}. Run "
            f"PYTHONPATH=bench python -m jqcalibrate --device {device} "
            f"--groups stream,sync,step,dispatch --out calibration/{key}.json"
        )
    tuning = load_policy(pkg / "data" / "policy.yaml", policy_overrides)
    (directory / "policy.yaml").write_text(yaml.safe_dump(tuning))
    dev_options = ["--chooser", chooser]
    if schedule is not None:
        if isinstance(schedule, dict):
            override_file = directory / "overrides.json"
            override_file.write_text(json.dumps(schedule, allow_nan=False))
        else:
            override_file = Path(schedule)
        dev_options.extend(["--schedule", str(override_file)])
    nvcc_options = []
    if debug:
        dev_options.append("--debug")
        nvcc_options.append("-DJQ_KERNEL_DEBUG")
    if trace:
        dev_options.append("--trace")
        nvcc_options.append("-DJQ_KERNEL_TRACE")
    log = _run(
        [
            str(pkg / "bin" / "jq-compile"),
            str(directory / "input.mlir"),
            "--target",
            str(target_path),
            "--device",
            str(directory / "device.json"),
            "--policy",
            str(directory / "policy.yaml"),
            "--calibration",
            str(costs),
            "--ops",
            str(pkg / "data" / "ops.json"),
            "--out-dir",
            str(directory),
            *dev_options,
        ]
    )
    (directory / "compiler.log").write_text(log)
    manifest = json.loads((directory / "manifest.json").read_text())
    cuda = os.environ.get("CUDA_HOME")
    nvcc = str(Path(cuda) / "bin" / "nvcc") if cuda else shutil.which("nvcc")
    if nvcc is None:
        raise CompileError("jacquard compile could not find nvcc on PATH")
    diagnostics = _run(
        [
            nvcc,
            "-Xptxas=-v",
            "-std=c++20",
            "-O3",
            f"-arch={manifest['target']['nvcc_arch']}",
            "-cubin",
            "--expt-relaxed-constexpr",
            "-lineinfo",
            f"-I{pkg / 'include'}",
            *nvcc_options,
            "-o",
            str(directory / "kernel.cubin"),
            str(directory / "kernel.cu"),
        ]
    )
    if re.search(r"\bC75(?:09|10)\b", diagnostics):
        raise CompileError(f"jacquard compile unsafe WGMMA code generation\n{diagnostics}")
    (directory / "ptxas.log").write_text(diagnostics)
    _resources(manifest, diagnostics)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return Artifact(directory, manifest, temporary)
