"""Compile a captured MoE layer to a device-specific CUDA artifact."""

import hashlib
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


def _toolchain(arch: str, options: list[str]) -> list[str]:
    pkg = package_dir()
    cuda = os.environ.get("CUDA_HOME")
    nvcc = str(Path(cuda) / "bin" / "nvcc") if cuda else shutil.which("nvcc")
    if nvcc is None:
        raise CompileError("jacquard compile could not find nvcc on PATH")
    return [
        nvcc,
        "-Xptxas=-v",
        "-std=c++20",
        "-O3",
        f"-arch={arch}",
        "-cubin",
        "--expt-relaxed-constexpr",
        "-lineinfo",
        f"-I{(pkg / 'include').resolve()}",
        *options,
    ]


def _assemble(directory: Path, arch: str, options: list[str]) -> str:
    return _run(
        [
            *_toolchain(arch, options),
            "-o",
            str(directory / "kernel.cubin"),
            str(directory / "kernel.cu"),
        ]
    )


def probe_menu(target: dict, info: dict, options: list[str]) -> list[dict]:
    """Compile independent register regions and isolate ambiguous diagnostics."""
    from concurrent.futures import ThreadPoolExecutor

    regs = target["regs"]["realloc"]
    quantum = regs["step"]
    budget = min(target["regs"]["file_per_sm"], info["regs_per_sm"])

    def limit(groups):
        return min(regs["max"], budget // (groups * 128) // quantum * quantum)

    axis = target["mma"]["n"]
    rows = []
    for groups in (2, 3, 4):
        launch = limit(groups)
        caps = {launch}
        if groups == 3:
            caps.update((launch - 2 * quantum, launch + quantum))
        for cap in sorted(caps):
            if cap < regs["min"] or cap > regs["max"]:
                continue
            base = dict(cap=cap, launch=launch, threads=groups * 128)
            for kind in ("control", "combine", "feed"):
                rows.append(dict(**base, kind=kind, share="none", token=False, n=axis["min"], s=1))
            if cap < launch:
                continue
            for token, s in [(False, 1), (False, 2), (True, 1)]:
                for n in range(axis["min"], axis["max"] + 1, axis["step"]):
                    if token and (n < 128 or n % 64) or not token and n > 64:
                        continue
                    for share in (
                        ("none", "weight", "activation")
                        if groups == 2 and not token and s == 1
                        else ("none",)
                    ):
                        rows.append(dict(**base, kind="chain", share=share, n=n, token=token, s=s))

    def compile_batch(batch):
        with tempfile.TemporaryDirectory(prefix="jq-region-") as tmp:
            directory = Path(tmp)
            menu = directory / "menu.json"
            menu.write_text(json.dumps(batch))
            source = _run([str(package_dir() / "bin" / "jq-compile"), "--probe-kernels", str(menu)])
            (directory / "kernel.cu").write_text(source)
            try:
                log = _assemble(directory, target["nvcc_arch"], options)
            except CompileError as error:
                if "C7602" not in str(error):
                    raise
                if len(batch) == 1:
                    return [dict(**batch[0], legal=False, codes=["C7602"])]
                mid = len(batch) // 2
                return compile_batch(batch[:mid]) + compile_batch(batch[mid:])
        codes = sorted(set(re.findall(r"\bC75(?:07|08|09|10|15)\b", log)))
        if codes and len(batch) > 1:
            mid = len(batch) // 2
            return compile_batch(batch[:mid]) + compile_batch(batch[mid:])
        entries = [dict(name=f"candidate_{i}") for i in range(len(batch))]
        _resources({"kernels": entries}, log)
        results = []
        for row, entry in zip(batch, entries, strict=True):
            usage = entry["resources"]
            fits = usage["registers"] <= max(row["launch"], row["cap"])
            legal = (
                fits
                and not codes
                and not any(
                    usage[key] for key in ("stack_bytes", "spill_store_bytes", "spill_load_bytes")
                )
            )
            results.append(dict(**row, **usage, codes=codes, legal=legal))
        return results

    # Group similar register demands so one unassemblable shape
    # cannot force repeated subdivision of unrelated batches.
    rows.sort(key=lambda row: (row["threads"], row["token"], row["s"], row["n"]))
    batches = [rows[i : i + 6] for i in range(0, len(rows), 6)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        return [entry for batch in pool.map(compile_batch, batches) for entry in batch]


def _probe_file(directory: Path, target: dict, info: dict, options: list[str]) -> Path:
    """Cache only isolated assembly results. Reassemble each emitted layer."""
    pkg = package_dir()
    args = _toolchain(target["nvcc_arch"], options)
    compiler = Path(args[0]).resolve()
    digest = hashlib.sha256()

    def add(data: bytes):
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)

    for tool in (compiler, compiler.with_name("ptxas")):
        add(_run([str(tool), "--version"]).encode())
    add(
        json.dumps(
            [
                target,
                info["regs_per_sm"],
                args,
                os.getenv("NVCC_PREPEND_FLAGS"),
                os.getenv("NVCC_APPEND_FLAGS"),
            ],
            sort_keys=True,
        ).encode()
    )
    add(Path(__file__).read_bytes())
    add((pkg / "bin" / "jq-compile").read_bytes())
    headers = pkg / "include"
    for path in sorted(headers.rglob("*")):
        if path.is_file():
            add(str(path.relative_to(headers)).encode())
            add(path.read_bytes())
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "jacquard" / "probes"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (digest.hexdigest() + ".json")
    if not path.exists():
        data = json.dumps(probe_menu(target, info, options), sort_keys=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=cache, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, path)
    artifact = directory / "probes.json"
    shutil.copyfile(path, artifact)
    return artifact


def compile(
    block: JqMoEBlock | MoESpec | ExportedProgram,
    *,
    target: str = "sm90a",
    buckets: Sequence[int] | None = None,
    device: int = 0,
    policy_overrides: dict[str, Any] | None = None,
    schedule: str | Path | dict[str, Any] | None = None,
    calibration: str | None = None,
    _sample_opening: bool = False,
    _probe_single_row: int = 0,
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
    tuning = load_policy(pkg / "data" / "policy.yaml", policy_overrides)
    (directory / "policy.yaml").write_text(yaml.safe_dump(tuning))
    dev_options: list[str] = ["--sample-opening"] if _sample_opening else []
    if _probe_single_row:
        dev_options.extend(["--probe-single-row", str(_probe_single_row), "--dump-ir"])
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
    probes = _probe_file(directory, yaml.safe_load(target_path.read_text()), info, nvcc_options)
    log = _run(
        [
            str(pkg / "bin" / "jq-compile"),
            "--probes",
            str(probes),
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
    diagnostics = _assemble(directory, manifest["target"]["nvcc_arch"], nvcc_options)
    if re.search(r"\bC75(?:07|08|09|10)\b", diagnostics):
        raise CompileError(f"jacquard compile unsafe WGMMA code generation\n{diagnostics}")
    (directory / "ptxas.log").write_text(diagnostics)
    _resources(manifest, diagnostics)
    if not (debug or trace):
        for kernel in manifest["kernels"]:
            usage = kernel["resources"]
            if "C7515" in diagnostics or any(
                usage[k] for k in ("stack_bytes", "spill_store_bytes", "spill_load_bytes")
            ):
                raise CompileError(
                    f"ptxas rejected production menu for {kernel['name']}\n{diagnostics}"
                )
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return Artifact(directory, manifest, temporary)
