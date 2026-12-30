#!/usr/bin/env python3
"""Check the Jacquard host, container, build and local FP8 checkpoints."""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MIB = 1 << 20


def output(*args: str) -> str:
    result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(args)} failed: {result.stderr or result.stdout}")
    return result.stdout.strip()


def check_gpus() -> tuple[list[str], str]:
    inventory = output(
        "nvidia-smi",
        "--query-gpu=index,name,compute_cap,driver_version,uuid",
        "--format=csv,noheader",
    )
    rows = list(csv.reader(inventory.splitlines(), skipinitialspace=True))
    if not rows or len({row[1] for row in rows}) != 1 or any(row[2] != "9.0" for row in rows):
        raise RuntimeError(f"expected identical compute capability 9.0 GPUs, got {inventory!r}")
    devices = Path("/proc/driver/nvidia/gpus")
    if devices.exists() and len(list(devices.iterdir())) != len(rows):
        raise RuntimeError(f"nvidia-smi sees {len(rows)} GPUs, expected all devices in {devices}")
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        # Resolve a shared host's allocation to UUIDs before CUDA initializes.
        by_id = {key: row for row in rows for key in (row[0], row[4])}
        selected = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        if any(key not in by_id for key in selected):
            raise ValueError(f"unknown GPU in CUDA_VISIBLE_DEVICES={selected}")
        rows = [by_id[key] for key in selected]
        uuids = [row[4] for row in rows]
        if len(set(uuids)) != len(rows):
            raise ValueError(f"duplicate GPU in CUDA_VISIBLE_DEVICES={selected}")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(uuids)
    if len(rows) < 2:
        raise ValueError(f"peer access requires at least two GPUs, got {len(rows)}")
    pids = output(
        "nvidia-smi",
        "-i",
        ",".join(row[0] for row in rows),
        "--query-compute-apps=pid",
        "--format=csv,noheader",
    )
    if pids:
        raise RuntimeError(f"active GPU compute PIDs: {pids}")
    labels = [f"GPU{row[0]}" for row in rows]
    return labels, f"{', '.join(labels)} {rows[0][1]}, driver {rows[0][3]}"


def check_links(devices: list[str]) -> None:
    lines = re.sub(r"\x1b\[[0-9;]*m", "", output("nvidia-smi", "topo", "-m")).splitlines()
    columns = lines[0].split()
    matrix = {}
    for line in lines[1:]:
        fields = line.split()
        if fields and fields[0] in devices:
            matrix[fields[0]] = dict(zip(columns, fields[1:], strict=False))
    for src in devices:
        for dst in devices:
            link = matrix.get(src, {}).get(dst, "missing")
            if src != dst and not link.startswith("NV"):
                raise RuntimeError(f"{src} to {dst}: expected NV*, got {link}")
    fabric = re.findall(
        r"(?m)^\s*Fabric\s*\n\s*State\s*:\s*([^\n]+)\n\s*Status\s*:\s*([^\n]+)",
        output("nvidia-smi", "-i", ",".join(d.removeprefix("GPU") for d in devices), "-q"),
    )
    if list(Path("/dev").glob("nvidia-nvswitch*")) or any(s != "N/A" for s, _ in fabric):
        if len(fabric) != len(devices) or any(f != ("Completed", "Success") for f in fabric):
            raise RuntimeError(f"expected Completed/Success on every GPU, got {fabric}")


def check_shm() -> str:
    stats = os.statvfs("/dev/shm")
    size = stats.f_blocks * stats.f_frsize
    if size <= 64 * MIB:
        raise RuntimeError(f"{size / MIB:g} MiB, use --ipc=host or increase --shm-size")
    return f"{size / MIB:g} MiB"


def check_tools() -> tuple[int, int]:
    release = re.search(r"release (\d+)\.(\d+)", output("nvcc", "--version"))
    if release is None:
        raise RuntimeError("cannot determine nvcc release")
    cuda = int(release[1]), int(release[2])
    if cuda < (12, 9):
        raise RuntimeError(f"nvcc {release[0]}, need >= 12.9")
    gcc = output("gcc", "-dumpfullversion")
    if int(gcc.split(".")[0]) < 13:
        raise RuntimeError(f"GCC {gcc}, need >= 13")
    # The toolkit's host_config.h checks the supported compiler range.
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "host.cu"
        source.write_text("#include <cuda_runtime.h>\n")
        output("nvcc", "-ccbin", "gcc", "-E", str(source), "-o", os.devnull)
    cmake = output("cmake", "--version").split()[2]
    if tuple(map(int, cmake.split(".")[:2])) < (3, 28):
        raise RuntimeError(f"CMake {cmake}, need >= 3.28")
    output("ninja", "--version")
    output("clang-format", "--version")
    return cuda


def check_torch(cuda: tuple[int, int], count: int) -> str:
    import torch

    if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6):
        raise RuntimeError(f"PyTorch {torch.__version__}, need >= 2.6")
    if not torch.version.cuda or int(torch.version.cuda.split(".")[0]) != cuda[0]:
        raise RuntimeError(f"PyTorch CUDA {torch.version.cuda}, nvcc {cuda[0]}.{cuda[1]}")
    if torch.cuda.device_count() != count:
        raise RuntimeError(
            f"PyTorch sees {torch.cuda.device_count()} GPUs, nvidia-smi sees {count}"
        )
    return f"{torch.__version__}, CUDA {torch.version.cuda}"


def check_rank(rank: int, count: int, url: str) -> None:
    import torch
    import torch.distributed as dist
    from torch.distributed import _symmetric_memory as symm

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", init_method=url, rank=rank, world_size=count, timeout=timedelta(minutes=2)
    )
    try:
        buf = symm.empty(MIB // 4, device=f"cuda:{rank}", dtype=torch.int32)
        window = symm.rendezvous(buf, dist.group.WORLD)
        buf.fill_(rank)
        torch.cuda.synchronize()
        dist.barrier()
        for peer in range(count):
            data = window.get_buffer(peer, buf.shape, buf.dtype)
            if not data.eq(peer).all().item():
                raise RuntimeError(f"rank {rank} read incorrect data from rank {peer}")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def check_memory(count: int) -> None:
    import torch.multiprocessing as mp

    with TemporaryDirectory() as tmp:
        url = (Path(tmp) / "store").as_uri()
        try:
            mp.spawn(check_rank, args=(count, url), nprocs=count)
        except mp.ProcessRaisedException as exc:
            if "pidfd_getfd" in str(exc) and "Operation not permitted" in str(exc):
                raise RuntimeError(
                    "pidfd_getfd: Operation not permitted, use --cap-add=SYS_PTRACE"
                ) from exc
            raise


def check_llvm() -> None:
    status = output("git", "submodule", "status", "--recursive")
    if not status or re.search(r"(?m)^[-+U]", status):
        raise RuntimeError(f"expected initialized submodules at pinned revisions: {status}")
    config = ROOT / "third_party/install/llvm/lib/cmake/mlir/MLIRConfig.cmake"
    if not config.is_file():
        raise FileNotFoundError(f"{config} missing, run scripts/build_llvm.sh")


def check_build() -> None:
    subprocess.run(["scripts/build.sh"], check=True, cwd=ROOT)
    subprocess.run(
        [
            "ctest",
            "--test-dir",
            "build/tests/lib",
            "-R",
            "test_mma_step",
            "--no-tests=error",
            "--output-on-failure",
        ],
        check=True,
        cwd=ROOT,
    )


def check_model(repo: str, variable: str, model_type: str, *, weights: bool) -> Path:
    if variable in os.environ:
        root = Path(os.environ[variable]).expanduser()
    else:
        home = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
        cache = Path(os.environ.get("HF_HUB_CACHE", home / "hub"))
        model = cache / ("models--" + repo.replace("/", "--"))
        ref = model / "refs/main"
        if not ref.is_file():
            raise FileNotFoundError(f"{repo} missing from {cache}, set {variable}")
        root = model / "snapshots" / ref.read_text().strip()
    config = json.loads((root / "config.json").read_text())
    if config.get("model_type") != model_type:
        raise ValueError(
            f"{root}/config.json expected {model_type}, got {config.get('model_type')}"
        )
    index = root / "model.safetensors.index.json"
    files: dict[str, set[str]] = {}
    if weights or index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
        for key, shard in mapping.items():
            if not weights or key.startswith("model.layers.0."):
                files.setdefault(shard, set()).add(key)
    else:
        files = {path.name: set() for path in root.glob("*.safetensors")}
    if not files:
        raise FileNotFoundError(f"{repo} has no matching safetensors in {root}")
    for name, expected in files.items():
        path = root / name
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 0 < size <= min(path.stat().st_size - 8, 100_000_000):
                raise ValueError(f"{path} invalid safetensors header size {size}")
            header = json.loads(f.read(size))
        header.pop("__metadata__", None)
        if not header:
            raise ValueError(f"{path} empty safetensors header")
        missing = expected - header.keys()
        if missing:
            raise ValueError(f"{path} missing indexed tensor {min(missing)}")
        if weights:
            end = max(t["data_offsets"][1] for t in header.values())
            if path.stat().st_size != 8 + size + end:
                raise ValueError(f"{path} incomplete safetensors shard")
    return root


def main() -> int:
    def report(name: str, detail: object = "") -> None:
        print(f"PASS {name} {detail}".rstrip(), flush=True)

    try:
        item = "GPU"
        devices, summary = check_gpus()
        report(item, summary)
        item = "NVLink and fabric"
        check_links(devices)
        report(item)
        item = "/dev/shm"
        report(item, check_shm())
        item = "Build tools"
        cuda = check_tools()
        report(item, f"nvcc {cuda[0]}.{cuda[1]}")
        item = "PyTorch"
        report(item, check_torch(cuda, len(devices)))
        item = "Symmetric memory"
        check_memory(len(devices))
        report(item, "1 MiB per GPU")
        item = "Submodules and LLVM"
        check_llvm()
        report(item)
        item = "Build and test_mma_step"
        check_build()
        report(item)
        item = "Qwen/Qwen3-30B-A3B-FP8"
        report(item, check_model(item, "JQ_QWEN3_30B_A3B_PATH", "qwen3_moe", weights=True))
        item = "zai-org/GLM-4.5-Air-FP8"
        report(item, check_model(item, "JQ_GLM_4_5_AIR_PATH", "glm4_moe", weights=False))
    except Exception as exc:
        print(f"FAIL {item} {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    if sys.version_info < (3, 10):  # noqa: UP036 - check before installing the project
        sys.exit(f"FAIL Python {sys.version}, need >= 3.10")
    sys.exit(main())
