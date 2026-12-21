"""Prepare the production entry once per device configuration and layer spec."""

import fcntl
import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path

import torch

from .driver import Artifact, CompileError, compile, package_dir
from .spec import MoESpec, calibration_key, query_device

_log = logging.getLogger(__name__)


def _digest(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.stat().st_size.to_bytes(8, "little"))
        with path.open("rb") as f:
            while chunk := f.read(1 << 20):
                digest.update(chunk)
    return digest.hexdigest()


def prepare(
    spec: MoESpec,
    device: int = 0,
    *,
    cache: Path | None = None,
    schedule: dict | None = None,
    read_only: bool = False,
) -> Artifact:
    """Prepare or load an exact-match artifact. Use one Engine per concurrent domain."""
    pkg = package_dir()
    root = (
        cache
        or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "jacquard" / "layers"
    )
    info = query_device(device)
    profile = pkg / "data" / "calibration" / (calibration_key(info) + ".json")
    if not profile.is_file():
        raise CompileError(f"prepare: missing {profile}, run jq-calibrate on the target device")
    inputs = [
        pkg / "bin" / "jq-compile",
        pkg / "data" / "ops.json",
        pkg / "data" / "policy.yaml",
        profile,
        *sorted((pkg / "targets").glob("*.yaml")),
        *sorted((pkg / "include" / "jq").rglob("*.cuh")),
        *sorted((pkg / "include" / "jq").rglob("*.h")),
        *sorted(pkg.glob("_C*.so")),
        *sorted(Path(__file__).parent.glob("*.py")),
        *sorted((Path(__file__).parent / "frontend").glob("*.py")),
    ]
    key = dict(
        spec=json.loads(spec.to_json()),
        device=info,
        toolchain=_digest(inputs),
        schedule=schedule,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
    )
    tag = hashlib.sha256(json.dumps(key, sort_keys=True, allow_nan=False).encode()).hexdigest()
    dest = root / tag

    def files(directory: Path) -> list[Path]:
        return [
            directory / name
            for name in ("manifest.json", "schedule.json", "runtime.bin", "kernel.cubin")
        ]

    def load() -> Artifact:
        if _digest(files(dest)) != (dest / "integrity").read_text():
            raise CompileError(f"prepare: corrupt artifact {dest}, remove it and prepare again")
        _log.info("Jacquard artifact hit %s", dest)
        return Artifact(dest, json.loads((dest / "manifest.json").read_text()))

    if dest.exists():
        return load()
    if read_only:
        raise CompileError(
            f"prepare: no exact match at {dest} for spec, schedule, "
            "device, calibration and installed compiler. Run prepare before worker startup"
        )
    root.mkdir(parents=True, exist_ok=True)
    with (root / (tag + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            return load()
        _log.info("Jacquard compiling %s for %s", dest, info["name"])
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            source = Path(tmp) / "entry"
            artifact = compile(spec, device=device, schedule=schedule, out_dir=str(source))
            (source / "integrity").write_text(_digest(files(source)))
            source.rename(dest)
            return Artifact(dest, artifact.manifest)
