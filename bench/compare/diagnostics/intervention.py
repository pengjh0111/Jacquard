"""Resolve changed runtime words against the immutable measured queue binary."""

import json
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

from jacquard import driver


@lru_cache(maxsize=32)
def resolve(base: Path, runtime: str) -> driver.Artifact:
    scratch = tempfile.TemporaryDirectory(prefix="runtime-only-")
    folder = Path(scratch.name)
    schedule = folder / "schedule.json"
    shutil.copyfile(base / "schedule.json", schedule)
    request = folder / "update.json"
    request.write_text(json.dumps({"runtime": json.loads(runtime)}, allow_nan=False))
    driver._run(
        [
            str(driver.package_dir() / "bin" / "jq-compile"),
            "--runtime-only",
            "--out-dir",
            str(folder),
            "--schedule",
            str(request),
        ]
    )
    before = json.loads((base / "schedule.json").read_text())
    after = json.loads(schedule.read_text())
    if before["compile"] != after["compile"] or before["compile"]["dispatch"] != "queue":
        raise ValueError("intervention must preserve a queue template")
    for name in (
        "kernel.cu",
        "kernel.cubin",
        "ptxas.log",
        "input.mlir",
        "probes.json",
        "device.json",
        "policy.yaml",
        "manifest.json",
    ):
        shutil.copyfile(base / name, folder / name)
    manifest = json.loads((folder / "manifest.json").read_text())
    if (folder / "runtime.bin").stat().st_size != manifest["runtime_bytes"]:
        raise ValueError("runtime-only intervention changed device table size")
    return driver.Artifact(folder, manifest, scratch)
