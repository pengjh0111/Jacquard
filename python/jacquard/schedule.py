"""Read and edit schedule files. The compiler owns field validation."""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


def schema() -> dict[str, Any]:
    from .driver import _run, package_dir

    return json.loads(_run([str(package_dir() / "bin" / "jq-compile"), "--print-schedule-schema"]))


def load(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def save(schedule: dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(schedule, indent=2, allow_nan=False) + "\n")


def override(base: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """Apply dotted paths to a copy, dropping derived layouts affected by edits."""
    result = deepcopy(base)
    for path, value in changes.items():
        keys = path.split(".")
        if keys[0] in ("compile", "runtime"):
            keys.insert(0, "all")
        if keys[0] == "all" and "buckets" in result:
            targets = list(result["buckets"].values())
            targets.append(result.setdefault("all", {}))
            keys = keys[1:]
        else:
            targets = [result]
        for target in targets:
            for name in keys[:-1]:
                target = target.setdefault(name, {})
            target[keys[-1]] = deepcopy(value)
    if changes:
        for bucket in result.get("buckets", {}).values():
            bucket.pop("derived", None)
    return result
