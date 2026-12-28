"""Mutate real Warp modes after TileToWarp, then run the full compiler suffix."""

import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from typed.lower import lower, pkg, snapshot


def permissions(source: str, group: int, count: int) -> str:
    def restrict(mode: re.Match) -> str:
        groups = mode[2].split("], [")
        if len(groups) != count:
            raise ValueError("wrong number of groups")
        out = []
        for i, members in enumerate(groups):
            alt, n = re.subn(r"@combine\d+, ", "", members)
            if n != 1:
                raise ValueError("expected one combine permission per group")
            out.append(members if group == i else alt)
        return mode[1] + "], [".join(out) + "]]"

    result, n = re.subn(r"(warp.mode .*? allowed \[\[)(.*?)\]\]", restrict, source)
    if n < 1 or result == source:
        raise ValueError("missing mode intervention")
    return result


def build(root: Path, w: str, mode: str) -> None:
    path = root / w
    base = snapshot(path, w, mode, workers=True)
    source = next((base / "ir").glob("08-*.mlir")).read_text()
    cfg = json.loads((base / "schedule.json").read_text())["compile"]
    groups = cfg["kernel"]["warpgroups"]
    variants = {}
    for provider in ("self", "delegate"):
        text, n = re.subn(r"#warp<supply (?:self|delegate)>", f"#warp<supply {provider}>", source)
        if n != len(cfg["variants"]):
            raise ValueError("supply domain")
        variants[provider] = text
    for g in (0, 1):
        variants[f"group{g}"] = permissions(variants["self"], g, groups)
    invalid = permissions(variants["self"], -1, groups)
    proc = subprocess.run(
        [pkg / "bin/jq-opt", "--jq-warp-workers", "--jq-warp-to-sched", "-o", "/dev/null"],
        input=invalid,
        text=True,
        capture_output=True,
    )
    if proc.returncode != 1 or "no capable executor" not in proc.stderr:
        raise ValueError(proc.stderr[:280])
    (path / "rejection.txt").write_text(proc.stderr.splitlines()[0])
    rows = variants["self"].replace("@chain0", "@opaque").splitlines()
    i, j = [i for i, line in enumerate(rows) if "tileview.buffer " in line][:2]
    rows[i], rows[j] = rows[j], rows[i]
    variants["rename"] = "\n".join(rows)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [
            pool.submit(lower, path / name, text, workers=True) for name, text in variants.items()
        ]
        for job in jobs:
            job.result()
    for file in ("kernel.cu", "runtime.bin", "schedule.json"):
        if (path / "self" / file).read_bytes() != (path / "rename" / file).read_bytes():
            raise ValueError(f"renaming changed {file}")


if __name__ == "__main__":
    for workload, boundary in (("W1", "external"), ("W5", "internal")):
        build(Path(sys.argv[1]), workload, boundary)
