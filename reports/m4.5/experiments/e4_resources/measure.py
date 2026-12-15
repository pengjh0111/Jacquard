"""Audit entry resources and local-memory instructions on one clean revision."""

import argparse
import json
import os
import re
import runpy
from collections import Counter
from pathlib import Path

import jacquard as jq
import torch
from jqbench import env

audit = runpy.run_path("reports/m3/experiments/e4_code/measure.py")


def locals_by_frame(cubin: Path) -> dict:
    result = {}
    frames = []
    reset = True
    for line in audit["disassemble"](cubin, "nvdisasm", "-gi", "-c"):
        if name := audit["FUNCTION"].search(line):
            counts = Counter()
            result[name[1]] = counts
        if location := audit["SOURCE"].search(line):
            if reset:
                frames = []
                reset = False
            frames.append(Path(location[1]).name)
        if audit["PC"].match(line):
            reset = True
            if re.search(r"\b(?:LDL|STL)\b", line):
                counts[
                    next((name for name in reversed(frames) if name.endswith(".cuh")), "kernel.cu")
                ] += 1
    return result


def measure(path: Path, device: int, regs: int | None) -> list[dict]:
    spec = jq.MoESpec.from_json(path)
    policy = {"warps.producer_regs": regs} if regs else {}
    artifact = jq.compile(spec, device=device, policy_overrides=policy)
    cubin = artifact.dir / "kernel.cubin"
    log = (artifact.dir / "ptxas.log").read_text()
    usage = {m[0]: list(map(int, m[1:])) for m in audit["RESOURCES"].findall(log)}
    code = audit["inventory"](cubin)
    frames = locals_by_frame(cubin)
    rows = []
    for cfg in artifact.manifest["kernels"]:
        name = cfg["name"]
        stack, stores, loads, regs_used = usage[name]
        rows.append(
            dict(
                spec=path.stem,
                bucket=cfg["bucket"],
                name=name,
                stack=stack,
                spill_stores=stores,
                spill_loads=loads,
                registers=regs_used,
                variants=cfg["variants"],
                smem=cfg["smem_bytes"],
                local_frames=frames[name],
                bytes=sum(x["bytes"] for x in code[name].values()),
                handlers=code[name],
                diagnostics=re.findall(r"C75(?:09|10)", log),
            )
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--producer", type=int)
    args = p.parse_args()
    device = int(os.getenv("JQ_BENCH_DEVICE", "0"))
    torch.cuda.set_device(device)
    env.require_idle(device)
    meta = env.stamp()
    if meta["dirty"]:
        p.error("resource inventory requires a clean tree")
    result = dict(stamp=meta, producer=args.producer, rows=[])
    for path in sorted(Path("specs").glob("*.json")):
        result["rows"].extend(measure(path, device, args.producer))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
