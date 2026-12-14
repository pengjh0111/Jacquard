"""Attribute optimized SASS to inline source frames and enclosing kernels."""

import argparse
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import jacquard as jq
import torch
from jqbench import env

PC = re.compile(r"\s*/\*([0-9a-f]+)\*/")
FUNCTION = re.compile(r"(?:^\.text\.|Function : )(jq_moe_b\d+)")
SOURCE = re.compile(r'//## File "([^"]+)", line (\d+)')
RESOURCES = re.compile(
    r"Function properties for (\w+)\s+(\d+) bytes stack frame, (\d+) bytes spill stores, "
    r"(\d+) bytes spill loads\s+ptxas info\s+: Used (\d+) registers"
)


def disassemble(cubin: Path, *command: str):
    with subprocess.Popen([*command, str(cubin)], stdout=subprocess.PIPE, text=True) as process:
        yield from process.stdout
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, process.args)


def locations(cubin: Path, source: list[str]) -> dict:
    """Use the outermost jq-lib operation on an instruction's inline stack."""
    locations = {}
    owner = "interpreter"
    width = ""
    new_stack = True
    for line in disassemble(cubin, "nvdisasm", "-gi", "-c"):
        if name := FUNCTION.search(line):
            kernel = name[1]
            owner, width = "interpreter", ""
        elif loc := SOURCE.search(line):
            if new_stack:
                owner, width, new_stack = "interpreter", "", False
            if "/jq/l2/" in loc[1] or (owner == "interpreter" and "/jq/l1/" in loc[1]):
                owner = Path(loc[1]).stem
            if loc[1].endswith("/kernel.cu") and 0 < int(loc[2]) <= len(source):
                text = source[int(loc[2]) - 1]
                if call := re.search(r"(?:execute|gather)<(\d+)>", text):
                    width = "_n" + call[1]
        elif pc := PC.match(line):
            new_stack = True
            locations[kernel, int(pc[1], 16)] = owner + width
    return locations


def inventory(cubin: Path) -> dict:
    sources = locations(cubin, cubin.with_suffix(".cu").read_text().splitlines())
    lives = {}
    for line in disassemble(cubin, "nvdisasm", "-lrm", "count", "-c"):
        if name := FUNCTION.search(line):
            kernel = name[1]
        if pc := PC.match(line):
            count = re.search(r"//\s*\|\s*(\d+)", line)
            if count:
                lives[kernel, int(pc[1], 16)] = int(count[1])

    handlers = defaultdict(lambda: defaultdict(Counter))
    for line in disassemble(cubin, "cuobjdump", "-sass"):
        if name := FUNCTION.search(line):
            kernel = name[1]
        elif pc := PC.match(line):
            addr = kernel, int(pc[1], 16)
            record = handlers[kernel][sources.get(addr, "unattributed")]
            record["bytes"] += 16
            record["peak_live"] = max(record["peak_live"], lives.get(addr, 0))
            record["local_loads"] += int("LDL" in line)
            record["local_stores"] += int("STL" in line)
    return handlers


def measure(path: Path, device: int) -> list[dict]:
    spec = jq.MoESpec.from_json(path)
    artifact = jq.compile(spec, device=device)
    log = (artifact.dir / "ptxas.log").read_text()
    resources = {m[0]: list(map(int, m[1:])) for m in RESOURCES.findall(log)}
    code = inventory(artifact.dir / "kernel.cubin")
    rows = []
    for config in artifact.manifest["kernels"]:
        name = config["name"]
        stack, stores, loads, regs = resources[name]
        rows.append(
            dict(
                spec=path.stem,
                name=name,
                bucket=config["bucket"],
                stack=stack,
                spill_stores=stores,
                spill_loads=loads,
                registers=regs,
                diagnostics=re.findall(r"C75(?:09|10)", log),
                estimated_bytes=config["estimated_bytes"],
                bytes=sum(h["bytes"] for h in code[name].values()),
                handlers=code[name],
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    env.require_idle(args.device)
    result = {"stamp": env.stamp(), "rows": []}
    for path in sorted(Path("specs").glob("*.json")):
        result["rows"].extend(measure(path, args.device))
    args.out.write_text(json.dumps(result, indent=2) + "\n")
