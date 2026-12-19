"""Build the register probe with immediates derived from this device and target."""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import yaml
from jacquard.spec import query_device
from jqbench import env

ROOT = Path(__file__).resolve().parents[2]


def caps(device: dict, limits: dict) -> tuple[int, int, int]:
    # The CTA starts with equally sized allocations in whole register quanta.
    step = limits["step"]
    medium = device["regs_per_sm"] // (3 * 128 * step) * step
    delta = medium // (4 * step) * step
    low, high = medium - 2 * delta, medium + delta
    if not limits["min"] <= low < medium < high <= limits["max"]:
        raise ValueError(f"register caps {low, medium, high} incompatible with {limits}")
    return low, medium, high


def build(binary: Path, arch: str, registers: tuple[int, int, int]) -> dict:
    low, medium, high = registers
    command = [
        "nvcc",
        "--std=c++20",
        "-O3",
        "--expt-relaxed-constexpr",
        "-Xptxas=-v",
        f"--generate-code=arch={arch.replace('sm_', 'compute_')},code={arch}",
        f"-DJQ_LOW={low}",
        f"-DJQ_MEDIUM={medium}",
        f"-DJQ_HIGH={high}",
        "-Ilib",
        "-Ithird_party/cutlass/include",
        "bench/probe/p12_reconf.cu",
        "-lcuda",
        "-o",
        str(binary),
    ]
    log = subprocess.check_output(command, cwd=ROOT, stderr=subprocess.STDOUT, text=True)
    sass = subprocess.check_output(["cuobjdump", "-sass", binary], text=True)
    body = sass.split("Function : alternate", 1)[1].split("Function :", 1)[0]
    instructions = re.findall(r"USETMAXREG\.[^;]+;", body)
    changes = sorted(
        (direction, int(value, 16))
        for direction, value in re.findall(r"USETMAXREG\.(\w+).*?(0x[\da-fA-F]+)", body)
    )
    expected = sorted(
        [("DEALLOC", low), ("DEALLOC", medium), ("TRY_ALLOC", medium), ("TRY_ALLOC", high)]
    )
    match = re.search(
        r"Function properties for alternate\s+(\d+) bytes stack frame, "
        r"(\d+) bytes spill stores, (\d+) bytes spill loads\s+ptxas info\s+: Used (\d+) registers",
        log,
    )
    if not match or tuple(map(int, match.groups())) != (0, 0, 0, medium):
        raise RuntimeError(f"unsafe allocation for {registers}\n{log}")
    if re.search(r"\bC75(?:07|09|10)\b", log) or changes != expected:
        raise RuntimeError(f"invalid register transitions {changes}\n{log}")
    for width in (128, 256):
        if f"HGMMA.64x{width}x16.F32.BF16" not in body:
            raise RuntimeError(f"missing BF16 MMA width {width}")
    return {"ptxas": log.splitlines(), "transitions": instructions, "flags": command[1:-2]}


def measure(device: int, target_path: Path, pages: list[int], reps: int) -> dict:
    target = yaml.safe_load(target_path.read_text())
    props = query_device(device, target=target_path)
    registers = caps(props, target["regs"]["realloc"])
    with tempfile.TemporaryDirectory() as folder:
        binary = Path(folder) / "p12_reconf"
        result = build(binary, target["nvcc_arch"], registers)
        low, medium, high = registers
        result.update(modes=[[low, high, high], [medium] * 3], rows=[])
        for n in pages:
            output = subprocess.check_output(
                [str(binary), f"device={device}", f"pages={n}", f"reps={reps}"],
                text=True,
                timeout=60,
            )
            info, row = map(json.loads, output.splitlines())
            if row["status"] != "ok" or row["mismatches"]:
                raise RuntimeError(f"register switch failed for {n} pages: {row}")
            for key, values in row.items():
                if key.endswith("_ns") and len(values) != reps * row["rounds"] // 2:
                    raise RuntimeError(f"incomplete register sample series {key}")
            result.update(device=info)
            result["rows"].append(row)
    return result


def table(data: dict) -> str:
    lines = [
        "| Pages | Direction | Samples | Switch p10 / p50 / p90 (ns) | Drain p50 (ns) | Errors |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in data["rows"]:
        for key, direction in (("a_to_b_ns", "A → B"), ("b_to_a_ns", "B → A")):
            samples = row[key]
            stats = " / ".join(f"{x:g}" for x in np.percentile(samples, [10, 50, 90]))
            drain = np.median(row["drain_" + key])
            lines.append(
                f"| {row['pages']} | {direction} | {len(samples)} | {stats} | {drain:g} "
                f"| {row['mismatches']} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=ROOT / "targets/sm90a.yaml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=50)
    args = parser.parse_args()
    env.require_idle(0)
    stamp = env.stamp()
    if stamp["dirty"]:
        parser.error("probe requires a clean worktree")
    data = measure(0, args.target, [2, 8, 32], args.reps)
    data["stamp"] = stamp
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "reconf.json").write_text(json.dumps(data, allow_nan=False) + "\n")
    (args.out / "reconf.md").write_text(table(data))


if __name__ == "__main__":
    main()
