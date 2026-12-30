"""Hold compiled images fixed across detector revisions and locate first-reuse WAR reports."""

import argparse
import hashlib
import lzma
import re
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from archive import serial, strict, write_once
from barriers.check import inspect
from evidence import digest, require

# The collector uses an extracted tool only after the caller has verified the
# NVIDIA component archives. These are diagnostic binaries, not dependencies.
TOOLS = ("2025.1.0.0", "2025.2.1.0", "2025.3.1.0", "2026.4.0.0")
PROGRAMS = (
    "queue",
    "page_pool",
    "fragment",
    "dispatch",
    "expert",
    "expert_lanes",
    "page_reuse",
    "page_reuse_lanes",
    "first",
    "last",
    "lanes",
)
HEADER = "jq/l2/mma/fragment.cuh"
BARRIER = "reports/m5.3.1/experiments/barriers/queue.cu"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def change(text: str, old: str, new: str) -> str:
    require(text.count(old) == 1, "retirement injection " + old)
    return text.replace(old, new)


def variant(root: Path, name: str) -> dict:
    short = name in ("first", "last", "lanes")
    source = "page_reuse" if short else name.removesuffix("_lanes")
    path = BARRIER if name == "queue" else "tests/lib/test_" + source + ".cu"
    test = (root / path).read_text()
    header = (root / "lib" / HEADER).read_text()
    if short:
        test = change(test, "pages = 257", "pages = 3")
    if name.endswith("lanes") or name == "last":
        op = "l0::mbar_arrive_count<2 / Groups>"
        replacement = op
        if name == "last":
            replacement = "if (threadIdx.x % warpSize == warpSize - 1)\n      " + op
        elif source == "page_reuse":
            test = change(
                test, "pool.init();", "pool.template init<jq::warpSize + 1, 2 * threadsPerGroup>();"
            )
        else:
            test = change(test, "emptyArrivals = 8", "emptyArrivals = 2 * jq::threadsPerGroup")
        header = change(header, "if (!(threadIdx.x % warpSize))\n      " + op, replacement)
    return {HEADER: header, "probe.cu": test}


def build(folder: Path) -> list:
    return [
        "nvcc",
        "-O3",
        "-std=c++20",
        "-lineinfo",
        "--generate-code=arch=compute_90a,code=[sm_90a]",
        "--expt-relaxed-constexpr",
        "-I" + str(folder),
        "-Itests/lib",
        "-Ilib",
        "-Ithird_party/cutlass/include",
        str(folder / "probe.cu"),
        "-lcuda",
        "-o",
        str(folder / "test"),
    ]


def probes(version: str) -> Iterator[tuple]:
    for name in ("page_pool", "fragment", "expert", "page_reuse"):
        yield name, "sync", ["synccheck", "--num-cuda-barriers", "1024"], []
    for arg in ("0", "1"):
        yield "queue", "fifo" + arg, ["racecheck"], [arg]
    for name in ("dispatch", "expert", "page_reuse", "page_reuse_lanes", "expert_lanes"):
        yield name, "race", ["racecheck"], []
    yield "page_reuse", "single", ["racecheck", "--launch-count", "1"], []
    if version == TOOLS[-1]:
        # Depth two, no preissue. Launches 3 and 9 have one refill and the
        # rotating last reader is warp zero. Record every conflicting byte.
        for name in ("first", "last", "lanes"):
            for group, skip in ((1, 3), (2, 9)):
                yield (
                    name,
                    "refill" + str(group),
                    [
                        "racecheck",
                        "--launch-skip",
                        str(skip),
                        "--launch-count",
                        "1",
                        "--racecheck-report",
                        "hazard",
                        "--print-limit",
                        "4096",
                    ],
                    [],
                )


def action(tool: str, directory: Path, probe: tuple) -> list:
    name, _, args, suffix = probe
    return [tool, "--error-exitcode", "1", "--tool", *args, str(directory / name / "test"), *suffix]


def conflicts(log: str, total: int, groups: int) -> dict:
    """Check the physical WAR endpoints against the fixture's independent row formula."""
    starts = re.split(r"========= Error: Potential WAR hazard detected at __shared__ ", log)
    require(len(starts) == total + 1, "incomplete page hazards")
    addresses = {}
    for item in starts[1:]:
        addr = int(item.split()[0], 16)
        read = re.search(r"Read Thread \((\d+),0,0\).*probe.cu:\d+", item)
        write = re.search(r"Write Thread \((\d+),0,0\).*cp_async.cuh:\d+", item)
        require(read and write and "refill" in item and addr not in addresses, "refill endpoints")
        addresses[addr] = (int(read[1]), int(write[1]))
    if not addresses:
        return dict(bytes=0)
    # Allocation starts on at least 128-byte alignment. A complete first
    # stripe includes a conflict in the first 128-byte row of the slot.
    base = min(addresses) & ~127
    lanes = Counter()
    for addr, (reader, writer) in addresses.items():
        row, col = divmod(addr - base, 128)
        chunk = (col // 16) ^ row
        lane = (chunk * 8 + col % 16 // 2) % 32
        producer = (groups * 4 + 1) * 32 + (row * 8 + chunk) % 32
        require(row < 8 and reader == lane and writer == producer, "refill address")
        lanes[lane] += 1
    return dict(bytes=len(addresses), lanes=[lanes[i] for i in range(32)])


def verify(record: dict, root: Path, revision: str) -> dict:
    stamp = record["stamp"]
    require(
        stamp["commit"] == revision
        and stamp["dirty"] is False
        and stamp["uuid"]
        and not stamp["gpu"]["other_processes"]
        and stamp["command"]
        and stamp["collector"] == sha(Path(__file__).read_bytes()),
        "retirement source",
    )
    images = record["images"]
    require(
        set(images) == set(PROGRAMS) and set(record["tools"]) == set(TOOLS), "retirement matrix"
    )
    require(
        len({r["sha256"] for r in record["tools"].values()}) == len(TOOLS),
        "duplicate detector binary",
    )
    directory = Path(record["directory"])
    for name in PROGRAMS:
        image = images[name]
        files = variant(root, name)
        require(
            image["sources"] == {k: sha(v.encode()) for k, v in files.items()}
            and image["command"] == build(directory / name)
            and digest(image["sha256"])
            and image["plain"]["command"]
            == [image["command"][-1]] + (["0"] if name == "queue" else [])
            and image["plain"]["exit"] == 0
            and (name != "queue" or image["plain"]["output"].strip() == "queue payload verified"),
            "retirement build " + name,
        )
    for a, b in (
        ("first", "last"),
        ("first", "lanes"),
        ("expert", "expert_lanes"),
        ("page_reuse", "page_reuse_lanes"),
    ):
        require(images[a]["sha256"] != images[b]["sha256"], "unchanged retirement image")
    report = {}
    for version in TOOLS:
        tool = record["tools"][version]
        require(
            "Version " + version + " " in tool["version"] and digest(tool["sha256"]),
            "sanitizer version",
        )
        rows = {}
        for case, row in zip(probes(version), tool["runs"], strict=True):
            name, key, args, _ = case
            label = name + "-" + key
            require(
                row["command"] == action(tool["path"], directory, case)
                and row["binary"] == images[name]["sha256"]
                and "No kernels" not in row["output"]
                and "overflow of tracked" not in row["output"],
                "retirement action " + label,
            )
            counts = inspect(row, name + "-" + args[0])
            rows[label] = dict(errors=counts[0], warnings=counts[1])
            if key.startswith("refill"):
                rows[label]["conflicts"] = conflicts(row["output"], sum(counts), int(key[-1]))
        report[version] = rows
    return report


def failures(report: dict) -> list:
    return [
        (version, label)
        for version, rows in report.items()
        for label, result in rows.items()
        if label.partition("-")[0] in {"dispatch", "expert", "fragment", "page_pool", "page_reuse"}
        and (result["errors"] or result["warnings"])
    ]


def run(command: list) -> dict:
    result = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300
    )
    return dict(command=command, exit=result.returncode, output=result.stdout)


def collect(out: Path, tools: list) -> None:
    import torch
    from jqbench import env

    root = Path.cwd()
    require(
        out.is_absolute() and not out.exists() and not out.resolve().is_relative_to(root),
        "new external retirement output",
    )
    env.require_idle(0)
    stamp = env.stamp() | dict(
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        collector=sha(Path(__file__).read_bytes()),
        compiler=subprocess.check_output(["nvcc", "--version"], text=True),
    )
    require(stamp["dirty"] is False, "dirty retirement checkout")
    images = {}
    versions = {}
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for name in PROGRAMS:
            folder = directory / name
            files = variant(root, name)
            for relative, text in files.items():
                dest = folder / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                write_once(dest, text.encode())
            command = build(folder)
            subprocess.run(command, check=True, timeout=180)
            plain = run([command[-1]] + (["0"] if name == "queue" else []))
            require(plain["exit"] == 0, "ordinary run " + name)
            images[name] = dict(
                command=command,
                sources={k: sha(v.encode()) for k, v in files.items()},
                sha256=sha(Path(command[-1]).read_bytes()),
                plain=plain,
            )
        for version, tool in zip(TOOLS, tools, strict=True):
            description = subprocess.check_output([tool, "--version"], text=True)
            require("Version " + version + " " in description, "unexpected tool version")
            logs = []
            versions[version] = dict(
                path=tool, version=description, sha256=sha(Path(tool).read_bytes()), runs=logs
            )
            for case in probes(version):
                command = action(tool, directory, case)
                binary = sha((directory / case[0] / "test").read_bytes())
                result = run(command)
                logs.append(dict(binary=binary, **result))
                print(version, case[:2], result["exit"], result["output"].splitlines()[-1])
    doc = dict(stamp=stamp, directory=tmp, images=images, tools=versions)
    raw = serial(doc)
    data = lzma.compress(raw, preset=6)
    write_once(out, data)
    report = verify(strict(lzma.decompress(data)), root, stamp["commit"])
    print("Collected detector comparisons. Safety requires separate acceptance.")
    if failures(report):
        raise SystemExit("Native detector findings remain")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tools", nargs=len(TOOLS), required=True)
    opt = parser.parse_args()
    collect(opt.out, opt.tools)
