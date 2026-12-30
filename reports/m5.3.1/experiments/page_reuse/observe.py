"""Exercise the full/empty handoff without the queue or WGMMA."""

import argparse
import hashlib
import lzma
import subprocess
import tempfile
from pathlib import Path

from archive import serial, strict, write_once
from barriers.check import inspect
from driver_stamp import check, origin
from evidence import digest, require

FIXTURE = "tests/lib/test_page_reuse.cu"
POOL = "jq/l1/page_pool.cuh"
GATHER = "jq/l2/mem/gather_rows.cuh"
VARIANTS = ("native", "single_init", "ordinary", "ordinary_single_init", "missing_reader")
TOOLS = ("plain", "memcheck", "initcheck", "synccheck", "racecheck")
FAILURE = "page reuse depth=2 groups=1 pre=0 pages=1 payload=0 early=1 phase=0"


def sources(base: Path) -> dict:
    code = (base / FIXTURE).read_text()
    pool = (base / "lib" / POOL).read_text()
    init = "unsigned i = threadIdx.x; i < Units; i += blockDim.x"
    require(pool.count(init) == code.count("pool.init();") == 1, "reuse injection site")
    gather = (base / "lib" / GATHER).read_text()
    call = "l0::cp_async_16_zfill("
    arrive = "l0::cp_async_arrive(barrier);"
    require(gather.count(call) == gather.count(arrive) == 1, "gather injection site")
    begin = gather.index(call)
    end = gather.index(";", begin) + 1
    ordinary = (
        gather[:begin]
        + """auto *out = slot + panel * N * swizzleSpanBytes + sw128_offset(n, chunk);
      *reinterpret_cast<uint4 *>(out) = valid ? *reinterpret_cast<const uint4 *>(src) : uint4{};"""
        + gather[end:].replace(arrive, "l0::mbar_arrive(barrier);")
    )
    serial_init = pool.replace(init, "unsigned i = 0; threadIdx.x == 0 && i < Units; ++i")
    return {
        "native": (code, pool, gather),
        "single_init": (code, serial_init, gather),
        "ordinary": (code, pool, ordinary),
        "ordinary_single_init": (code, serial_init, ordinary),
        "missing_reader": (
            code.replace(
                "pool.init();",
                "pool.template init<jq::warpSize + 1, 2 * warpsPerGroup - 2 / Groups>();",
            ),
            pool,
            gather,
        ),
    }


def fingerprints(base: Path) -> dict:
    return {
        name: [hashlib.sha256(v.encode()).hexdigest() for v in pair]
        for name, pair in sources(base).items()
    }


def build(directory: Path, variant: str) -> list:
    return [
        "nvcc",
        "-O3",
        "-std=c++20",
        "-lineinfo",
        "-arch=sm_90a",
        "--expt-relaxed-constexpr",
        "-Itests/lib",
        *(
            [f"-I{directory / ('overlay-' + variant)}"]
            if variant not in ("native", "missing_reader")
            else []
        ),
        "-Ilib",
        "-Ithird_party/cutlass/include",
        str(directory / "early.cu") if variant == "missing_reader" else FIXTURE,
        "-o",
        str(directory / variant),
    ]


def commands(path: str, variant: str):
    yield "plain", [path]
    if variant != "missing_reader":
        yield (
            "one-page-racecheck",
            [
                "compute-sanitizer",
                "--tool",
                "racecheck",
                "--launch-count",
                "1",
                "--error-exitcode",
                "1",
                path,
            ],
        )
        for tool in TOOLS[1:]:
            limits = ["--num-cuda-barriers", "128"] if tool == "synccheck" else []
            yield (
                tool,
                ["compute-sanitizer", "--tool", tool, *limits, "--error-exitcode", "1", path],
            )


def verify(data: dict, revision: str) -> dict:
    stamp = data["stamp"]
    check(stamp)
    require(
        stamp["commit"] == revision == stamp["driver"]
        and not stamp["dirty"]
        and stamp["uuid"]
        and not stamp["gpu"]["other_processes"]
        and data["tool"]
        and data["compiler"]
        and data["sources"] == fingerprints(Path(__file__).resolve().parents[4]),
        "page reuse source",
    )
    images = data["images"]
    require(
        set(images) == set(VARIANTS)
        and len({x["sha256"] for x in images.values()}) == len(VARIANTS),
        "reuse image set",
    )
    directory = Path(images["native"]["command"][-1]).parent
    report = {}
    for mode in VARIANTS:
        image = images[mode]
        require(
            digest(image["sha256"]) and image["command"] == build(directory, mode),
            "reuse build",
        )
        counts = {}
        for (tool, cmd), row in zip(
            commands(image["command"][-1], mode), image["runs"], strict=True
        ):
            require(row["command"] == cmd and type(row["exit"]) is int, "reuse action")
            if tool == "plain":
                negative = mode == "missing_reader"
                require(
                    row["exit"] == int(negative)
                    and row["output"].strip() == (FAILURE if negative else ""),
                    "early page credit" if negative else "reuse payload",
                )
            else:
                require("No kernels" not in row["output"], "reuse launch")
                counts[tool] = inspect(row, mode + "-" + tool)
        report[mode] = counts
    return report


def require_clean(report: dict) -> None:
    require(
        not any(any(n) for n in report["native"].values()), "native page reuse detector failures"
    )


def collect(out: Path) -> None:
    import torch
    from jqbench import env

    require(
        out.is_absolute() and not out.exists() and not out.resolve().is_relative_to(Path.cwd()),
        "page reuse output",
    )
    env.require_idle(0)
    stamp = (
        env.stamp() | origin(__file__) | dict(uuid=str(torch.cuda.get_device_properties(0).uuid))
    )
    check(stamp)
    require(
        not stamp["dirty"] and stamp["driver"] == stamp["commit"], "dirty or foreign reuse driver"
    )
    images = {}
    base = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        files = sources(base)
        (directory / "early.cu").write_text(files["missing_reader"][0])
        for mode in VARIANTS:
            if mode not in ("native", "missing_reader"):
                for index, header in enumerate((POOL, GATHER), start=1):
                    overlay = directory / ("overlay-" + mode) / header
                    overlay.parent.mkdir(parents=True, exist_ok=True)
                    overlay.write_text(files[mode][index])
            cmd = build(directory, mode)
            subprocess.run(cmd, check=True, timeout=120)
            runs = []
            for tool, action in commands(cmd[-1], mode):
                result = subprocess.run(
                    action, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120
                )
                runs.append(dict(command=action, exit=result.returncode, output=result.stdout))
                print(mode, tool, result.returncode)
            images[mode] = dict(
                command=cmd,
                sha256=hashlib.sha256(Path(cmd[-1]).read_bytes()).hexdigest(),
                runs=runs,
            )
    data = dict(
        stamp=stamp,
        images=images,
        sources=fingerprints(base),
        tool=subprocess.check_output(["compute-sanitizer", "--version"], text=True),
        compiler=subprocess.check_output(["nvcc", "--version"], text=True),
    )
    write_once(out, lzma.compress(serial(data)))
    report = verify(strict(lzma.decompress(out.read_bytes())), stamp["commit"])
    print(report)
    require_clean(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    collect(parser.parse_args().out)
