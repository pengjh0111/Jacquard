"""Lower complete suffixes from the actual installed compiler's snapshot 07."""

import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jacquard as jq
from compare.workloads import SPECS
from jacquard import driver
from jqbench.engines import routed

pkg = driver.package_dir()


def lower(path: Path, text: str, *, workers: bool = False) -> None:
    path.mkdir()
    source = path / "input.mlir"
    source.write_text(text)
    driver._run(
        [
            str(pkg / "bin/jq-opt"),
            str(source),
            *([] if workers else ["--jq-tile-to-warp"]),
            "--jq-warp-workers",
            "--jq-warp-to-sched=trace=true" if workers else "--jq-warp-to-sched",
            f"--jq-emit-cuda=out-dir={path}",
            "-o",
            str(path / "plan.mlir"),
        ]
    )
    manifest = json.loads((path / "manifest.json").read_text())
    log = driver._assemble(
        path, manifest["target"]["nvcc_arch"], ["-DJQ_KERNEL_TRACE"] if workers else []
    )
    if re.search(r"\bC75(?:07|08|09|10)\b", log):
        raise driver.CompileError(log)
    driver._resources(manifest, log)
    (path / "manifest.json").write_text(json.dumps(manifest))
    (path / "ptxas.log").write_text(log)


def snapshot(path: Path, w: str, mode: str, *, workers: bool = False) -> Path:
    spec = jq.MoESpec.from_json(SPECS[w])
    normal = path / "normal"
    path.mkdir()
    schedule = dict(compile=dict(kernel=dict(warpgroups=3))) if workers else None
    jq.compile(routed(spec, mode), out_dir=str(normal), schedule=schedule, trace=workers)
    key = driver.calibration_key(json.loads((normal / "device.json").read_text()))
    base = path / "snapshots"
    base.mkdir()
    driver._run(
        list(
            map(
                str,
                [
                    pkg / "bin/jq-compile",
                    normal / "input.mlir",
                    "--target",
                    pkg / "targets/sm90a.yaml",
                    "--device",
                    normal / "device.json",
                    "--policy",
                    normal / "policy.yaml",
                    "--ops",
                    pkg / "data/ops.json",
                    "--calibration",
                    pkg / "data/calibration" / (key + ".json"),
                    "--probes",
                    normal / "probes.json",
                    *(["--trace", "--schedule", normal / "overrides.json"] if workers else []),
                    "--dump-ir",
                    "--out-dir",
                    base,
                ],
            )
        )
    )
    for name in ("schedule.json", "kernel.cu", "runtime.bin"):
        if (normal / name).read_bytes() != (base / name).read_bytes():
            raise ValueError(f"snapshot replay changed {name}")
    return base


def compile_case(path: Path, w: str, mode: str) -> None:
    normal = path / "normal"
    spec = jq.MoESpec.from_json(SPECS[w])
    base = snapshot(path, w, mode)
    src = next((base / "ir").glob("07-*.mlir")).read_text()
    i = spec.intermediate
    variants = {}
    for parts in (1, 2):
        ranges = [v for j in range(parts) for v in (j * i // parts, (j + 1) * i // parts)]
        s, n = re.subn(
            r"(goal expert_rows \{band_channels = \d+ : i64)\}",
            lambda m, ranges=ranges: m[1]
            + ", read_ranges = array<i64: "
            + ", ".join(map(str, ranges))
            + ">}",
            src,
        )
        if n != 1:
            raise ValueError(f"hidden dependency count {n}")
        variants[f"cut{parts}"] = s
    shifted, n = re.subn(
        rf"(grouped, (?:read|exclusive), 1, )0(, {i}, 16>)", lambda m: m[1] + "64" + m[2], s
    )
    if n != 2:
        raise ValueError(f"shifted view count {n}")
    variants["shifted"] = shifted
    padded, n = re.subn(
        rf"(grouped, (?:read|exclusive), 1, 64, ){i}(, 16>)",
        lambda m: m[1] + str(i + 64) + m[2],
        shifted,
    )
    if n != 2:
        raise ValueError(f"padded view count {n}")
    variants["padded"] = padded
    # Move the first complete TMA panel to the unused end of each row.
    segmented, n = re.subn(
        r"(tileview.contract [^\n]*?experts routed [^\n]*?\{)",
        lambda m: m[1] + f"hidden_segments = array<i64: 64, {i}, {i}, 0>, ",
        padded,
    )
    if n != 2:
        raise ValueError(f"segmented view count {n}")
    variants["segmented"] = segmented
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(lower, path / name, text) for name, text in variants.items()]
        for job in jobs:
            job.result()
    for name in ("runtime.bin", "schedule.json"):
        if any((path / v / name).read_bytes() != (normal / name).read_bytes() for v in variants):
            raise ValueError(f"unexpected provider or table difference in {name}")
    for variant in variants:
        directory = path / variant
        files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}
        (directory / "hashes.json").write_text(json.dumps(files))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for w in ("W1", "W5"):
        for mode in ("external", "internal"):
            print(w, mode, flush=True)
            compile_case(out / f"{w}-{mode}", w, mode)
