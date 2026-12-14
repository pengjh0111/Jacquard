"""Compare a temporary L0 cache-hint overlay with the shipped gather instruction."""

import argparse
import re
import subprocess
import tempfile
from dataclasses import replace
from functools import partial
from pathlib import Path

import jacquard as jq
import torch
from jacquard.driver import package_dir
from jacquard.runtime import weights_from_block
from jqbench import engines, latency, timing


def hint(artifact: jq.Artifact, root: Path) -> jq.Artifact:
    include = package_dir() / "include"
    rel = Path("jq/l0/cp_async.cuh")
    header = (include / rel).read_text()
    original = "cp.async.cg.shared.global [%0], [%1], 16, %2;"
    hinted = "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
    if header.count(original) != 1 or header.count('"r"(srcBytes)') != 1:
        raise ValueError(f"{rel} changed, review activation hint experiment")
    (root / rel).parent.mkdir(parents=True)
    (root / rel).write_text(
        '#include "jq/l0/policy.cuh"\n'
        + header.replace(original, hinted).replace(
            '"r"(srcBytes)', '"r"(srcBytes), "l"(evict_last())'
        )
    )
    command = [
        "nvcc",
        "-Xptxas=-v",
        "-std=c++20",
        "-O3",
        f"-arch={artifact.manifest['target']['nvcc_arch']}",
        "-cubin",
        "--expt-relaxed-constexpr",
        "-lineinfo",
        f"-I{root}",
        f"-I{include}",
        "-o",
        str(root / "kernel.cubin"),
        str(artifact.dir / "kernel.cu"),
    ]
    log = subprocess.check_output(command, stderr=subprocess.STDOUT, text=True)
    if re.search(r"\bC75(?:09|10)\b", log):
        raise RuntimeError(log)
    return jq.Artifact(root, artifact.manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = latency.start(args.device)
    spec = replace(jq.MoESpec.from_json(Path("specs/qwen3_30b_a3b.json")), buckets=(1, 64, 1024))
    base = jq.compile(spec, device=args.device)
    with tempfile.TemporaryDirectory() as tmp:
        other = hint(base, Path(tmp))
        result["rows"] = []
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            pair = [jq.Engine(a, device=args.device, num_layers=2) for a in (base, other)]
            for i in range(2):
                block = jq.JqMoEBlock.random(spec, device="cuda", seed=i)
                for e in pair:
                    e.set_layer(i, weights_from_block(block, base.manifest))
            for b in spec.buckets:
                x, v = engines.inputs(spec, b)
                for j in (0, 1, 1, 0):
                    calls = [partial(pair[j].forward, i, x, v) for i in range(2)]
                    result["rows"].append(
                        dict(bucket=b, hinted=bool(j), latency_us=timing.time_calls(calls * 2))
                    )
    latency.write(args.out, result)


if __name__ == "__main__":
    main()
