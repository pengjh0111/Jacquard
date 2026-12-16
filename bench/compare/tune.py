"""Search BF16 fused-expert launch configurations with framework override_config."""

import argparse
import json
from itertools import product
from pathlib import Path

import torch
from jqbench import env, routing
from jqbench.timing import time_calls

from .baselines.frameworks import triton_ops
from .workloads import SPECS


def candidates():
    for m, n, k, group, warps, stages in product(
        (16, 32, 64, 128), (32, 64, 128), (32, 64, 128), (1, 8, 16, 32), (4, 8), (2, 3, 4)
    ):
        yield dict(
            BLOCK_SIZE_M=m,
            BLOCK_SIZE_N=n,
            BLOCK_SIZE_K=k,
            GROUP_SIZE_M=group,
            num_warps=warps,
            num_stages=stages,
        )


def tune(framework, key, out):
    from triton.runtime.errors import OutOfResources

    spec = json.loads(SPECS[key].read_text())
    h, i, e, k = spec["hidden"], spec["intermediate"], spec["num_experts"], spec["routing"]["top_k"]
    op, _, override, bundled, filename = triton_ops(framework)
    if bundled(e, i, None):
        return
    path = out / framework / filename(e, i, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(path.read_text()) if path.exists() else {}

    def tensor(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) / shape[-1] ** 0.5

    w13, w2 = tensor(e, 2 * i, h), tensor(e, h, i)
    for b in sorted(spec["buckets"] + [3, 24, 200, 700]):
        if str(b) in results:
            continue
        ids = routing.make_ids("uniform", b, e, k, 42).cuda()
        x = tensor(b, h)
        weights = torch.full((b, k), 1 / k, device="cuda")
        best = float("inf")
        for cfg in candidates():
            try:
                with override(cfg.copy()):

                    def call(x=x, ids=ids, weights=weights):
                        return op(x, ids, weights, w13, w2)

                    score = time_calls([call], warmup=2, reps=10)["median"]
            except OutOfResources:
                continue
            if score < best:
                best = score
                results[str(b)] = cfg
        if str(b) not in results:
            raise RuntimeError(f"No valid configuration for {key} at {b}")
        path.write_text(json.dumps(results, indent=2) + "\n")
        print(key, b, results[str(b)], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("framework", choices=["vllm", "sglang"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if env.git_state()["dirty"]:
        parser.error("tuning requires a clean worktree")
    env.require_idle(0)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.framework}_stamp.json").write_text(json.dumps(env.stamp(), indent=2) + "\n")
    torch.manual_seed(42)
    with torch.cuda.stream(torch.cuda.Stream()):
        for key in SPECS:
            tune(args.framework, key, args.out)


if __name__ == "__main__":
    main()
