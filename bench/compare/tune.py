"""Search BF16 fused-expert launch configurations with framework override_config."""

import argparse
import gzip
import json
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import median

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


def tune(framework, key, out, batches=None):
    from triton.runtime.errors import OutOfResources

    spec = json.loads(SPECS[key].read_text())
    h, i, e, k = spec["hidden"], spec["intermediate"], spec["num_experts"], spec["routing"]["top_k"]
    op, _, override, bundled, filename = triton_ops(framework)
    if not batches and bundled(e, i, None):
        return
    path = out / framework / filename(e, i, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    if batches and path.exists():
        raise FileExistsError(f"explicit tuning requires a fresh output file {path}")
    results = json.loads(path.read_text()) if path.exists() else {}

    def tensor(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) / shape[-1] ** 0.5

    w13, w2 = tensor(e, 2 * i, h), tensor(e, h, i)
    for b in sorted(batches or spec["buckets"] + [3, 24, 200, 700]):
        if str(b) in results:
            continue
        ids = routing.make_ids("uniform", b, e, k, 42).cuda()
        x = tensor(b, h)
        weights = torch.full((b, k), 1 / k, device="cuda")
        best = float("inf")
        records = []
        for cfg in candidates():
            try:
                with override(cfg.copy()):

                    def call(x=x, ids=ids, weights=weights):
                        return op(x, ids, weights, w13, w2)

                    sample = time_calls([call], warmup=2, reps=10, raw=True)
                    score = median(sample["samples_us"])
                    records.append(dict(config=cfg, events_ms=sample["events_ms"]))
            except OutOfResources as exc:
                records.append(dict(config=cfg, resource_error=str(exc)))
                continue
            if score < best:
                best = score
                results[str(b)] = cfg
        if str(b) not in results:
            raise RuntimeError(f"No valid configuration for {key} at {b}")
        if batches:
            from .observations import inputs

            trial = dict(
                **env.stamp(),
                framework=framework,
                version=version(framework),
                triton=version("triton"),
                key=key,
                b=b,
                seed=42,
                uuid=str(torch.cuda.get_device_properties(0).uuid),
                inputs=inputs(dict(x=x, ids=ids, weights=weights, w13=w13, w2=w2)),
                calls=1,
                warmup=2,
                repetitions=10,
                records=records,
                selected=results[str(b)],
                filename=path.name,
            )
            with gzip.open(out / f"{framework}-{key}-{b}.json.gz", "xt") as f:
                json.dump(trial, f, allow_nan=False)
        path.write_text(json.dumps(results, indent=2) + "\n")
        print(key, b, results[str(b)], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("framework", choices=["vllm", "sglang"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workload", choices=SPECS)
    parser.add_argument(
        "--batches", type=int, nargs="+", help="use a fresh directory for explicit points"
    )
    args = parser.parse_args()
    if args.batches and (
        args.out.exists()
        or not args.workload
        or len(args.batches) != len(set(args.batches))
        or min(args.batches) < 1
    ):
        parser.error(
            "explicit tuning needs one workload, unique positive lengths and a new directory"
        )
    if env.git_state()["dirty"]:
        parser.error("tuning requires a clean worktree")
    env.require_idle(0)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.framework}_stamp.json").write_text(json.dumps(env.stamp(), indent=2) + "\n")
    torch.manual_seed(42)
    with torch.cuda.stream(torch.cuda.Stream()):
        for key in [args.workload] if args.workload else SPECS:
            tune(args.framework, key, args.out, args.batches)


if __name__ == "__main__":
    main()
