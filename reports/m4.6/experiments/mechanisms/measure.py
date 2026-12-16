"""E1 runtime contrasts and E2 device predictions with fixed resources."""

import argparse
import json
from pathlib import Path

import jacquard as jq
from jqbench import bandwidth, engines, env
from schedules.sweep import ROUTES, Trial


def variants(config: dict, key: str):
    compile_fields = config["compile"]
    runtime = config["runtime"]
    derived = config["derived"]
    base = {"all": {"compile": compile_fields, "runtime": runtime}}
    yield "cost", base["all"]
    zero = [0] * len(derived["static_load"])
    changes = {"zero_load": {"runtime.partition.static_load": zero}}
    owners = derived["static_owners"]
    count = compile_fields["static"]["workers"]
    for name in ("packed", "lpt", "explicit"):
        override = {"compile.static.placement": name}
        if name == "explicit":
            override["compile.static.explicit"] = [count - 1 - w for w in owners]
        changes[name] = override
    if key == "W1":
        changes.update(
            {
                "equal_pages": {"runtime.partition.rule": "equal_pages"},
                "merged": {"runtime.order": "merged"},
                "count_desc": {"runtime.expert_order": "count_desc"},
                "temporal": {"runtime.traversal": "temporal"},
                "fit": {"runtime.blocks": "fit"},
                "cache": {
                    "runtime.cache.w13.weight": "normal",
                    "runtime.cache.w2.weight": "normal",
                },
                **{
                    f"cut_{channel}": {f"runtime.snap.{channel}": 0}
                    for channel in ("cta", "cluster", "global")
                },
            }
        )
        for p in (0, 0.05, 0.1, 0.2):
            for ahead in (0, 1):
                if not (p or ahead):
                    continue
                changes[f"phi{p}_ahead{ahead}"] = {
                    "runtime.claims.phi": {"w13": p, "w2": p},
                    "runtime.claims.lookahead": ahead,
                }
    for label, patch in changes.items():
        yield label, jq.schedule.override(base, patch)["all"]


def run(key: str, b: int, dist: str, rate: float, file):
    trial = Trial(key, b, dist, rate)
    # Full local receive slot, streaming activation, independently claimable workers.
    kernel = dict(pair=1, page_k=64, depth=2, widths=[n for n in (8, 16, 32, 64) if n <= max(b, 8)])
    cfg = {
        "compile": {"kernel": kernel, "cuts": {"receive_slots": 1}, "claims": {"enabled": True}},
        "runtime": {"partition": {"rule": "cost"}},
    }
    normal, _ = trial.engine(cfg, False)
    resolved = normal.artifact.schedule["buckets"][str(b)]
    resolved["runtime"] = normal.runtime_schedule(b)
    del normal
    for label, candidate in variants(resolved, key):
        point = dict(key=key, b=b, dist=dist, case=label)
        try:
            point.update(
                trial.evaluate(candidate, detail=label in ("cost", "equal_pages", "phi0.1_ahead1"))
            )
        except (jq.SpecError, jq.CompileError) as exc:
            point.update(error=str(exc)[:700])
        print(json.dumps(point, allow_nan=False), file=file, flush=True)
        print(key, b, dist, label, point.get("error", "ok"), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workloads", nargs="+", default=["W1", "W5"])
    parser.add_argument("--buckets", type=int, nargs="+", default=[1, 16, 64, 256, 1024])
    args = parser.parse_args()
    env.require_idle(0)
    stamp = env.stamp()
    if stamp["dirty"]:
        parser.error("clean checkout required")
    args.out.mkdir(exist_ok=True, parents=True)
    rate = bandwidth.measure(0)
    for key in args.workloads:
        for b in args.buckets:
            with (args.out / f"{key}_b{b}.jsonl").open("w") as file:
                print(json.dumps(dict(stamp=stamp)), file=file)
                for dist in ROUTES:
                    run(key, b, dist, rate, file)
            engines._compile.cache_clear()


if __name__ == "__main__":
    main()
