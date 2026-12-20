"""Change only permutation eligibility, keeping every chain shape and cost fixed."""

import json
import os
from pathlib import Path
from statistics import median

import torch
from compare.run import Dataset
from jqbench import env, trace
from jqbench.timing import time_calls
from measure import bindings, build, load


def main():
    env.require_idle(0)
    stamp = env.stamp()
    if stamp["dirty"]:
        raise RuntimeError("expected a clean production checkout")
    ds = Dataset("W1", Path(os.environ["JQ_CACHE"]), 919)
    output = Path(os.environ["JQ_RESULTS"]) / "E2" / "packing.jsonl"
    with output.open("w") as out, torch.cuda.stream(torch.cuda.Stream()):
        for route in ("natural", "zipf:1.2"):
            jobs = [ds.job(b, route)[0] for b in (64, 1024)]
            regular = build(
                ds, route == "natural", 1, False, max(j["layers"] for j in jobs)
            )
            traced = build(ds, route == "natural", 1, True, 1)
            schedule = regular.runtime_schedule()
            for job in jobs:
                data = load(job["data"])
                calls, _, _ = bindings(regular, data, job["layers"])
                diag, _, _ = bindings(traced, data, 1)
                for case in ("table", "stream", "stream", "table"):
                    patch = regular.artifact.schedule["runtime"]
                    if case == "stream":
                        for entry in patch["tables"]["strategy"]:
                            if entry["kind"] == "permute":
                                entry["kind"] = "stream"
                    regular.set_runtime_schedule(patch)
                    traced.set_runtime_schedule(patch)
                    result = time_calls(calls * 2, raw=True)
                    diag[0]()
                    summary = trace.summarize(
                        traced.read_trace(), traced.artifact.manifest
                    )
                    print(
                        json.dumps(
                            dict(
                                stamp=stamp,
                                route=route,
                                b=len(data["x"]),
                                case=case,
                                default=schedule["tables"]["strategy"],
                                table=patch["tables"]["strategy"],
                                samples=result["samples_us"],
                                median_us=median(result["samples_us"]),
                                transfers=len(summary["transfers"]),
                                tail=summary["tail_fraction"],
                                packed=sum(
                                    s["items"]["permute"] for s in summary["by_sm"]
                                ),
                            )
                        ),
                        file=out,
                        flush=True,
                    )
                    print(route, len(data["x"]), case, flush=True)
            del calls, diag, regular, traced


if __name__ == "__main__":
    main()
