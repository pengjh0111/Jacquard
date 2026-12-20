"""Attribute the W1 opening using the unmodified c24225e device trace."""

import json
import sys
from pathlib import Path
from statistics import median

import jacquard as jq
import torch
from compare.workloads import SPECS
from jacquard.tools.trace import NAMES
from jqbench import engines, env


def observe(records, grid):
    def rows(kind):
        return records[records["kind"] == NAMES.index(kind)]

    def first(kind):
        return int(rows(kind)["t_begin"].min())

    start = first("x_ready")
    jobs = rows("route")
    last = jobs[jobs["t_end"].argmax()]
    end = int(last["t_end"])
    cta = jobs[jobs["sm"] == last["sm"]]
    assert len(rows("logits_done")) == grid
    assert len(jobs) == len(cta) * grid
    return {
        "origin": start,
        "first_route": first("route") - start,
        "critical_cta": int(last["sm"]),
        "critical_first": int(cta["t_begin"].min()) - start,
        "critical_jobs": len(cta),
        "last_route": end - start,
        "logits": first("logits_done") - start,
        "visible": first("counts_visible") - start,
        "bootstrap": first("bootstrap_done") - start,
        "first_weight": first("wload") - start,
        "critical_timeline": [
            [
                int(j["t_begin"]) - start,
                int(j["t_end"]) - start,
                int(j["dispatch_cycles"]),
                int(j["cycles"]),
            ]
            for j in sorted(cta, key=lambda item: item["t_begin"])
        ],
        "max_handler_cycles": max(int(j["cycles"]) - int(j["dispatch_cycles"]) for j in jobs),
    }


def collect():
    env.require_idle(0)
    info = env.stamp()
    if info["dirty"] or not info["commit"].startswith("c24225e"):
        raise RuntimeError("run with the clean M5 worktree")
    info["uuid"] = str(torch.cuda.get_device_properties(0).uuid)
    spec = jq.MoESpec.from_json(str(SPECS["W1"]))
    x, valid = engines.inputs(spec, 1)
    torch.cuda.synchronize()
    results = {}
    for form, splits in [(None, None), ("gemv", 1), ("mma", 1), ("gemv", 8), ("mma", 8)]:
        if form and results["default"]["route"] == dict(form=form, splits=splits):
            continue
        patch = {"compile": {"trace_records": 1024}}
        if form:
            patch["compile"]["route"] = dict(form=form, splits=splits)
        engine, stream = engines.jacquard(spec, "internal", {}, 1, True, schedule=patch)
        config = engine.artifact.schedule["compile"]
        grid = engine.artifact.manifest["kernels"][0]["grid"]
        name = "default" if not form else f"{form}-{splits}"
        samples = []
        with torch.cuda.stream(stream):
            for i in range(20):
                engine.forward(0, x, valid)
                if i >= 5:
                    samples.append(observe(engine.read_trace(), grid))
        results[name] = dict(route=config["route"], grid=grid, samples=samples)
        del engine
    return dict(stamp=info, cases=results)


def table(report):
    print(
        "| Form | Splits | Jobs per CTA | First route | Last route | Logits visible | Max handler cycles |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, case in report["cases"].items():

        def mid(field):
            return median(r[field] for r in case["samples"])

        route = case["route"]
        label = route["form"] + (" (default)" if name == "default" else "")
        print(
            f"| {label} | {route['splits']} | {mid('critical_jobs')} | "
            f"{mid('first_route') / 1000:.3f} | {mid('last_route') / 1000:.3f} | "
            f"{mid('logits') / 1000:.3f} | {mid('max_handler_cycles')} |"
        )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if len(sys.argv) == 2:
        path.write_text(json.dumps(collect(), indent=1) + "\n")
    table(json.loads(path.read_text()))
