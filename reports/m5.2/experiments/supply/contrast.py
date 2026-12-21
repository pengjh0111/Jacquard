"""Cross supply, eligibility and activation policy without changing the entry."""

import gzip
import json
import os
from pathlib import Path
from statistics import median

import numpy as np
import torch
from collect import ABLATE, ROOT, ROUTES, Dataset, bindings, env, setup, tensor, time_calls
from compare.run import clocks
from measure_core import admit
from roles import capture


def settings(e):
    c = e.artifact.schedule["compile"]
    assert c["kernel"]["warpgroups"] == 3 and c["fragments"]["capacity"] == 2
    assert c["modes"][1]["executors"] == ["warp", "mma", "mma"]
    assert e.runtime_schedule()["phi"] == 0

    def config(mode="stream", fixed=False, feed="self", borrow=False, activation="auto"):
        masks = [208] * 4 + [32] * 8 if fixed else [255] * 12
        return dict(
            ablation=dict(
                mode=mode, borrow=borrow, capability_masks=masks, strategy=activation, migrate=True
            ),
            tables=dict(feed=[feed] * len(c["variants"])),
        )

    return dict(
        auto=config("auto", borrow=True),
        compute=config("compute", borrow=True),
        stream=config(borrow=True),
        ready=config(),
        fixed=config(fixed=True),
        delegated=config(feed="delegate"),
        fixed_delegated=config(fixed=True, feed="delegate"),
        gather=config("auto", borrow=True, activation="stream"),
    )


def run(ds, mode, stamp):
    routes = ROUTES[:1] if mode == "internal" else ROUTES[1:]
    tests = [
        (route, b, ds.job(b, route)[0])
        for b in ABLATE
        for route in routes
        if ds.key != "W4" or (route in ("natural", "hot:8") and b in (1, 64, 1024))
    ]
    prod = setup(ds, mode, "L2", "prod", max(job["layers"] for _, _, job in tests))
    trace = setup(ds, mode, "L2", "trace", 1)
    cases = settings(prod)
    assert prod.artifact.schedule["runtime"] == trace.artifact.schedule["runtime"]
    for i, (route, b, job) in enumerate(tests):
        file = ROOT / "supply" / f"{ds.key}-{route}-{b}.json"
        if file.exists():
            continue
        data = tensor(job["data"])
        calls, _, args = bindings(prod, data, job["layers"])
        tr = bindings(trace, data, 1)[0]
        captures = {}
        for name, config in cases.items():
            prod.set_runtime_schedule(config)
            trace.set_runtime_schedule(config)
            raw = calls[0]()
            y = raw[0] if mode == "internal" else raw
            if name == "auto":
                ref, error = admit(prod, data, raw, ds, tensor(ds.state(0)))
            assert torch.equal(y, ref), (ds.key, mode, b, route, name)
            # Reuse role accounting without overriding the masks or supply table.
            z = capture(trace, tr, ("1" if config["ablation"]["borrow"] else "0") + "1", ref)
            plan = prod.dump_plan(b, args)
            z["changes"] = len(plan["mode_changes"])
            z["moves"] = len(plan["migrations"])
            z["initial"] = plan.get("initial_mode")
            assert all(
                lease["issues"] == 1 and lease["end_ns"] >= lease["issue_ns"]
                for lease in plan["leases"]
            )
            captures[name] = z
        order = list(cases)
        order = order[i % len(order) :] + order[: i % len(order)]
        trials = []
        for _ in range(2):
            sample = {name: [] for name in cases}
            start = clocks()
            for name in order + order[::-1]:
                prod.set_runtime_schedule(cases[name])
                sample[name].append(time_calls(calls * 2, raw=True)["samples_us"])
            times = {
                name: dict(
                    us=np.percentile(a + b, [10, 50, 90]).tolist(),
                    drift=abs(median(a) / median(b) - 1),
                    arms=[median(a), median(b)],
                )
                for name, (a, b) in sample.items()
            }
            trials.append(dict(before=start, after=clocks(), times=times))
            if max(t["drift"] for t in times.values()) <= 0.03:
                break
        file.write_text(
            json.dumps(
                dict(
                    stamp=stamp,
                    w=ds.key,
                    mode=mode,
                    route=route,
                    b=b,
                    settings=cases,
                    schedule=prod.artifact.schedule,
                    layers=job["layers"],
                    traces=captures,
                    error=error,
                    runs=trials,
                ),
                allow_nan=False,
            )
        )
        print(file.name, [round(t["us"][1], 2) for t in times.values()])


env.require_idle(0)
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
(ROOT / "supply").mkdir(exist_ok=True)
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for w in ("W1", "W5", "W4"):
        for mode in ("external", "internal"):
            run(Dataset(w, Path(os.environ["JQ_CACHE"]), 919), mode, stamp)
            torch.cuda.empty_cache()
with gzip.open(ROOT / "supply.jsonl.gz", "wt") as f:
    for file in sorted((ROOT / "supply").glob("*.json")):
        print(file.read_text(), file=f)
