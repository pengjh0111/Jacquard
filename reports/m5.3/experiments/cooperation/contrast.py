"""Same-cubin feed and executor comparisons, with disjoint trace captures."""

import json
import os
from pathlib import Path

import torch
from collect import ROOT, Dataset, abba, bindings, env, setup, tensor
from compare.run import clocks
from jacquard.tools.plancheck import check
from measure_core import admit


def layout(artifact, feed, limited, mode):
    compile = artifact.schedule["compile"]
    executors = compile["modes"][1]["executors"]
    mask = [
        bits for e in executors for bits in [(208 if e == "warp" else 32) if limited else 255] * 4
    ]
    return dict(
        ablation=dict(mode=mode, migrate=False, borrow=False, capability_masks=mask),
        fragments=dict(scan_limit=1),
        tables=dict(feed=[feed] * len(compile["variants"])),
    )


def compare(ds, mode, stamp):
    cases = (
        [("natural", b) for b in [1, 16, 64, 1024]]
        if mode == "internal"
        else [(r, b) for r in ("uniform", "hot:8") for b in [16, 1024]]
    )
    jobs = {k: ds.job(k[1], k[0])[0] for k in cases}
    layers = max(j["layers"] for j in jobs.values())
    a, b = (setup(ds, mode, "L2", "prod", layers) for _ in range(2))
    t = setup(ds, mode, "L2", "trace", 1)
    assert a.runtime_schedule() == t.runtime_schedule()
    for (r, n), job in jobs.items():
        path = ROOT / f"{ds.key}-{r}-{n}.json"
        if path.exists():
            continue
        data = tensor(job["data"])
        A, _, args = bindings(a, data, job["layers"])
        B = bindings(b, data, job["layers"])[0]
        tr = bindings(t, data, 1)[0][0]
        output = {}
        configs = {
            name: layout(a.artifact, *cfg)
            for name, cfg in dict(
                self=("self", False, "compute"),
                delegate=("delegate", False, "compute"),
                stream=("delegate", False, "stream"),
                restricted=("delegate", True, "stream"),
            ).items()
        }
        original = None
        for name, patch in configs.items():
            t.set_runtime_schedule(patch)
            a.set_runtime_schedule(patch)
            raw = A[0]()
            y, error = admit(a, data, raw, ds, tensor(ds.state(0)))
            if original is None:
                original = y
            assert torch.equal(y, original)
            plan = a.dump_plan(n, args)
            check(plan)
            assert not plan["mode_changes"] and not plan["migrations"]
            z = tr()
            assert torch.equal(y, z[0] if mode == "internal" else z)
            events = t.read_trace()
            feed = events[events["kind"] == 4]
            chain = events[events["kind"] == 5]
            assert len(feed) == int(chain["delegated"].sum())
            assert (len(feed) > 0) == (name != "self")
            active = chain[chain["t_begin"].argsort()]
            hits = 0
            for sm in set(active["sm"]):
                c = active[active["sm"] == sm]
                f = feed[feed["sm"] == sm]
                for e in f:
                    hits += int(
                        (
                            (c["t_begin"] < e["t_end"])
                            & (c["t_end"] > e["t_begin"])
                            & (c["lease"] != e["lease"])
                        ).any()
                    )
            output[name] = dict(
                chains=len(chain),
                feeds=len(feed),
                distinct_lease_overlap=hits,
                executors=sorted(set(map(int, feed["warp"]))),
                chain_leaders=sorted(set(map(int, chain["warp"]))),
                error=error,
            )
        pairs = []
        for left, right in [("self", "delegate"), ("delegate", "stream"), ("stream", "restricted")]:
            a.set_runtime_schedule(configs[left])
            b.set_runtime_schedule(configs[right])
            for x, y in zip(A, B, strict=True):
                p, q = x(), y()
                assert torch.equal(p[0], q[0]) if mode == "internal" else torch.equal(p, q)
            before = clocks()
            runs = abba(A, B)
            pairs.append(dict(left=left, right=right, before=before, after=clocks(), runs=runs))
        path.write_text(
            json.dumps(
                dict(
                    stamp=stamp,
                    w=ds.key,
                    r=r,
                    b=n,
                    settings=configs,
                    roles=output,
                    pairs=pairs,
                    resources=a.artifact.manifest["kernels"],
                    schedule=a.artifact.schedule,
                    layers=job["layers"],
                )
            )
        )
        print(
            ds.key,
            r,
            n,
            [round(x["runs"][-1]["A"][1] / x["runs"][-1]["B"][1], 3) for x in pairs],
            flush=True,
        )


env.require_idle(0)
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for w in ["W1", "W4", "W5"]:
        ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
        for m in ["internal", "external"]:
            compare(ds, m, stamp)
            torch.cuda.empty_cache()
