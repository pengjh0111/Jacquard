"""Graph trials with independent timing, plan, trace and observation launches."""

import gzip
import json
import os
from functools import partial
from pathlib import Path

import numpy as np
import torch
from checks import assert_close_to_reference
from collect import (
    ABLATE,
    ROOT,
    ROUTES,
    Dataset,
    abba,
    bindings,
    clock,
    env,
    setup,
    summary,
    tensor,
    time_calls,
)
from compare.run import clocks
from jacquard import reference


def admit(e, data, raw, ds, state):
    x = data["x"]
    if "ids" in data:
        ids, weights = data["ids"], data["weights"]
        out = raw[0] if isinstance(raw, tuple) else raw
    else:
        out, ids, weights = raw
        r = ds.spec.routing
        table = e.artifact.schedule["compile"]["route"]
        route = next(r for r in table if r["end"] >= len(x)) if isinstance(table, list) else table
        valid, scores = reference.router_validity(
            ids,
            weights,
            x,
            state["jq_w_router"],
            r.logits_dtype,
            r.renorm,
            splits=route["splits"],
        )
        assert valid.all() and scores.all(), ("router", int((~valid).sum()), int((~scores).sum()))
    ref = reference.moe_experts(
        x, ids, weights, state["jq_w13"], state["jq_w2"], state.get("jq_ws13"), state.get("jq_ws2")
    )
    assert_close_to_reference(out, ref, ds.spec.dtype)
    return out.clone(), float((out.float() - ref.float()).abs().max())


def measure(ds, mode, stamp):
    layout = os.environ.get("JQ_LAYOUT", "L0")
    routes = ROUTES[:1] if mode == "internal" else ROUTES[1:]
    jobs = {}
    for route in routes:
        for b in ABLATE:
            if ds.key in ("W2", "W4") and (
                route not in ("natural", "hot:8") or b not in (1, 64, 1024)
            ):
                continue
            dst = ROOT / "data" / f"{ds.key}-{route}-{b}.json"
            if not dst.exists():
                jobs[route, b] = (dst, *ds.job(b, route))
    if not jobs:
        return
    count = max(job["layers"] for _, job, _ in jobs.values())
    p = setup(ds, mode, layout, "prod", count)
    t = setup(ds, mode, layout, "time", 1)
    tr = setup(ds, mode, layout, "trace", 1)
    k = p.artifact.manifest["kernels"][0]
    for (route, b), (dst, job, traffic) in jobs.items():
        data = tensor(job["data"])
        calls, log, args = bindings(p, data, job["layers"])
        errs = []
        for i, call in enumerate(calls):
            output, err = admit(p, data, call(), ds, tensor(ds.state(i)))
            errs.append(err)
            if i == 0:
                ref = output
        before = clocks()
        runs = abba(calls, calls)
        after = clocks()
        times = torch.empty((k["grid"], 9), dtype=torch.int64, device="cuda")
        observed = partial(p.observe, 0, timestamps=times, **args)
        traced = bindings(tr, data, 1)[0][0]
        timed, read = clock(t, args)
        cost = {
            name: time_calls([fn])["median"]
            for name, fn in (
                ("plain", calls[0]),
                ("timestamps", observed),
                ("plan", log),
                ("trace", traced),
                ("timing", timed),
            )
        }
        observed()
        prod = times.cpu().numpy()
        plan = p.dump_plan(b, args)
        assert torch.equal(plan.pop("output"), ref)
        with gzip.open(dst.with_suffix(".gz"), "wt", compresslevel=1) as f:
            json.dump(plan, f)
        y, ts, a = read()
        z = traced()
        for value in (y, z, calls[0]()):
            assert torch.equal(value[0] if isinstance(value, tuple) else value, ref)
        trace = tr.read_trace()
        np.save(dst.with_suffix(".npy"), trace)
        np.savez(dst.with_suffix(".npz"), t=ts, a=a, production=prod)
        origin = int(prod[:, 0].min())
        first = [int(v[v > 0].min()) - origin if v.any() else None for v in prod[:, :7].T]
        last = [int(v.max()) - origin for v in prod[:, 7:].T]
        row = dict(
            stamp=stamp,
            w=ds.key,
            route=route,
            b=b,
            layers=len(calls),
            traffic=traffic,
            before=before,
            after=after,
            errors=errs,
            runs=runs,
            overhead_us=cost,
            stamps_ns=first + last,
            resources=k["resources"],
            warps=k["threads"] // 32,
            leases=len(plan["leases"]),
            moves=len(plan["migrations"]),
            mode_changes=len(plan["mode_changes"]),
            trace=summary(trace, tr),
            events=len(a),
            case="default",
            n=layout,
        )
        dst.write_text(json.dumps(row, allow_nan=False))
        print(dst.name, runs[-1]["A"][1], runs[-1]["B"][1], flush=True)
        del timed, read


if __name__ == "__main__":
    env.require_idle(0)
    stamp = env.stamp()
    assert not stamp["dirty"]
    stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for w in ("W1", "W5", "W4", "W2"):
            for mode in ("internal", "external"):
                measure(Dataset(w, Path(os.environ["JQ_CACHE"]), 919), mode, stamp)
                torch.cuda.empty_cache()
