"""Paired graph trials and disjoint timing, plan and trace captures."""

import gc
import json
import os
import sys
import traceback
from functools import partial
from pathlib import Path
from statistics import median

import jacquard as jq
import numpy as np
import torch
from checks import assert_close_to_reference
from jacquard import reference
from jqbench import env
from jqbench.timing import time_calls
from measure import ABLATE, ROUTES, Dataset, bindings, pct
from measure import load as tensor

from build import ROOT, load, path


def setup(ds, mode, n, kind, layers):
    p = path(ds.key, mode, n, kind)
    if not (p / "OK").exists():
        raise FileNotFoundError(p)
    a = load(p)
    engine = jq.Engine(a, num_layers=layers)
    for i in range(layers):
        state = tensor(ds.state(i))
        engine.set_layer(i, {w["name"]: state[w["param"]] for w in a.manifest["weights"]})
        del state
    return engine


def admit(e, data, raw, ds, state):
    x = data["x"]
    if "ids" in data:
        ids, weights = data["ids"], data["weights"]
        out = raw[0] if isinstance(raw, tuple) else raw
    else:
        out, ids, weights = raw
        r = ds.spec.routing
        valid, scores = reference.router_validity(
            ids,
            weights,
            x,
            state["jq_w_router"],
            r.logits_dtype,
            r.renorm,
            splits=e.artifact.schedule["compile"]["route"]["splits"],
        )
        assert valid.all() and scores.all(), ("router", int((~valid).sum()), int((~scores).sum()))
    ref = reference.moe_experts(
        x, ids, weights, state["jq_w13"], state["jq_w2"], state.get("jq_ws13"), state.get("jq_ws2")
    )
    assert_close_to_reference(out, ref, ds.spec.dtype)
    return out.clone(), float((out.float() - ref.float()).abs().max())


def abba(A, B):
    result = []
    for _ in range(2):
        runs = [time_calls(x * 2, raw=True)["samples_us"] for x in [A, B, B, A]]
        delta = max(abs(median(runs[i]) / median(runs[3 - i]) - 1) for i in range(2))
        result.append(
            dict(
                A=pct(runs[0] + runs[3]),
                B=pct(runs[1] + runs[2]),
                drift=delta,
                rounds=list(map(median, runs)),
            )
        )
        if delta <= 0.03:
            break
    return result


def clock(e, args):
    k = e.artifact.manifest["kernels"][0]
    grid = k["grid"]
    stride = 65537
    count = grid * k["threads"] // 32
    buf = torch.empty(9 * grid + count * stride * 2, dtype=torch.int64, device="cuda")
    t = buf[: 9 * grid].view(grid, 9)
    call = partial(e.observe, 0, timestamps=t, **args)

    def read():
        r = call()
        a = buf[9 * grid :].view(count, stride, 2)
        lengths = a[:, 0, 1] & 0xFFFFFFFF
        assert lengths.max() < stride, ("timing overflow", int(lengths.max()))
        i = torch.arange(int(lengths.max()), device="cuda")
        wid, idx = torch.where(i[None, :] < lengths[:, None])
        rows = a[wid, idx + 1]
        data = torch.stack((wid, rows[:, 0], rows[:, 1] & 0xFFFFFFFF, rows[:, 1] >> 32), 1)
        return r, t.cpu().numpy(), data.cpu().numpy()

    return call, read


def configure(engine, changes):
    if not changes:
        return
    rt = engine.artifact.schedule["runtime"]
    changes = changes.copy()
    if "lookahead" in changes:
        h = changes.pop("lookahead")
        assert 1 <= h <= 32
        changes["debug.delay_ns"] = h
    engine.set_runtime_schedule(jq.schedule.override(rt, changes))


def summary(tr, e):
    weight = tr["executors"].astype(float)

    def cycles(k, mask=True):
        return float((weight * tr[k] * mask).sum())

    total = cycles("cycles") + cycles("idle") + cycles("event")
    c = tr[tr["kind"] == 5]
    c = c[np.lexsort((c["t_begin"], c["sm"]))]
    gaps = c["t_begin"][1:].astype("i8") - c["t_end"][:-1].astype("i8")
    gaps = gaps[c["sm"][1:] == c["sm"][:-1]]
    k = np.array(e.artifact.manifest["page_k"])
    v = c["variant"].astype(int)
    rows = np.where(v >= 160, 64, np.where(v >= 128, (v - 128) * 64, np.where(v >= 64, 128, 64)))
    byte = int((rows * k[c["phase"]] * 2 * c["pages"]).sum())
    down = c[c["phase"] == 1]
    start = int(down["t_begin"].min())
    work = (tr["kind"] == 6) | ((tr["kind"] == 5) & (tr["phase"] == 1))
    end = int(tr["t_end"][work].max())
    df = tr["t_end"] >= start
    return dict(
        idle=cycles("idle") / total,
        combine=cycles("cycles", tr["kind"] == 6) / total,
        leases=len(np.unique(c["lease"])),
        bytes=byte,
        pages=int(c["pages"].sum()),
        page_ns=float((c["t_end"] - c["t_begin"]).sum() / c["pages"].sum()),
        gap=pct(np.maximum(0, gaps)),
        overlap=float((gaps <= 0).mean()),
        w2_us=(end - start) / 1000,
        w2_idle=cycles("idle", df)
        / (cycles("cycles", df) + cycles("idle", df) + cycles("event", df)),
    )


def timestamps(e, args):
    k = e.artifact.manifest["kernels"][0]
    times = torch.empty((k["grid"], 9), dtype=torch.int64, device="cuda")
    call = partial(e.observe, 0, timestamps=times, **args)
    stream = torch.cuda.current_stream()
    g = torch.cuda.CUDAGraph()
    call()
    with torch.cuda.graph(g, stream=stream):
        call()
    x = []
    for i in range(12):
        g.replay()
        if i >= 3:
            t = times.cpu().numpy()
            start = t[:, 0].min()
            ends = t[: k["workers"], 7]
            ends = np.where(ends, ends, t[: len(ends), 4])
            x.append(
                [int(t[:, j].min() - start) for j in range(5)]
                + [float((ends.max() - np.median(ends)) / (t[:, 8].max() - start))]
            )
    return np.median(x, 0).tolist()


def cases(exp):
    if exp == "D2":
        for name, n, hset in [
            ("L0", "L0", [1]),
            ("L1", "L0", [8, 32]),
            ("L2", "L2", [2]),
            ("L3", "L2", [1, 8, 32]),
            ("L4", "L4", [1]),
            ("L6", "L6", [2, 32]),
        ]:
            for h in hset:
                patch = name in ("L1", "L3") or (name == "L6" and h == 32)
                yield f"{name}-{h}", n, "P1" if patch else "prod", {"lookahead": h} if patch else {}
    if exp == "D3":
        yield "release", "L0", "P3", {}
    if exp == "D5":
        yield "small", "L0", "P5", {}
    if exp == "D7":
        for d in [3, 4]:
            yield "D" + str(d), "L0", f"P4d{d}", {}
    if exp == "D9":
        for form in ["gemv", "mma"]:
            for s in [1, 2, 4, 8, 16]:
                yield form + str(s), form + str(s), "prod", {}
    if exp == "D10":
        for n in os.getenv("LAYOUTS", "L0,L6").split(","):
            for p in [2, 3, 4]:
                for v in [1, 2, 4, 7, 14]:
                    yield (
                        f"{n}-{p}-{v}",
                        n + (f"_{p}" if p != 2 else ""),
                        "prod",
                        {"lease.min_per_worker": v},
                    )
    if exp == "D6":
        for d in [0, 2, -1]:
            yield "pre" + str(d), "L0", "prod", {"prefetch.w2_pages": d}
    if exp == "D11":
        yield "default", "L0", "prod", {}
        yield "share", "pair", "prod", {}
        yield "wide", "pairwide", "prod", {}


def points(exp, w, m):
    routes = ["natural"] if m == "internal" else list(ROUTES[1:])
    batches = ABLATE
    if exp == "D10":
        routes = [] if m == "internal" else ["uniform", "zipf:1.2"]
        batches = [1, 16, 256, 1024]
    if exp == "D11":
        routes = ([] if m == "internal" else ["hot:8"]) if w == "W1" else routes[:1]
        batches = [256, 512, 1024]
    if exp in ["D5", "D7"]:
        batches = [1, 64, 1024]
        routes = routes[:1]
    if exp == "D6":
        batches = [1, 4, 16]
    if exp == "D9" and m == "external":
        routes = []
    return [(b, r) for r in routes for b in batches]


def save(dest, row):
    dest.write_text(json.dumps(row, allow_nan=False))
    print(dest.name, row.get("error", "OK")[:150], flush=True)


def run(exp, w, m, stamp):
    jobs = points(exp, w, m)
    if not jobs:
        return
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    jobs = {(b, r): ds.job(b, r)[0] for b, r in jobs}
    layers = max(j["layers"] for j in jobs.values())
    root = ROOT / "data" / exp
    root.mkdir(parents=True, exist_ok=True)
    ref = setup(ds, m, "L0", "prod", layers)
    state = tensor(ds.state(0))
    gold = {}
    ctr = None
    for name, n, kind, changes in cases(exp):
        e = tr = tm = None
        for (b, r), j in jobs.items():
            dest = root / f"{w}-{r}-{b}-{name}.json"
            if dest.exists():
                continue
            row = dict(
                stamp=stamp,
                w=w,
                b=b,
                route=r,
                case=name,
                n=n,
                kind=kind,
                changes=changes,
                layers=j["layers"],
            )
            try:
                if e is None:
                    e = setup(ds, m, n, kind, layers)
                    if changes.get("prefetch.w2_pages") == -1:
                        changes["prefetch.w2_pages"] = (
                            ds.spec.intermediate // e.artifact.manifest["page_k"][1]
                        )
                    configure(e, changes)
                    if exp in ("D2", "D3", "D6", "D10", "D11"):
                        tr = setup(ds, m, n, ("" if kind == "prod" else kind) + "trace", 1)
                        configure(tr, changes)
                    if exp in ("D9", "D5"):
                        tm = setup(ds, m, n, ("" if kind == "prod" else kind) + "time", 1)
                data = tensor(j["data"])
                A, _, args = bindings(ref, data, j["layers"])
                B, _, _ = bindings(e, data, j["layers"])
                if (b, r) not in gold:
                    gold[b, r] = admit(ref, data, A[0](), ds, state)[0]
                out, err = admit(e, data, B[0](), ds, state)
                row.update(max_error=err, bitwise=bool(torch.equal(out, gold[b, r])))
                if exp in ("D3", "D5", "D6", "D7") or name.startswith("L1-"):
                    assert row["bitwise"], "bitwise mismatch"
                if tr:
                    tracecall = bindings(tr, data, 1)[0][0]
                    tr_out, _ = admit(tr, data, tracecall(), ds, state)
                    if e.artifact.schedule["compile"]["kernel"]["max_parts"] <= 2:
                        assert torch.equal(out, tr_out), "trace output"
                    tracecall()
                    z = tr.read_trace()
                    row.update(summary(z, tr))
                if tm:
                    call, read = clock(tm, args)
                    raw, t, a = read()
                    adm, _ = admit(tm, data, raw, ds, state)
                    assert torch.equal(out, adm), "timing output"
                    row["time_us"] = time_calls([call])["median"]
                    keep = (a[:, 2] < 30) if exp == "D9" else (a[:, 2] != 97)
                    np.savez(dest.with_suffix(".npz"), t=t, a=a[keep])
                    del call, read
                row["stamps"] = timestamps(e, args)
                if exp == "D10" and n.startswith("L6"):
                    if ctr is None:
                        ctr = setup(ds, m, "L6", "prod", layers)
                    A = bindings(ctr, data, j["layers"])[0]
                if exp == "D9":
                    row["single_us"] = time_calls(B[:1])["median"]
                else:
                    row["runs"] = abba(A, B)
                save(dest, row)
            except Exception:
                row["error"] = traceback.format_exc()[-650:]
                save(dest, row)
                if isinstance(sys.exc_info()[1], RuntimeError) and "CUDA error" in str(
                    sys.exc_info()[1]
                ):
                    raise
        del e, tr, tm
        gc.collect()
        torch.cuda.empty_cache()


def main():
    env.require_idle(0)
    stamp = env.stamp()
    stamp["uuid"] = str(torch.cuda.get_device_properties(0).uuid)
    assert not stamp["dirty"]
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for exp in sys.argv[1].split(","):
            for w in sys.argv[2].split(","):
                for m in ("internal", "external"):
                    run(exp, w, m, stamp)
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
