"""Acquire event streams independently of the production graph trials."""

import gzip
import json
import os
import sys
import traceback
from pathlib import Path

from collect import (
    ABLATE,
    ROOT,
    ROUTES,
    Dataset,
    admit,
    bindings,
    clock,
    configure,
    env,
    np,
    partial,
    setup,
    tensor,
    time_calls,
    torch,
)


def settings(w, mode, exp):
    small = [1, 64, 1024]
    routes = ["natural"] if mode == "internal" else list(ROUTES[1:])
    for label, n, kind, cfg in [
        ("default", "L0", "time", {}),
        ("auto", "L2", "time", {}),
        ("stream", "L2", "time", {"ablation.mode": "stream"}),
        ("compute", "L2", "time", {"ablation.mode": "compute"}),
        ("repeat", "L0", "repeat", {}),
        ("small", "L0", "P5time", {}),
        ("dual", "L6", "time", {}),
    ]:
        if exp == "mixed":
            if label in ("auto", "stream", "compute"):
                yield label, n, "directtime", cfg, [(b, routes[0]) for b in small]
            continue
        if exp == "D3":
            if label in ("default", "dual"):
                yield label, n, kind, cfg, [(b, r) for r in routes for b in ABLATE]
            continue
        pts = []
        if label in ("default", "auto"):
            pts = (
                [(b, r) for r in routes for b in ABLATE]
                if w in ("W1", "W5")
                else [(b, r) for r in routes[:1] for b in [1, 16, 64]]
            )
            if w == "W4" and label == "default":
                pts.append((1024, routes[0]))
        if (
            label in ("stream", "compute")
            and w in ("W1", "W5")
            or label in ("repeat", "small")
            and w == "W1"
        ):
            pts = [(b, routes[0]) for b in small]
        if pts:
            yield label, n, kind, cfg, pts


def run(w, m, exp, stamp):
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    root = ROOT / "data" / exp
    root.mkdir(parents=True, exist_ok=True)
    state = tensor(ds.state(0))
    for label, n, kind, cfg, pts in settings(w, m, exp):
        p = setup(ds, m, n, "P5" if label == "small" else "prod", 1)
        e = setup(ds, m, n, kind, 1)
        for x in (p, e):
            configure(x, cfg)
        trace = setup(ds, m, n, "trace", 1) if label not in ("small", "repeat") else None
        if trace:
            configure(trace, cfg)
        for b, r in pts:
            dst = root / f"{w}-{r}-{b}-{label}.json"
            if dst.exists():
                continue
            row = dict(
                w=w,
                route=r,
                b=b,
                case=label,
                n=n,
                kind=kind,
                stamp=stamp,
                warps=e.artifact.manifest["kernels"][0]["threads"] // 32,
            )
            try:
                data = tensor(ds.job(b, r)[0]["data"])
                calls, log, args = bindings(p, data, 1)
                out, err = admit(p, data, calls[0](), ds, state)
                call, read = clock(e, args)
                res, t, a = read()
                observed, err2 = admit(e, data, res, ds, state)
                assert torch.equal(out, observed), "timing bitwise"
                row.update(error_max=max(err, err2), count=len(a), t0=int(t[:, 0].min()))
                # Retain productive control calls plus all actual dependency tests.
                # Store the complete raw stream in the scratch area for analysis.
                np.savez(dst.with_suffix(".npz"), t=t, a=a)
                if label in ("default", "auto") and exp == "timeline":
                    plan = p.dump_plan(b, args)
                    assert torch.equal(plan.pop("output"), out)
                    with gzip.open(dst.with_suffix(".gz"), "wt", compresslevel=1) as f:
                        json.dump(plan, f)
                row["single"] = time_calls(calls)["median"]
                row["timing"] = time_calls([call])["median"]
                if trace:
                    tc = bindings(trace, data, 1)[0]
                    trace_out, _ = admit(trace, data, tc[0](), ds, state)
                    assert torch.equal(trace_out, out), "trace bitwise"
                    row["trace"] = time_calls(tc)["median"]
                    tc[0]()
                    z = trace.read_trace()
                    np.save(dst.with_suffix(".npy"), z)
                if label in ("default", "auto"):
                    row["log"] = time_calls([log])["median"]
                    times = torch.empty((len(t), 9), dtype=torch.int64, device="cuda")
                    row["timestamps"] = time_calls(
                        [partial(p.observe, 0, timestamps=times, **args)]
                    )["median"]
                del call, read
            except Exception:
                row["error"] = traceback.format_exc()[-750:]
            dst.write_text(json.dumps(row))
            print(dst.name, row.get("error", "OK"), flush=True)
        del p, e, trace
        torch.cuda.empty_cache()


if __name__ == "__main__":
    env.require_idle(0)
    stamp = env.stamp()
    assert not stamp["dirty"]
    stamp["uuid"] = str(torch.cuda.get_device_properties(0).uuid)
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for w in sys.argv[2].split(","):
            for m in ("internal", "external"):
                run(w, m, sys.argv[1], stamp)
