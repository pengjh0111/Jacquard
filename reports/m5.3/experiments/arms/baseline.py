"""Freeze R and R-fixed from native production artifacts."""

import json
import os
from pathlib import Path

import torch
from collect import ABLATE, ROOT, ROUTES, Dataset, abba, bindings, configure, env, setup, tensor
from compare.run import clocks
from measure_core import admit


def cases():
    initial = [("W1", "natural", b) for b in (1, 16, 64)]
    initial += [("W4", route, 1024) for route in ("natural", "hot:8")]
    initial += [("W5", "natural", 1024)]
    main = [(w, r, b) for w in ("W1", "W5") for r in ROUTES for b in ABLATE]
    main += [
        (w, r, b) for w in ("W2", "W4", "W3") for r in ("natural", "hot:8") for b in (1, 64, 1024)
    ]
    main += [("W1", "natural", b) for b in (30, 31, 32, 46, 47)]
    return list(dict.fromkeys(initial + main))


def measure(w, mode, entries, stamp):
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    jobs = {(r, b): ds.job(b, r)[0] for r, b in entries}
    n = max(j["layers"] for j in jobs.values())
    a = setup(ds, mode, "L0", "prod", n)
    fixed = setup(ds, mode, "L0", "prod", n)
    configure(
        fixed,
        {"ablation.migrate": False, "ablation.borrow": False, "ablation.mode": "compute", "phi": 0},
    )
    for (route, b), job in jobs.items():
        path = ROOT / "baseline" / f"{w}-{route}-{b}.json"
        if path.exists():
            continue
        data = tensor(job["data"])
        calls, _, args = bindings(a, data, job["layers"])
        control = bindings(fixed, data, job["layers"])[0]
        for i, call in enumerate(calls):
            raw = call()
            ref, err = admit(a, data, raw, ds, tensor(ds.state(i)))
            other = control[i]()
            if mode == "internal":
                assert all(torch.equal(x, y) for x, y in zip(raw, other, strict=True))
            else:
                assert torch.equal(ref, other)
            if i == 0:
                torch.save(raw, path.with_suffix(".pt"))
        before = clocks()
        times = abba(calls, control)
        hot = abba([calls[0]], [control[0]]) if len(calls) > 1 else times
        after = clocks()
        plan = fixed.dump_plan(b, args)
        assert not plan["migrations"] and not plan["mode_changes"]
        result = dict(
            stamp=stamp,
            w=w,
            r=route,
            b=b,
            layers=len(calls),
            before=before,
            after=after,
            rotate=times,
            hot=hot,
            leases=len(plan["leases"]),
        )
        path.write_text(json.dumps(result, allow_nan=False))
        print(w, route, b, times[-1]["A"][1], times[-1]["B"][1], flush=True)


if __name__ == "__main__":
    env.require_idle(0)
    stamp = env.stamp()
    assert not stamp["dirty"]
    stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
    (ROOT / "baseline").mkdir(exist_ok=True)
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for group in (cases()[:6], cases()[6:]):
            for w, m in dict.fromkeys(
                (w, "internal" if r == "natural" else "external") for w, r, _ in group
            ):
                measure(
                    w,
                    m,
                    [
                        (r, b)
                        for k, r, b in group
                        if w == k and (r == "natural") == (m == "internal")
                    ],
                    stamp,
                )
                torch.cuda.empty_cache()
