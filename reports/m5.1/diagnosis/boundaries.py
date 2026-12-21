"""Measure exposed gaps in separate timing launches, including zero gaps."""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from collect import (
    ROOT,
    Dataset,
    admit,
    bindings,
    clock,
    configure,
    env,
    pct,
    setup,
    tensor,
    time_calls,
    torch,
)


def run(exp):
    dest = ROOT / "data" / (exp + "_boundaries")
    dest.mkdir(exist_ok=True)
    groups = defaultdict(list)
    for path in sorted((ROOT / "data" / exp).glob("*.json")):
        row = json.loads(path.read_text())
        if "error" in row or (dest / path.name).exists():
            continue
        m = "internal" if row["route"] == "natural" else "external"
        groups[row["w"], m, row["n"], row["kind"]].append((path.name, row))
    for (w, m, n, kind), jobs in groups.items():
        ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
        p = setup(ds, m, n, "prod", 1)
        e = setup(ds, m, n, ("" if kind == "prod" else kind) + "time", 1)
        state = tensor(ds.state(0))
        cached = {}
        for filename, j in jobs:
            b, r = j["b"], j["route"]
            configure(e, j["changes"])
            data = tensor(ds.job(b, r)[0]["data"])
            A, _, args = bindings(p, data, 1)
            if (b, r) not in cached:
                ctrl, err = admit(p, data, A[0](), ds, state)
                cached[b, r] = (ctrl, time_calls(A)["median"])
            gold, ref_us = cached[b, r]
            timed, read = clock(e, args)
            res, t, a = read()
            observed, err = admit(e, data, res, ds, state)
            equal = bool(torch.equal(gold, observed))
            if exp == "D2":
                assert equal, filename
            warps = e.artifact.manifest["kernels"][0]["threads"] // 32
            first = a[a[:, 2] == 75]
            last = a[a[:, 2] == 76]
            assert np.array_equal(first[:, [0, 3]], last[:, [0, 3]])
            sm = first[:, 0] // warps
            order = np.lexsort((first[:, 1], sm))
            gaps = np.maximum(first[order[1:], 1] - last[order[:-1], 1], 0)[np.diff(sm[order]) == 0]
            row = dict(
                stamp=stamp,
                pct=pct(gaps),
                overlap=float((gaps == 0).mean()),
                count=len(gaps),
                bitwise=equal,
                err=err,
                control=ref_us,
                timing=time_calls([timed])["median"],
            )
            if exp == "D10" and p.artifact.schedule["compile"]["kernel"]["max_parts"] == 2:

                def cuts(engine, b=b, args=args):
                    plan = engine.dump_plan(b, args)
                    return {
                        (x["expert"], x["projection"], x["first_parts"]) for x in plan["leases"]
                    }

                old = cuts(p)
                configure(p, j["changes"])
                new = cuts(p)
                row["same_cut"] = old == new
                if old == new:
                    assert equal, filename
                p.set_runtime_schedule(p.artifact.schedule["runtime"])
            (dest / filename).write_text(json.dumps(row))
            print(filename, flush=True)
            del read, timed
        del e, p, cached
        torch.cuda.empty_cache()


if __name__ == "__main__":
    env.require_idle(0)
    stamp = env.stamp()
    assert not stamp["dirty"]
    stamp["uuid"] = str(torch.cuda.get_device_properties(0).uuid)
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        run(sys.argv[1])
