"""Whole-output paired controls. No changes are made inside a captured graph."""

import json
import os
import sys
from collections import Counter
from pathlib import Path

import torch
from collect import ROOT, Dataset, abba, bindings, configure, env, setup, tensor
from compare.run import clocks
from jacquard.tools.plancheck import check
from measure_core import admit


def stats(e, b, args):
    p = e.dump_plan(b, args)
    check(p)
    leases = p["leases"]

    def key(lease):
        return (
            lease["expert"],
            lease["projection"],
            lease["begin"],
            lease["end"],
            lease["page"],
            lease["stop"],
            lease["owner"],
            lease["executor"],
            lease["variant"] if "variant" in lease else lease["width"],
        )

    freq = Counter(
        (
            lease["projection"],
            lease["strategy"],
            lease["width"],
            lease["token_rows"],
            lease["last_parts"],
        )
        for lease in leases
    )
    splits = {}
    for lease in leases:
        if lease["last_parts"] > 1:
            for u in range(lease["begin"], lease["end"]):
                splits.setdefault((lease["projection"], lease["expert"], u), set()).add(
                    lease["executor"]
                )
    return dict(
        leases=len(leases),
        hist=[[*k, v] for k, v in sorted(freq.items())],
        split=len(splits),
        same=sum(len(x) == 1 for x in splits.values()),
    ), list(map(key, leases))


def compare(ds, m, arm, other, label, changes, jobs, stamp):
    folder = ROOT / "sweep"
    folder.mkdir(exist_ok=True)
    n = max(j["layers"] for j in jobs.values())
    a, b = (setup(ds, m, x, "prod", n) for x in [arm, other])
    configure(b, changes)
    resources = [e.artifact.manifest["kernels"][0] for e in [a, b]]
    for (r, length), job in jobs.items():
        path = folder / f"{ds.key}-{r}-{length}-{arm}-{label}.json"
        if path.exists():
            continue
        data = tensor(job["data"])
        A, _, args = bindings(a, data, job["layers"])
        B = bindings(b, data, job["layers"])[0]
        plan, work = stats(a, length, args)
        second, changed = stats(b, length, args)
        same = work == changed
        if label in (
            "window",
            "increment",
            "hint",
            "slice",
            "depth0",
            "depth2",
            "oneprime",
            "delegate",
        ):
            assert same, (ds.key, r, length, label)
        for i, (left, right) in enumerate(zip(A, B, strict=True)):
            state = tensor(ds.state(i))
            x = left()
            y = right()
            if m == "internal":
                assert all(torch.equal(c, d) for c, d in zip(x[1:], y[1:], strict=True))
            out, _ = admit(a, data, x, ds, state)
            test, _ = admit(b, data, y, ds, state)
            if same:
                assert torch.equal(out, test)
            z = right()
            assert torch.equal(test, z[0] if m == "internal" else z)
            del state
        before = clocks()
        times = abba(A, B)
        after = clocks()
        entry = dict(
            stamp=stamp,
            w=ds.key,
            r=r,
            b=length,
            arm=arm,
            label=label,
            comparison=other,
            changes=changes,
            layers=len(A),
            resources=resources,
            reference=plan,
            candidate=second,
            equal_work=same,
            before=before,
            after=after,
            abba=times,
        )
        path.write_text(json.dumps(entry, allow_nan=False))
        print(
            ds.key,
            r,
            length,
            arm,
            label,
            same,
            round(times[-1]["A"][1] / times[-1]["B"][1], 4),
            flush=True,
        )


def jobs_for(ds, m):
    routes = (
        ["natural"]
        if m == "internal"
        else (["hot:8"] if ds.key == "W4" else ["hot:8", "uniform", "zipf:1.2"])
    )
    sizes = [1, 64, 1024] if ds.key == "W4" else [1, 4, 16, 64, 256, 1024]
    if ds.key == "W1" and m == "internal":
        sizes += [32]
    return {(r, b): ds.job(b, r)[0] for r in routes for b in sizes}


if __name__ == "__main__":
    env.require_idle(0)
    stamp = env.stamp()
    assert not stamp["dirty"]
    stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
    changes = dict(
        nosplit={"tables.sigma": 65536},
        gather={"ablation.strategy": "stream"},
        depth0={"pool.preissue.depth": 0},
        depth2={"pool.preissue.depth": 2},
        oneprime={"pool.preissue.fragments": 1},
    )
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for label in sys.argv[1].split(","):
            for arm in sys.argv[2].split(","):
                for w in ("W1", "W4", "W5"):
                    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
                    for mode in ["internal", "external"]:
                        jobs = jobs_for(ds, mode)
                        if label in changes:
                            if mode == "external" and w != "W4":
                                continue
                            jobs = {k: v for k, v in jobs.items() if k[1] in [1, 16, 32, 64, 1024]}
                        compare(
                            ds,
                            mode,
                            arm,
                            arm if label in changes else arm + "-" + label,
                            label,
                            changes.get(label, {}),
                            jobs,
                            stamp,
                        )
                        torch.cuda.empty_cache()
