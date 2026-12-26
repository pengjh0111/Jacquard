"""Share weights or activations at equal logical panel coverage and full K."""

import json
import os
from pathlib import Path

import torch
from collect import ROOT, Dataset, abba, bindings, env, setup, tensor
from compare.run import clocks
from jacquard.tools.plancheck import check
from measure_core import admit

import build


def compile_pair():
    def initial(w, m, n):
        return dict(
            compile=dict(
                kernel=dict(warpgroups=2),
                fragments=dict(capacity=1),
                variants=[dict(family="row", N=n, S=s) for n in (8, 16) for s in (1, 2)],
                pool=dict(window=2, page_k=[64, 64]),
            ),
            runtime=dict(ablation=dict(migrate=False, borrow=False)),
        )

    build.schedule = initial
    build.build(("W4", "external", "row", "prod"))
    row = build.path("W4", "external", "row")
    s = build.load(row).schedule
    menu = s["compile"]
    rt = s["runtime"]
    assert menu["kernel"]["warpgroups"] == 2
    menu["modes"].append(dict(menu["modes"][0], executors=["pair", "pair"]))
    tables = rt["tables"]
    profile = Path("calibration") / (s["device"] + ".json")
    prices = json.loads(profile.read_text())["groups"]["fragment"]
    prime = rt["pool"]["preissue"]["depth"]
    for i, name in enumerate(["weight", "activation"], 1):
        menu["variants"].append(dict(family="share_" + name, N=8, S=1))
        tables["page_cost"].extend(
            [round(prices[f"64_2_{prime}_8_1_0_{i}_{source}_0_1"]) for source in [0, 1]]
        )
        tables["up_source_cost"].extend([0, 0])
        tables["mode"].append(0)
        tables["feed"].append("self")
    # This experiment charges the measured page only on both sides.
    for key in ("merge_cost", "chain_fixed"):
        tables[key] = [0] * len(tables["page_cost"])
    tables["sigma"] = 65536
    tables["lease_target"] = [dict(end=s["limits"]["max_tokens"], cost=1)]
    build.schedule = lambda *args: s
    build.build(("W4", "external", "paired", "prod"))
    assert (build.path("W4", "external", "paired") / "OK").exists()


def measure(stamp):
    ds = Dataset("W4", Path(os.environ["JQ_CACHE"]), 919)
    jobs = {(r, b): ds.job(b, r)[0] for r in ("uniform", "zipf:1.2", "hot:8") for b in (64, 1024)}
    a, b = (
        setup(ds, "external", "paired", "prod", max(j["layers"] for j in jobs.values()))
        for _ in range(2)
    )
    end = a.artifact.schedule["limits"]["max_tokens"]
    for share, width, states, kind in [("weight", 16, 1, "stream"), ("activation", 8, 2, "outer")]:
        row = dict(end=end, S=states, kind=kind, width=width, resident_width=8, outer_width=8)
        for engine, settings in [(a, row), (b, dict(row, sharing=share))]:
            engine.set_runtime_schedule(dict(tables=dict(strategy=[settings])))
        for (route, n), job in jobs.items():
            dest = ROOT / f"panels-{share}-{route}-{n}.json"
            if dest.exists():
                continue
            data = tensor(job["data"])
            A, _, args = bindings(a, data, job["layers"])
            B = bindings(b, data, job["layers"])[0]
            for i, (left, right) in enumerate(zip(A, B, strict=True)):
                x = left()
                admit(a, data, x, ds, tensor(ds.state(i)))
                assert torch.equal(x, right())
            modes = []
            for engine in (a, b):
                p = engine.dump_plan(n, args)
                check(p)
                assert all(
                    lease["first_parts"] == lease["last_parts"] == 1 for lease in p["leases"]
                )
                modes.append([len(p["leases"]), sum(lease["mode"] == 1 for lease in p["leases"])])
            assert modes[0][0] == modes[1][0] and modes[0][1] == 0 and modes[1][1] > 0
            before = clocks()
            trials = abba(A, B)
            result = dict(
                stamp=stamp,
                workload="W4",
                route=route,
                b=n,
                share=share,
                modes=modes,
                before=before,
                after=clocks(),
                trials=trials,
                kernel=a.artifact.manifest["kernels"],
                schedule=a.artifact.schedule,
                layers=len(A),
            )
            dest.write_text(json.dumps(result))
            print(share, route, n, trials[-1]["A"][1] / trials[-1]["B"][1], flush=True)


if __name__ == "__main__":
    env.require_idle(0)
    stamp = env.stamp()
    assert not stamp["dirty"]
    stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
    compile_pair()
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        measure(stamp)
