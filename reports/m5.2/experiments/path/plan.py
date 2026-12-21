"""Export logical plans without timing, actual executors, ordering or migration outcomes."""

import gzip
import json
import lzma
import os
from pathlib import Path
from random import Random

import torch
from collect import ROOT, Dataset, bindings, env, setup, tensor
from measure_core import admit
from verify import check


def record(source, stamp, randomized):
    w = source["w"]
    mode = source["mode"]
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    engine = setup(ds, mode, "L0", "prod", 1)
    assert engine.artifact.schedule == source["schedule"]
    rng = Random(stamp["seed"])
    rows = source["rows"]
    if randomized:
        if mode == "internal":
            return
        rows = [
            dict(b=b, route="uniform")
            for b in (1, 3, 7, 15, 16, 17, 33, 63, 65, 127, 129, 255, 513, 1023)
        ]
        generator = torch.Generator(device="cuda").manual_seed(stamp["seed"])
        state = tensor(ds.state(0))
    for i, row in enumerate(rows):
        b, route = row["b"], row["route"]
        data = tensor(ds.job(1024 if randomized else b, route)[0]["data"])
        extra = {}
        if randomized:
            k = ds.spec.routing.top_k
            rank = torch.rand((b, ds.spec.num_experts), device="cuda", generator=generator)
            ids = rank.topk(k).indices.int()
            ids[torch.rand(ids.shape, device="cuda", generator=generator) < 0.25] = -1
            if b == 1:
                ids.fill_(-1)
            data["ids"] = ids.contiguous()
            data["x"] = data["x"][:b]
            data["weights"] = torch.full((b, k), 1 / k, dtype=torch.float32, device="cuda")
            length = len(source["schedule"]["runtime"]["tables"]["static_load"])
            ceiling = 2**30 if i % 3 == 1 else 0
            loads = [ceiling + rng.randrange(0, 100000) for _ in range(length)]
            if i % 3 == 2:
                loads = [50000, 0] * (length // 2)
            minimum = rng.choice([1, 2, 4, 7, 14])
            update = dict(tables=dict(static_load=loads), lease=dict(min_per_worker=minimum))
            engine.set_runtime_schedule(update)
            extra.update(
                update=update,
                counts=torch.bincount(ids[ids >= 0], minlength=ds.spec.num_experts).tolist(),
            )
        calls, _, args = bindings(engine, data, 1)
        if randomized:
            a, err = admit(engine, data, calls[0](), ds, state)
            assert torch.equal(a, calls[0]())
            extra["error"] = err
        plan = engine.dump_plan(b, args)
        leases = plan["leases"]
        assert all(
            x["issues"] == 1 and x["end_ns"] >= x["issue_ns"] and x["owner"] < plan["workers"]
            for x in leases
        )
        assert all(
            x["id"] == i and x["first_parts"] == x["last_parts"] for i, x in enumerate(leases)
        )
        width = plan["layer"]["experts"]
        assert all(
            x["width"] == 64 and x["token_rows"] == 128 for x in leases if x["expert"] != width
        )
        values = [
            [
                x[k]
                for k in (
                    "owner",
                    "projection",
                    "expert",
                    "begin",
                    "end",
                    "page",
                    "stop",
                    "blocks",
                    "part",
                    "first_parts",
                    "width",
                    "cost",
                    "block",
                    "count",
                    "offset",
                    "rows",
                    "strategy",
                    "token_rows",
                    "states",
                    "pages",
                )
            ]
            for x in leases
        ]
        print(w, route, b, len(values), flush=True)
        result = dict(
            **extra,
            stamp=stamp,
            w=w,
            route=route,
            b=b,
            workers=plan["workers"],
            shared_width=max(source["schedule"]["compile"]["entries"][0]["widths"]),
            leases=values,
        )
        if randomized:
            check(
                result, dict(source["schedule"], runtime=engine.runtime_schedule()), extra["counts"]
            )
        yield result


randomized = bool(os.getenv("JQ_RANDOM_PLAN"))
env.require_idle(0)
stamp = env.stamp()
stamp.update(uuid=str(torch.cuda.get_device_properties(0).uuid), seed=21101 if randomized else 919)
assert not stamp["dirty"]
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / "admit.jsonl.gz", "rt") as inputs,
    lzma.open(
        ROOT / ("random.jsonl.xz" if randomized else "logical.jsonl.xz"), "wt", preset=3
    ) as out,
):
    for item in map(json.loads, inputs):
        assert item["stamp"]["uuid"] == stamp["uuid"] and item["stamp"]["commit"] == stamp["commit"]
        for p in record(item, stamp, randomized):
            print(json.dumps(p, separators=(",", ":")), file=out)
        torch.cuda.empty_cache()
