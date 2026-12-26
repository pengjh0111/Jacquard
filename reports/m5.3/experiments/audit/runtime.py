"""Check actual owners, cuts and bit equality independently of lease grouping."""

import gzip
import json
import os
from collections import Counter
from pathlib import Path

import torch
from collect import ROOT, Dataset, bindings, env, setup, tensor
from jacquard.tools.plancheck import check
from main_table import batches, dists


def domain(records):
    intervals = []
    for (
        e,
        p,
        start,
        end,
        page,
        stop,
        blocks,
        first,
        last,
        width,
        states,
        token_rows,
        strategy,
    ) in records:
        assert first == last
        for unit in range(start, end):
            intervals.append(
                (e, p, unit, page, stop, blocks, first, width, states, token_rows, strategy)
            )
    return sorted(intervals)


def inspect(ds, mode):
    e = setup(ds, mode, "L0", "prod", 1)
    fields = (
        "expert projection begin end page stop "
        "blocks first_parts last_parts width states token_rows strategy"
    ).split()
    for r in dists:
        if (r == "natural") != (mode == "internal"):
            continue
        for b in batches:
            f = f"{ds.key}-{r}-{b}.pt"
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                old = torch.load(Path(os.environ["PREVIOUS"]) / "equal" / f, weights_only=True)
            args = bindings(e, tensor(ds.job(b, r)[0]["data"]), 1)[2]
            p = e.dump_plan(b, args)
            check(p)
            assert not p["migrations"] and not p["mode_changes"]
            leases = p["leases"]
            assert all(x["issues"] == 1 and x["owner"] == x["executor"] for x in leases)
            geometry = domain([[x[k] for k in fields] for x in leases])
            matched = geometry == domain(old["work"].tolist())
            same = torch.equal(
                old["values"][0].view(torch.uint8), p["output"].cpu().view(torch.uint8)
            )
            if matched:
                assert same
            histogram = Counter(
                (x["projection"], x["strategy"], x["width"], x["token_rows"], x["first_parts"])
                for x in leases
            )
            print(f, matched, same, flush=True)
            yield dict(
                stamp=stamp,
                previous=old["stamp"],
                w=ds.key,
                r=r,
                b=b,
                leases=len(leases),
                units=len(geometry),
                executors=len({x["executor"] for x in leases}),
                cuts_equal=matched,
                bits_equal=same,
                variants=[[*k, v] for k, v in sorted(histogram.items())],
                packed_experts=sum(bool(t) for t in p["pack_ns"]),
                hidden_keys=sum(bool(t) for t in p["hidden_ns"]),
                last=max(leases, key=lambda x: x["end_ns"]),
            )


env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / "executed.jsonl.gz", "wt") as out,
):
    for w in ("W1", "W2", "W3", "W4", "W5"):
        for m in ("internal", "external"):
            for r in inspect(Dataset(w, Path(os.environ["JQ_CACHE"]), 919), m):
                print(json.dumps(r), file=out, flush=True)
            torch.cuda.empty_cache()
