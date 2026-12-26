"""Match the actual reduction domains and compare native artifacts across revisions."""

import gzip
import json
import os
import sys
from pathlib import Path

import torch
from collect import ROOT, Dataset, bindings, env, setup, tensor
from jacquard.tools.plancheck import check
from main_table import batches, dists


def records(p):
    check(p)
    fields = (
        "expert projection begin end page stop blocks first_parts last_parts "
        "width states token_rows strategy"
    ).split()
    return torch.tensor(sorted(tuple(lease[k] for k in fields) for lease in p["leases"]))


def inspect(ds, m, before, stamp):
    jobs = {
        (r, b): ds.job(b, r)[0]
        for r in dists
        if (r == "natural") == (m == "internal")
        for b in batches
    }
    e = setup(ds, m, "L0", "prod", max(job["layers"] for job in jobs.values()))
    for (r, b), job in jobs.items():
        f = f"{ds.key}-{r}-{b}.pt"
        dest = ROOT / "equal" / f
        if before and dest.exists():
            continue
        data = tensor(job["data"])
        calls, _, args = bindings(e, data, job["layers"])
        plan = e.dump_plan(b, args)
        work = records(plan)
        raw = calls[0]()
        values = tuple(x.cpu() for x in raw) if m == "internal" else (raw.cpu(),)
        assert torch.equal(plan["output"].cpu(), values[0])
        if before:
            torch.save(dict(stamp=stamp, values=values, work=work), dest)
        else:
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                old = torch.load(Path(os.environ["PREVIOUS"]) / "equal" / f, weights_only=True)
            assert not old["stamp"]["dirty"] and stamp["uuid"] == old["stamp"]["uuid"]
            match = torch.equal(old["work"], work)
            routing = all(
                torch.equal(a, b) for a, b in zip(old["values"][1:], values[1:], strict=True)
            )
            equal = torch.equal(values[0].view(torch.uint8), old["values"][0].view(torch.uint8))
            if match and routing:
                assert equal, (f, "different result with matching work")
            err = float((values[0].float() - old["values"][0].float()).abs().max())
            yield dict(
                stamp=stamp,
                previous=old["stamp"],
                w=ds.key,
                r=r,
                b=b,
                domain_match=match,
                routing_equal=routing,
                bits_equal=equal,
                max_abs=err,
            )
        print(f, flush=True)


env.require_idle(0)
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
(ROOT / "equal").mkdir(exist_ok=True)
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / "equality.jsonl.gz", "wt") as dst,
):
    for w in ("W1", "W2", "W3", "W4", "W5"):
        for m in ("external", "internal"):
            for row in inspect(
                Dataset(w, Path(os.environ["JQ_CACHE"]), 919), m, sys.argv[1] == "before", stamp
            ):
                print(json.dumps(row), file=dst)
            torch.cuda.empty_cache()
