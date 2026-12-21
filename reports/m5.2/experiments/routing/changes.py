"""Compare all output bytes at frozen cuts and natural choices at the new defaults."""

import gzip
import json
import os
from pathlib import Path

import torch
from collect import ROOT, Dataset, bindings, env, setup, tensor
from main_table import batches, dists
from measure_core import admit

old = Path(os.environ["PREVIOUS"])
env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]


def compare(ds, mode):
    routes = dists[:1] if mode == "internal" else dists[1:]
    jobs = {(r, b): ds.job(b, r)[0] for r in routes for b in batches}
    layers = max(j["layers"] for j in jobs.values())
    frozen = setup(ds, mode, "frozen", "prod", layers)
    if mode == "internal":
        current = setup(ds, mode, "L0", "prod", layers)
        old_route = frozen.artifact.schedule["compile"]["route"][0]
        table = current.artifact.schedule["compile"]["route"]
    for (route, b), job in jobs.items():
        data = tensor(job["data"])
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            ref = torch.load(old / "comparison" / f"{ds.key}-{route}-{b}.pt", weights_only=True)
        assert ref["stamp"]["uuid"] == stamp["uuid"] and not ref["stamp"]["dirty"]
        rows = []
        if mode == "internal":
            calls = bindings(current, data, job["layers"])[0]
        for i, call in enumerate(bindings(frozen, data, job["layers"])[0]):
            raw = call()
            outputs = raw if isinstance(raw, tuple) else (raw,)
            expected = ref["outputs"][i]
            different = [
                int(
                    (
                        a.contiguous().view(torch.uint8).cpu() != e.contiguous().view(torch.uint8)
                    ).sum()
                )
                for a, e in zip(outputs, expected, strict=True)
            ]
            row = dict(changed_bytes=different)
            if mode == "internal":
                result = calls[i]()
                _, err = admit(current, data, result, ds, tensor(ds.state(i)))
                y, ids, weights = (a.cpu() for a in result)
                y0, ids0, weights0 = expected
                equal = ids == ids0
                row.update(
                    choices=ids.numel(),
                    changed=int((~equal).sum()),
                    sets_changed=int((ids.sort().values != ids0.sort().values).any(1).sum()),
                    weight_delta=float((weights - weights0).abs().max()),
                    output_delta=float((y.float() - y0.float()).abs().max()),
                    new_oracle=err,
                    valid=b,
                    old=old_route,
                    new=next(r for r in table if b <= r["end"]),
                )
            rows.append(row)
        yield dict(
            stamp=stamp, previous=ref["stamp"]["commit"], w=ds.key, b=b, route=route, layers=rows
        )


with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / "routing.jsonl.gz", "wt") as f,
):
    for w in ("W1", "W2", "W3", "W4", "W5"):
        for mode in ("internal", "external"):
            for record in compare(Dataset(w, Path(os.environ["JQ_CACHE"]), 919), mode):
                print(json.dumps(record), file=f)
            print(w, mode, flush=True)
            torch.cuda.empty_cache()
