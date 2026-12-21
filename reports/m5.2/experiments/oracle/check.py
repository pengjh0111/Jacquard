"""Independent accuracy, reproducibility and per-key model coverage."""

import gzip
import json
import os
from pathlib import Path

import torch
from collect import ROOT, Dataset, bindings, env, setup, tensor
from main_table import batches, dists
from measure_core import admit


def verify(ds, mode, stamp):
    routes = dists[:1] if mode == "internal" else dists[1:]
    jobs = {(route, b): ds.job(b, route)[0] for route in routes for b in batches}
    e = setup(ds, mode, "L0", "prod", max(j["layers"] for j in jobs.values()))
    report = json.loads((e.artifact.dir / "compile_report.json").read_text())
    m = e.artifact.manifest
    k = m["kernels"][0]
    assert not any(
        k["resources"][x] for x in ("stack_bytes", "spill_store_bytes", "spill_load_bytes")
    )
    result = dict(
        stamp=stamp,
        w=ds.key,
        mode=mode,
        schedule=e.artifact.schedule,
        workspace=m["workspace"]["bytes"],
        kernel=k,
        report=report,
        rows=[],
    )
    for (route, b), job in jobs.items():
        data = tensor(job["data"])
        calls = bindings(e, data, job["layers"])[0]
        row = dict(route=route, b=b, errors=[])
        for i, call in enumerate(calls):
            raw = call()
            ref, err = admit(e, data, raw, ds, tensor(ds.state(i)))
            row["errors"].append(err)
            repeat = call()
            if mode == "internal":
                assert all(torch.equal(x, y) for x, y in zip(raw, repeat, strict=True))
            assert torch.equal(ref, repeat[0] if mode == "internal" else repeat)
            if i == 0:
                ids = raw[1] if mode == "internal" else data["ids"]
                row["counts"] = torch.bincount(
                    ids[ids >= 0].long(), minlength=ds.spec.num_experts
                ).tolist()
        result["rows"].append(row)
        print(ds.key, route, b, max(row["errors"]), flush=True)
    return result


env.require_idle(0)
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for w in ("W1", "W2", "W3", "W4", "W5"):
        for mode in ("internal", "external"):
            file = ROOT / f"admit-{w}-{mode}.json"
            if file.exists():
                continue
            r = verify(Dataset(w, Path(os.environ["JQ_CACHE"]), 919), mode, stamp)
            file.write_text(json.dumps(r, allow_nan=False))
            torch.cuda.empty_cache()
with gzip.open(ROOT / "admit.jsonl.gz", "wt") as f:
    for file in sorted(ROOT.glob("admit-W*.json")):
        print(file.read_text(), file=f)
