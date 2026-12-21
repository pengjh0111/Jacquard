"""Check identical cuts and origin assignments under the frozen M5.1 tables."""

import gzip
import json
import os
import sys
from pathlib import Path

import torch
from collect import ROOT, Dataset, bindings, env, setup, tensor
from main_table import batches, dists
from measure_core import admit

import build


def frozen(w, m, n):
    path = Path(os.environ["PREVIOUS"]) / "art" / w / m / "L0/prod/schedule.json"
    s = json.loads(path.read_text())
    assert s["schema"] == 3
    s["schema"] = 4
    s["compile"]["route"] = [dict(end=s["limits"]["max_tokens"], **s["compile"]["route"])]
    s["runtime"]["ablation"]["borrow"] = False
    return s


def rows(w, mode, stamp, before):
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    jobs = [
        (r, b, ds.job(b, r)[0])
        for r in dists
        if (r == "natural") == (mode == "internal")
        for b in batches
    ]
    e = setup(ds, mode, "L0" if before else "frozen", "prod", max(j["layers"] for _, _, j in jobs))
    s = e.artifact.schedule
    if not before:
        original = frozen(w, mode, "frozen")
        assert all(s[k] == original[k] for k in ("compile", "runtime"))
    assert s["compile"]["kernel"]["max_parts"] <= 2
    keys = (
        "id owner projection expert block begin end rows pages count offset cost width "
        "first_parts last_parts states strategy page stop blocks part token_rows"
    ).split()
    for r, b, j in jobs:
        file = f"{w}-{r}-{b}.pt"
        dest = ROOT / "comparison" / file
        if dest.exists():
            continue
        data = tensor(j["data"])
        calls, _, args = bindings(e, data, j["layers"])
        plan = e.dump_plan(b, args)
        leases = torch.tensor([[lease[k] for k in keys] for lease in plan["leases"]])
        if not before:
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                ref = torch.load(
                    Path(os.environ["PREVIOUS"]) / "comparison" / file, weights_only=True
                )
            assert ref["stamp"]["uuid"] == stamp["uuid"] and not ref["stamp"]["dirty"]
            assert torch.equal(ref["leases"], leases), (file, "owner, price or cuts")
        errors = []
        outputs = []
        for i, call in enumerate(calls):
            raw = call()
            out = raw if isinstance(raw, tuple) else (raw,)
            out = tuple(z.cpu() for z in out)
            if before:
                outputs.append(out)
            else:
                assert all(
                    torch.equal(x, y) for x, y in zip(ref["outputs"][i], out, strict=True)
                ), (file, i)
            if not i:
                _, err = admit(e, data, raw, ds, tensor(ds.state(0)))
                errors.append(err)
        if before:
            torch.save(dict(stamp=stamp, leases=leases, outputs=outputs), dest)
        else:
            yield dict(
                stamp=stamp,
                reference=ref["stamp"],
                w=w,
                mode=mode,
                route=r,
                b=b,
                layers=len(calls),
                bits_equal=True,
                leases=len(leases),
                max_abs=errors[0],
                schedule=s,
            )
        print(w, r, b, len(calls), len(leases), flush=True)


if sys.argv[1] == "build":
    build.schedule = frozen
    sys.argv[1:] = ["W1,W2,W3,W4,W5", "internal,external", "frozen", "prod"]
    build.main()
else:
    env.require_idle(0)
    stamp = env.stamp()
    stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
    assert not stamp["dirty"]
    before = sys.argv[1] == "before"
    with (
        torch.no_grad(),
        torch.cuda.stream(torch.cuda.Stream()),
        gzip.open(ROOT / "bitwise.jsonl.gz", "wt") as f,
    ):
        for w in ("W1", "W2", "W3", "W4", "W5"):
            for mode in ("external", "internal"):
                for row in rows(w, mode, stamp, before):
                    print(json.dumps(row), file=f)
                torch.cuda.empty_cache()
