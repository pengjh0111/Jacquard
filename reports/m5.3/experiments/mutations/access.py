"""Re-lower independent access mutations from a single TileView snapshot."""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from collect import ROOT, Dataset, bindings, env, setup, tensor
from jacquard.tools.plancheck import check
from measure_core import admit
from verify import binary, opt

import build


def rebind(w, m):
    seed = build.path(w, m, "seed", "trace")
    src = next((seed / "ir").glob("07-*.mlir")).read_text()

    def rewrite(a, b):
        assert src.count(a) == 1, a
        return src.replace(a, b)

    paths = {}
    replacements = {
        "sliced": src,
        "whole": rewrite(r"\22slice\22", r"\22full\22"),
        "indirect": rewrite(r"\22strategy\22: \22auto\22", r"\22strategy\22: \22stream\22"),
    }
    with ThreadPoolExecutor(3) as pool:
        jobs = []
        for key, text in replacements.items():
            dest = build.path(w, m, key, "trace")
            paths[key] = dest
            dest.mkdir(parents=True, exist_ok=True)
            file = dest / "variant.mlir"
            file.write_text(text)
            subprocess.run(
                [
                    opt,
                    file,
                    "--jq-tile-to-warp",
                    "--jq-warp-workers",
                    "--jq-warp-to-sched=trace=true",
                    f"--jq-emit-cuda=out-dir={dest}",
                    "-o",
                    dest / "out.mlir",
                ],
                check=True,
            )
            jobs.append(pool.submit(binary, dest))
        for job in jobs:
            job.result()
    assert (paths["sliced"] / "runtime.bin").read_bytes() == (
        paths["whole"] / "runtime.bin"
    ).read_bytes()
    assert (paths["sliced"] / "runtime.bin").read_bytes() != (
        paths["indirect"] / "runtime.bin"
    ).read_bytes()
    assert (paths["sliced"] / "kernel.cu").read_bytes() == (
        paths["indirect"] / "kernel.cu"
    ).read_bytes()
    return paths


def observe(w, m, r, n):
    doc = dict(stamp=stamp, w=w, mode=m, r=r, b=n, observations={})
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    data = tensor(ds.job(n, r)[0]["data"])
    first = None
    for key, path in rebind(w, m).items():
        engine = setup(ds, m, key, "trace", 1)
        calls, _, args = bindings(engine, data, 1)
        out, error = admit(engine, data, calls[0](), ds, tensor(ds.state(0)))
        plan = engine.dump_plan(n, args)
        check(plan)
        assert torch.equal(out, plan["output"])
        domain = [
            [
                lease[f]
                for f in (
                    "expert",
                    "projection",
                    "begin",
                    "end",
                    "page",
                    "stop",
                    "owner",
                    "executor",
                )
            ]
            for lease in plan["leases"]
        ]
        if first is None:
            first = (out, domain, plan["ids"])
        assert torch.equal(out, first[0]) and plan["ids"] == first[2]
        if key == "whole":
            assert domain == first[1]
        pack = [i for i, t in enumerate(plan["pack_ns"]) if t]
        assert bool(pack) == (key != "indirect")
        published = [[i, t] for i, t in enumerate(plan["hidden_ns"]) if t]
        assert (plan["hidden_stride"] == 1) == (key == "whole")
        trace = engine.read_trace()
        s = engine.artifact.schedule
        doc["observations"][key] = dict(
            error=error,
            hidden=s["compile"]["hidden"],
            access=s["runtime"]["ablation"]["strategy"],
            pack=pack,
            hidden_stride=plan["hidden_stride"],
            keys=len(published),
            sample=published[:6],
            lease_count=len(domain),
            domain_equal=domain == first[1],
            ids_equal=True,
            output_equal=True,
            chains=int((trace["kind"] == 5).sum()),
            feed=int((trace["kind"] == 4).sum()),
            config=[
                x
                for x in (path / "kernel.cu").read_text().splitlines()
                if "int bandWords" in x or "int logStride" in x
            ],
        )
        print(w, key, len(pack), len(published), flush=True)
    (ROOT / f"{w}-access.json").write_text(json.dumps(doc, indent=2))


env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    observe("W1", "external", "uniform", 4)
    observe("W5", "internal", "natural", 16)
