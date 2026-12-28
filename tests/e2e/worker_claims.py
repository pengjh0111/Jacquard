"""Audit one invocation per typed supply and permission change."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import jacquard as jq
import torch
from compare.workloads import SPECS
from jacquard import driver
from jacquard.runtime import weights_from_block
from jacquard.tools.plancheck import check
from jqbench import env
from test_plan_matrix import prepare
from typed_access import digest, require


def trial(directory: Path, mode: str, block, b: int, route: str) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text())
    artifact = driver.Artifact(directory, manifest)
    engine = jq.Engine(artifact)
    engine.set_layer(0, weights_from_block(block, manifest))
    _, args, _, expected = prepare(({mode: engine}, block), torch.device("cuda:0"), b, route)
    plan = engine.dump_plan(b, args)
    check(plan)
    out = plan.pop("output")
    require(torch.equal(out, expected), "logged output differs from normal invocation")
    trace = engine.read_trace()
    schedule = artifact.schedule
    words = engine._table.view(torch.int32).cpu().tolist()
    count = schedule["compile"]["kernel"]["threads"] // 32
    masks = words[12 : 12 + count]
    enabled = schedule["compile"]["combine_groups"]
    require(
        all(bool(v & 64) == bool(enabled[i // 4]) for i, v in enumerate(masks)),
        "encoded permission",
    )
    claims, done, joined = (trace[trace["kind"] == k] for k in (18, 6, 19))
    require(len(claims) == len(done) == len(joined) > 0, "missing claim boundary")
    for name in ("sm", "warp", "lease", "block", "row", "expert"):
        require((claims[name] == done[name]).all() and (done[name] == joined[name]).all(), name)
    require(
        (claims["t_end"] <= done["t_end"]).all() and (done["t_end"] <= joined["t_begin"]).all(),
        "claim order",
    )
    require(
        all(
            masks[int(t["warp"])] == t["variant"] and t["variant"] & 64 and t["executors"] == 4
            for t in claims
        ),
        "unauthorized claim",
    )
    feeds, chains = (trace[trace["kind"] == k] for k in (4, 5))
    require(len(feeds) == int(chains["delegated"].sum()), "feed count")
    require((len(feeds) > 0) == (directory.name == "delegate"), "wrong provider")
    if directory.name.startswith("group"):
        require(set((done["warp"] // 4).tolist()) == {int(directory.name[-1])}, "group selection")
    plan["hidden_ns"] = {i: v for i, v in enumerate(plan["hidden_ns"]) if v}
    return dict(
        inputs={k: digest(v.reshape(-1)) for k, v in args.items()},
        stage08=[
            s.strip()
            for s in (directory / "input.mlir").read_text().splitlines()
            if s.strip().startswith(("warp.mode", "warp.worktype"))
        ],
        schedule=schedule,
        resources=manifest["kernels"],
        masks=masks,
        files={
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("input.mlir", "kernel.cu", "kernel.cubin", "runtime.bin", "schedule.json")
        },
        output=digest(out),
        plan=plan,
        counts=dict(chains=len(chains), feeds=len(feeds), combines=len(done)),
        fields=list(trace.dtype.names),
        trace=trace.tolist(),
    )


def main(root: Path) -> None:
    env.require_idle(0)
    stamp = env.stamp() | dict(uuid=str(torch.cuda.get_device_properties(0).uuid), seed=919)
    for w, mode, b, route in [("W1", "external", 4, "uniform"), ("W5", "internal", 16, "natural")]:
        spec = jq.MoESpec.from_json(SPECS[w])
        block = jq.JqMoEBlock.random(spec, torch.device("cuda:0"), seed=919)
        path = root / w
        baseline = None
        for arm in ("self", "delegate", "group0", "group1"):
            torch.manual_seed(919)
            data = trial(path / arm, mode, block, b, route)
            if baseline is None:
                baseline = data
            require(baseline["inputs"] == data["inputs"], "input identity")
            if arm.startswith("group"):
                require(baseline["output"] == data["output"], "permission changed output")
            print(w, arm, data["counts"], flush=True)
            with gzip.open(path / (arm + ".json.gz"), "xt") as f:
                json.dump(
                    dict(
                        stamp=stamp,
                        w=w,
                        arm=arm,
                        b=b,
                        route=route,
                        rejection=(path / "rejection.txt").read_text(),
                        **data,
                    ),
                    f,
                    allow_nan=False,
                )
        del block, baseline


if __name__ == "__main__":
    with torch.no_grad():
        main(Path(sys.argv[1]))
