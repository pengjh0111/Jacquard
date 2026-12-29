"""Measure normal, timestamp-only and per-warp observation on the same job."""

import argparse
import tempfile
from functools import partial
from pathlib import Path

import jacquard as jq
import torch
from archive import serial, write_once
from compare import admission, run
from compare import observations as obs
from compare.descriptors import freeze, specialize
from compare.diagnostics.resources import inspect
from compare.diagnostics.timeline import Recorder
from evidence import require
from jqbench.engines import routed
from jqbench.timing import time_calls
from matrix import SMOKE, patch

CASES = (*SMOKE, ("W3", "hot:8", 1024))


def capture(path, ds, job, method, mode, base, stamp):
    data = torch.load(job["data"], map_location="cuda", weights_only=True)
    valid = torch.tensor(len(data["x"]), dtype=torch.int32, device="cuda")
    n = job["layers"]
    root = path / method
    root.mkdir()
    meta = dict(stamp=stamp, method=method, identity=obs.identity(method, data))
    meta["splits"] = next(
        r["splits"] for r in base.schedule["compile"]["route"] if len(data["x"]) <= r["end"]
    )
    states = [
        torch.load(p, weights_only=True, map_location="cpu", mmap=True) for p in job["states"]
    ]
    meta["identity"]["weights"] = [obs.inputs(s) for s in states]

    def bind(engine, record):
        for layer, state in enumerate(states):
            engine.set_layer(
                layer, {e["name"]: state[e["param"]].cuda() for e in base.manifest["weights"]}
            )

    def make(trace):
        if method == "jq-f0":
            record = {}
            artifact, engine, refresh = freeze(
                base, dict(job, timeline=trace, graph_outputs=True), data, bind, record
            )
            if trace:
                require(meta["descriptor"] == record["descriptor"], "timing descriptors changed")
            else:
                meta.update(record)
        else:
            retain = stamp.get("retain", False)
            cyclic = stamp.get("cyclic", 0)
            artifact = (
                specialize(
                    base.dir,
                    None,
                    timeline=trace,
                    retain=retain,
                    cyclic=cyclic,
                    release=stamp.get("release"),
                    source_log=trace and "activation" in stamp,
                    common=path.parent.parent / "cuts-0" if cyclic else None,
                )
                if retain or trace or cyclic or "release" in stamp
                else base
            )
            engine = jq.Engine(artifact, num_layers=n)
            bind(engine, True)
            refresh = None
        return artifact, engine, refresh

    main, ordinary, change = make(False)
    detailed, engine, _ = make(True)
    (kernel,) = detailed.manifest["kernels"]
    recorder = Recorder(kernel)
    meta["capacity"] = recorder.capacity
    meta["warps"] = recorder.warps
    meta["artifacts"] = []
    for art, e in ((main, ordinary), (detailed, engine)):
        (k,) = art.manifest["kernels"]
        meta["artifacts"].append(
            dict(
                record=obs.artifact_record(art, e, meta.get("descriptor")),
                physical=inspect(art.dir, k["name"], k["threads"], k["smem_bytes"]),
            )
        )
    args = (data["x"], valid)
    if mode == "internal":
        normal = [partial(ordinary.forward, i, *args) for i in range(n)]
    else:
        normal = [
            partial(ordinary.forward_routed, i, data["x"], data["ids"], data["weights"], valid)
            for i in range(n)
        ]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        output = Path(tmp) / "graph.pt"
        nodes = [] if {"probe", "retain", "release", "storage"} & stamp.keys() else None
        obs.graph_outputs(normal, data, str(output), change, node_log=nodes)
        if nodes is not None:
            meta["nodes"] = nodes
        meta["errors"] = admission.evaluate(job, ds.spec, meta, output)

    def watches(e, ts):
        return [
            partial(e.observe, i, *args, ts, data.get("ids"), data.get("weights")) for i in range(n)
        ]

    light = watches(ordinary, torch.empty((recorder.grid, 9), device="cuda", dtype=torch.int64))
    detail = watches(engine, recorder.stamps)
    meta["traces"] = []
    for layer, call in enumerate(detail):
        result = call()
        y = obs.tensor(result[0])["sha256"]
        ids = obs.tensor(result[1])["sha256"]
        if "activation" in stamp:
            require(result[1].dtype == torch.int32, "activation trace expects int32 IDs")
            meta.setdefault("routes", []).append(result[1].cpu().tolist())
        expected = next(r for r in meta["errors"] if r["index"] == [0, 0, layer])
        require(y == expected["output"] and ids == expected["ids"], "timing output differs")
        file = root / f"layer-{layer}.npz"
        counts, _, events = recorder.save(file)
        meta["traces"].append(
            dict(
                layer=layer,
                output=y,
                ids=ids,
                events=len(events),
                maximum=int(counts.max()),
                digest=obs.sha(file.read_bytes()),
            )
        )
        print(method, layer, len(events), int(counts.max()))
    meta["timing"] = [
        time_calls(calls * 2, raw=True) for calls in (normal, light, detail, detail, light, normal)
    ]
    write_once(root / "observation.json", serial(meta))
    return normal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--index", type=int, choices=range(len(CASES)), required=True)
    parser.add_argument("--arm", choices=("jq-f0", "jq-f1", "jq-f2", "all"), default="all")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run.env.require_idle(0)
    stamp = run.env.stamp() | dict(
        uuid=str(torch.cuda.get_device_properties(0).uuid), key=CASES[args.index], seed=919
    )
    require(args.pilot or not stamp["dirty"], "dirty timeline")
    folder = args.out
    require(
        folder.is_absolute() and not folder.resolve().is_relative_to(run.ROOT), "scratch directory"
    )
    folder.mkdir()
    w, route, b = CASES[args.index]
    ds = run.Dataset(w, folder / "inputs", 919)
    mode = "internal" if route == "natural" else "external"
    job, _ = ds.job(b, route)
    for name in ("jq-f1", "jq-f0", "jq-f2") if args.arm == "all" else (args.arm,):
        base = jq.prepare(routed(ds.spec, mode), cache=folder / "images", schedule=patch(name))
        capture(folder, ds, job, name, mode, base, stamp)


if __name__ == "__main__":
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        main()
