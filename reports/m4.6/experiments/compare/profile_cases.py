"""Profile default and manual execution with E4 inputs outside the timed ABBA rounds."""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import median

import jacquard as jq
import torch
from compare.run import LENGTHS, Dataset
from compare.workloads import ROOT, SPECS, transfer
from jqbench import engines, env, trace
from schedules.sweep import ROUTES, TRACE_OPTIONS


def sample(engine, data, bucket):
    valid = torch.tensor(len(data["x"]), device="cuda", dtype=torch.int32)

    def pad(t, fill):
        return torch.nn.functional.pad(t, (0, 0, 0, bucket - len(t)), value=fill)

    x = pad(data["x"], 0)
    if "ids" in data:
        call = partial(
            engine.forward_routed, 0, x, pad(data["ids"], -1), pad(data["weights"], 0), valid
        )
    else:
        call = partial(engine.forward, 0, x, valid)
    manifest = engine.artifact.manifest
    kernel = manifest["kernels"][manifest["buckets"].index(bucket)]
    role = next(r["name"] for r in kernel["roles"] if r["kind"] == "compute")
    for _ in range(5):
        call()
    rows = []
    for _ in range(3):
        call()
        records = engine.read_trace()
        summary = trace.summarize(records, manifest)
        r = {
            k: summary[k]
            for k in (
                "operand_wait",
                "weight_wait",
                "act_wait",
                "fill",
                "span_ns",
                "tail_ns",
                "imbalance",
            )
        }
        r["event_wait"] = summary["roles"][role]["wait_event_fraction"]
        marks = {}
        for item in manifest["markers"]:
            ts = records["t_begin"][records["kind"] == item["id"]]
            if len(ts):
                marks[item["name"]] = int(ts.min())
        r["plan_ns"] = marks["plan_done"] - marks["ids_visible"]
        r["first_expert_ns"] = summary["first_expert_ns"] - marks["entry"]
        rows.append(r)
    return {k: median(a[k] for a in rows) for k in rows[0]}


def profile(key, cache, folder, manual):
    dataset = Dataset(key, cache, 919)
    stamp = env.stamp()
    assert not stamp["dirty"]
    state = torch.load(dataset.state(0), map_location="cuda", weights_only=True)
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    kind = "manual" if manual else "trace"
    with (folder / f"{key}_{kind}.jsonl").open("w") as out, torch.cuda.stream(stream):
        print(json.dumps(dict(stamp=stamp, seed=919)), file=out)
        for mode in ("external", "internal"):
            spec = engines.routed(dataset.spec, mode)

            def build(spec, cfg=None, state=state):
                artifact = jq.compile(
                    spec, trace=True, policy_overrides=TRACE_OPTIONS, schedule=cfg
                )
                engine = jq.Engine(artifact)
                engine.set_layer(
                    0, {w["name"]: state[w["param"]] for w in artifact.manifest["weights"]}
                )
                return engine

            if not manual:
                engine = build(spec)
            for dist in ROUTES:
                if (dist == "natural") != (mode == "internal"):
                    continue
                for b in LENGTHS:
                    if manual:
                        sources = dict.fromkeys((dist, "natural"))
                        for source in sources:
                            path = ROOT / "bench/schedules" / key / f"b{b}_{source}.json"
                            if not path.exists():
                                continue
                            cfg = transfer(json.loads(path.read_text()), dist)
                            engine = build(replace(spec, buckets=(b,)), {"all": cfg})
                            job, _ = dataset.job(b, dist, check=True)
                            data = torch.load(job["data"], map_location="cuda", weights_only=True)
                            row = sample(engine, data, b)
                            print(
                                json.dumps(
                                    dict(b=b, dist=dist, source=source, **row), allow_nan=False
                                ),
                                file=out,
                                flush=True,
                            )
                            del engine
                        continue
                    job, _ = dataset.job(b, dist, check=True)
                    data = torch.load(job["data"], map_location="cuda", weights_only=True)
                    row = sample(engine, data, job["bucket"])
                    print(
                        json.dumps(dict(b=b, dist=dist, **row), allow_nan=False),
                        file=out,
                        flush=True,
                    )
                print(key, dist, flush=True)
            if not manual:
                del engine


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--cache", type=Path, required=True)
parser.add_argument("--workloads", nargs="+", choices=SPECS, default=list(SPECS))
parser.add_argument("--manual", action="store_true")
args = parser.parse_args()
env.require_idle(0)
args.out.mkdir(exist_ok=True, parents=True)
with torch.no_grad():
    for key in args.workloads:
        profile(key, args.cache, args.out, args.manual)
