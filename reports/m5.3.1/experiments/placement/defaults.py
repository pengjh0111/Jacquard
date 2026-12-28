"""Observe both sides of the default W1 split transitions on routed Graph calls."""

import argparse
import hashlib
import lzma
import tempfile
from collections import Counter
from functools import partial
from pathlib import Path

from archive import serial, strict, write_once
from evidence import check_replays, digest, require
from matrix import WORKLOADS

SIZES = (*range(1, 81), 128, 256, 512, 700, 1024)


def verify(doc: dict, revision: str, *, pilot: bool = False) -> dict:
    stamp = doc["stamp"]
    require(
        stamp["commit"] == revision
        and stamp["pilot"] == pilot
        and (pilot or not stamp["dirty"])
        and stamp["seed"] == 919
        and stamp["uuid"],
        "default cut session",
    )
    require([row["b"] for row in doc["runs"]] == list(SIZES), "default cut population")
    record = doc["artifact"]
    require(
        record["resolved"]["compile"]["dispatch"] == "direct"
        and digest(record["files"]["kernel.cubin"])
        and digest(record["files"]["runtime.bin"]),
        "default cut artifact",
    )
    stats = []
    for row in doc["runs"]:
        b = row["b"]
        key = ("W1", "natural", b)
        layers = row["layers"]
        info = row["identity"]
        require(
            info["uuid"] == stamp["uuid"]
            and info["commit"] == revision
            and info["valid"] == b
            and len(layers) == len(info["weights"]) > 0,
            "default cut layers",
        )
        check_replays(row["errors"], info, key)
        split = []
        for i, layer in enumerate(layers):
            expected = next(r for r in row["errors"] if r["index"] == [0, 0, i])
            require(
                all(layer[k] == expected[k] for k in ("ids", "output"))
                and layer["epoch"] > 0
                and digest(layer["domain"])
                and layer["layer"] == i,
                "default cut binding",
            )
            counts = Counter()
            for phase, part, nparts, start, stop, total, units in layer["cuts"]:
                require(
                    phase in (0, 1)
                    and 0 <= part < nparts <= 2
                    and units > 0
                    and total * layer["pages"][phase] == WORKLOADS["W1"][phase]
                    and (start, stop) == (part * total // nparts, (part + 1) * total // nparts),
                    "default cut geometry",
                )
                counts[phase, nparts, part] += units
            require(
                all(
                    counts[p, 2, 0] == counts[p, 2, 1] and counts[p, 1, 0] + counts[p, 2, 0] > 0
                    for p in (0, 1)
                ),
                "default part coverage",
            )
            split.append([counts[p, 2, 1] for p in (0, 1)])
        stats.append(dict(b=b, split=split))
    transitions = []
    for left, right in zip(stats[:79], stats[1:80], strict=True):
        common = min(len(left["split"]), len(right["split"]))
        changes = [
            (i, p)
            for i in range(common)
            for p in (0, 1)
            if bool(left["split"][i][p]) != bool(right["split"][i][p])
        ]
        if changes:
            transitions.append([left["b"], right["b"], changes])
    return dict(transitions=transitions, counts=stats)


def boundaries(path: Path, revision: str) -> tuple:
    data = strict(lzma.decompress(path.read_bytes()))
    cuts = verify(data, revision)
    values = sorted({size for left, right, _ in cuts["transitions"] for size in (left, right)})
    require(values, "no split transitions in sweep")
    return values, data


def collect(path: Path, pilot: bool) -> None:
    import jacquard as jq
    import torch
    from compare import admission, run
    from compare import observations as obs
    from jacquard.tools.plancheck import check
    from jqbench.engines import routed

    run.env.require_idle(0)
    require(path.is_absolute() and not path.resolve().is_relative_to(run.ROOT), "external cut path")
    stamp = run.env.stamp() | dict(
        seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid), pilot=pilot
    )
    require(pilot or not stamp["dirty"], "dirty default cuts")
    path.mkdir()
    ds = run.Dataset("W1", path / "inputs", 919)
    jobs = {b: ds.job(b, "natural")[0] for b in SIZES}
    artifact = jq.prepare(routed(ds.spec, "internal"), cache=path / "compiled")
    count = max(j["layers"] for j in jobs.values())
    engine = jq.Engine(artifact, num_layers=count)
    weights = []
    for i in range(count):
        state = torch.load(ds.state(i), map_location="cuda", weights_only=True)
        weights.append(obs.inputs(state))
        engine.set_layer(i, {e["name"]: state[e["param"]] for e in artifact.manifest["weights"]})
        del state
    rows = []
    doc = dict(stamp=stamp, artifact=obs.artifact_record(artifact, engine), runs=rows)
    for b, job in jobs.items():
        n = job["layers"]
        data = torch.load(job["data"], map_location="cuda", weights_only=True)
        valid = torch.tensor(b, dtype=torch.int32, device="cuda")
        meta = dict(
            identity=obs.identity("jq-default", data) | dict(weights=weights[:n]),
            method="jq-default",
        )
        calls = [partial(engine.forward, i, data["x"], valid) for i in range(n)]
        with tempfile.TemporaryDirectory(dir=path) as tmp:
            dest = Path(tmp) / "graph.pt"
            obs.graph_outputs(calls, data, str(dest), None)
            meta["errors"] = admission.evaluate(job, ds.spec, meta, dest)
        snapshots = []
        for i in range(n):
            plan = engine.dump_plan(b, dict(hidden=data["x"], valid_tokens=valid, layer=i))
            check(plan)
            hist = Counter()
            for r in plan["leases"]:
                require(
                    r["first_parts"] == r["last_parts"] and r["executor"] == r["owner"],
                    "default split",
                )
                hist[
                    r["projection"], r["part"], r["first_parts"], r["page"], r["stop"], r["pages"]
                ] += r["end"] - r["begin"]
            snapshots.append(
                dict(
                    layer=i,
                    epoch=plan["generation"],
                    pages=plan["page_k"],
                    ids=obs.tensor(torch.tensor(plan["ids"], dtype=torch.int32))["sha256"],
                    output=obs.tensor(plan["output"])["sha256"],
                    domain=hashlib.sha256(serial(plan["leases"])).hexdigest(),
                    cuts=[[*key, value] for key, value in sorted(hist.items())],
                )
            )
        rows.append(dict(b=b, layers=snapshots, **meta))
        print(b, n, flush=True)
    print(verify(doc, stamp["commit"], pilot=pilot)["transitions"])
    write_once(path / "cuts.json.xz", lzma.compress(serial(doc)))


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        collect(args.out, args.pilot)
