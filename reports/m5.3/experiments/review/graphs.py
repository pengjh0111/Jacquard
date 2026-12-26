"""Check actual graph outputs of the top peer and both native revisions on release inputs."""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from compare.baselines.frameworks import prepare
from compare.workloads import SPECS
from jqbench import env

task = sys.argv[1].removeprefix("cuts-")
cuts = task != sys.argv[1]
dest = Path(os.environ["OUT"])
seed = 7301
cache = Path(os.environ["JQ_CACHE"])
src = Path(os.environ["E"]).parent / "results"
rows = list(csv.DictReader((src / "release.csv").open()))
assert len(rows) == 300
env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=seed, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
if task == "base":
    assert stamp["commit"] == rows[0]["original"]
else:
    assert stamp["commit"] == rows[0]["commit"]


def load(path):
    return torch.load(path, map_location="cuda", mmap=True, weights_only=True)


def hash_file(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def path(w, b, r, t):
    return dest / f"{w}_{b}_{r}_{t}.pt"


def inspect(plan, base):
    from jacquard.tools.plancheck import check

    check(plan)
    units = []
    fields = (
        "expert projection page stop part first_parts blocks width states token_rows strategy"
    ).split()
    for lease in plan["leases"]:
        assert lease["first_parts"] == lease["last_parts"]
        row = tuple(lease[k] for k in fields)
        for unit in range(lease["begin"], lease["end"]):
            units.append((unit, *row))
    digest = hashlib.sha256(json.dumps([plan["page_k"], sorted(units)]).encode()).hexdigest()
    same = torch.equal(plan["output"].view(torch.uint8), base[0].view(torch.uint8))
    if len(base) > 1:
        assert plan["ids"] == base[1].tolist()
    if task == "base":
        assert same
    return dict(
        domain=digest,
        units=len(units),
        max_parts=max(x["first_parts"] for x in plan["leases"]),
        equal_to_old_graph=same,
    )


def check(w, mode, subset):
    import jacquard as jq
    from checks import assert_close_to_reference
    from jacquard import reference

    spec = jq.MoESpec.from_json(SPECS[w])
    layers = max(int(r["layers"]) for r in subset)
    source = Path(os.environ["JQ_DIAG"]) / "art" / w / mode / "L0" / "prod"
    art = jq.Artifact(source, json.loads((source / "manifest.json").read_text()))
    engine = jq.Engine(art, num_layers=layers)
    hashes = {k: hash_file(source / k) for k in ("schedule.json", "runtime.bin", "kernel.cubin")}
    states = [load(cache / w / str(seed) / f"layer{i}.pt") for i in range(layers)]
    for i, state in enumerate(states):
        engine.set_layer(i, {v["name"]: state[v["param"]] for v in art.manifest["weights"]})
    for row in subset:
        b, r, n = int(row["b"]), row["route"], int(row["layers"])
        internal = r == "natural"
        inputs = cache / w / str(seed) / f"{b}_{r}.pt"
        d = load(inputs)
        x = d["x"]
        valid = torch.tensor(b, dtype=torch.int32, device="cuda")

        if cuts:
            args = dict(hidden=x, valid_tokens=valid)
            if not internal:
                args.update(topk_ids=d["ids"], topk_weights=d["weights"])
            old = load(path(w, b, r, "base"))
            domains = [inspect(engine.dump_plan(b, dict(args, layer=i)), old[i]) for i in range(n)]
            print(
                json.dumps(
                    dict(
                        stamp=stamp,
                        w=w,
                        b=b,
                        r=r,
                        layers=n,
                        hashes=hashes,
                        domains=domains,
                    )
                ),
                flush=True,
            )
            continue

        def invoke(i, internal=internal, x=x, valid=valid, d=d):
            if internal:
                return engine.forward(i, x, valid)
            return (engine.forward_routed(i, x, d["ids"], d["weights"], valid),)

        for i in range(n):
            invoke(i)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs = [invoke(i) for _ in range(2) for i in range(n)]
        graph.replay()
        first = [tuple(t.clone() for t in values) for values in outputs[:n]]
        graph.replay()
        for j, values in enumerate(outputs):
            assert all(torch.equal(t, v) for t, v in zip(first[j % n], values, strict=True))
        if task == "base":
            torch.save([tuple(t.cpu() for t in z) for z in first], path(w, b, r, "base"))
            print(
                json.dumps(dict(stamp=stamp, w=w, b=b, r=r, layers=n, hashes=hashes)),
                flush=True,
            )
            continue
        previous = load(path(w, b, r, "base"))
        peer = load(path(w, b, r, "peer"))

        def evaluate(state, values, splits, internal=internal, x=x, d=d, b=b):
            if internal:
                out, ids, weights = values
                flags, scores = reference.router_validity(
                    ids,
                    weights,
                    x,
                    state["jq_w_router"],
                    spec.routing.logits_dtype,
                    spec.routing.renorm,
                    splits=splits,
                )
            else:
                out = values[0]
                ids, weights = d["ids"], d["weights"]
                flags = scores = torch.ones(b, dtype=torch.bool, device="cuda")
            ref = reference.moe_experts(
                x,
                ids,
                weights,
                state["jq_w13"],
                state["jq_w2"],
                state.get("jq_ws13"),
                state.get("jq_ws2"),
            )
            flags = flags & scores
            err = None
            try:
                assert_close_to_reference(out[flags], ref[flags], spec.dtype)
            except AssertionError as exc:
                err = str(exc)[:180]
            return dict(
                legal=int(flags.sum()),
                error=err,
                max_abs=float((out.float() - ref.float()).abs().max()),
            )

        evidence = []
        for i in range(n):
            s = states[i]
            splits = next(v["splits"] for v in art.schedule["compile"]["route"] if b <= v["end"])
            old_splits = next(
                v["splits"]
                for v in json.loads(
                    (
                        Path(os.environ["PREVIOUS"]) / "art" / w / mode / "L0/prod/schedule.json"
                    ).read_text()
                )["compile"]["route"]
                if b <= v["end"]
            )
            data = dict(
                old=evaluate(s, previous[i], old_splits),
                new=evaluate(s, first[i], splits),
                peer=evaluate(s, peer[i], 1),
                routes_equal=all(
                    torch.equal(u, v) for u, v in zip(previous[i][1:], first[i][1:], strict=True)
                ),
                bits_equal=torch.equal(
                    first[i][0].view(torch.uint8), previous[i][0].view(torch.uint8)
                ),
            )
            evidence.append(data)
        print(
            json.dumps(
                dict(
                    stamp=stamp,
                    w=w,
                    b=b,
                    r=r,
                    peer=row["peer"],
                    layers=n,
                    checks=evidence,
                    hashes=hashes,
                    input_hash=hash_file(inputs),
                ),
                allow_nan=False,
            ),
            flush=True,
        )


def capture_peer(w, subset):
    dev = cache / w / str(seed)
    states = [load(dev / f"layer{i}.pt") for i in range(max(int(r["layers"]) for r in subset))]
    routing = json.loads(SPECS[w].read_text())["routing"]
    for row in subset:
        b, r, n = int(row["b"]), row["route"], int(row["layers"])
        d = load(dev / f"{b}_{r}.pt")
        meta = {"source": "native"}
        calls = []
        for s in states[:n]:
            f, _ = prepare(row["peer"], d["x"], d.get("ids"), d.get("weights"), s, routing, meta)
            calls.append(f)
        assert meta["source"] == row["source"]
        for call in calls:
            call()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            results = [f() for f in calls * 2]
        graph.replay()
        graph.replay()
        torch.save([tuple(v.cpu() for v in y) for y in results[:n]], path(w, b, r, "peer"))
        print(
            json.dumps(dict(stamp=stamp, w=w, r=r, b=b, peer=row["peer"], layers=n, meta=meta)),
            flush=True,
        )


with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for w in SPECS:
        for mode in ["external", "internal"]:
            subset = [
                r for r in rows if r["w"] == w and (r["route"] == "natural") == (mode == "internal")
            ]
            if task in ("vllm", "sglang"):
                subset = [r for r in subset if r["peer"].startswith(task + "-")]
                if subset:
                    capture_peer(w, subset)
            else:
                assert task in ("base", "final")
                check(w, mode, subset)
            torch.cuda.empty_cache()
