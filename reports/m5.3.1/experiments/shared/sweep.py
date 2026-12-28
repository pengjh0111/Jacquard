"""Change the static price only, without rebuilding or instrumenting the timed kernel."""

import gzip
import json
import sys
import tempfile
from functools import partial
from pathlib import Path
from statistics import median

import jacquard as jq
import torch
from compare import admission
from compare import observations as obs
from compare.run import Dataset, clocks
from jacquard.tools.plancheck import check
from jqbench import env
from jqbench.engines import routed
from jqbench.timing import time_calls

SEED = 7301
BATCH = (1, 4, 16, 64, 256, 1024)
DOMAIN = (
    "projection expert block begin end count offset rows blocks pages page stop part "
    "first_parts last_parts states width token_rows strategy"
).split()


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def dump(engine, data, valid, layer, first):
    args = dict(hidden=data["x"], valid_tokens=valid, layer=layer)
    if "ids" in data:
        args.update(topk_ids=data["ids"], topk_weights=data["weights"])
    plan = engine.dump_plan(len(data["x"]), args)
    check(plan)
    limits = engine.artifact.schedule["limits"]
    d = {}
    shared = []
    for r in plan["leases"]:
        key = tuple(r[k] for k in DOMAIN)
        require(key not in d and r["owner"] == r["executor"], "duplicate work or migration")
        d[key] = r["owner"]
        if r["expert"] == limits["experts"]:
            p = r["projection"]
            pages = limits["shared_intermediate" if p else "hidden"] // plan["page_k"][p]
            require(
                r["strategy"] == 0 and r["cost"] == pages * first[p] + first[p + 2],
                "wrong shared price",
            )
            shared.append((p, r["cost"], r["owner"]))
    require(shared and d, "missing static work")
    return d, sorted(shared), obs.tensor(plan["output"])["sha256"]


def run_entry(root: Path, stamp: dict, ds: Dataset, mode: str, routes: tuple) -> None:
    jobs = {(r, b): ds.job(b, r)[0] for r in routes for b in BATCH}
    artifact = jq.prepare(routed(ds.spec, mode))
    doc = artifact.schedule
    c, lim = doc["compile"], doc["limits"]
    require(
        doc["schema"] == 9 and len(c["entries"]) == 1 and c["dispatch"] == "direct",
        "expected one v9 Direct entry",
    )
    n = max(job["layers"] for job in jobs.values())
    engines = [jq.Engine(artifact, num_layers=n) for _ in range(2)]
    weights = []
    for i in range(n):
        state = torch.load(ds.state(i), map_location="cuda", weights_only=True)
        weights.append(obs.inputs(state))
        for engine in engines:
            engine.set_layer(
                i, {w["name"]: state[w["param"]] for w in artifact.manifest["weights"]}
            )
        del state
    provenance = obs.artifact_record(artifact, engines[1])
    pos = (
        12
        + c["kernel"]["threads"] // 32
        + 2 * (lim["workers"] - c["controllers"])
        + lim["max_tokens"]
        + 1
    )
    original = engines[1]._table.view(torch.int32).clone()
    for index, ((route, b), job) in enumerate(jobs.items()):
        data = torch.load(job["data"], map_location="cuda", weights_only=True)
        valid = torch.tensor(b, dtype=torch.int32, device="cuda")
        old = original.clone()
        # Slot zero is the static row only. Copy the four service words, never a cut or layout.
        old[pos + 1 : pos + 5].copy_(original[pos + 6 * b + 1 : pos + 6 * b + 5])
        engines[0]._table.view(torch.int32).copy_(old)
        views = [t[pos + 1 : pos + 5].tolist() for t in (old, original)]
        require(views[0] != views[1], "inactive price intervention")
        meta = dict(
            identity=dict(inputs=obs.inputs(data), weights=weights[: job["layers"]]),
            splits=next(r["splits"] for r in c["route"] if b <= r["end"]),
        )
        calls = []
        errors = []
        hashes = []
        for e, expected in zip(engines, (old, original), strict=True):
            require(torch.equal(e._table.view(torch.int32), expected), "changed runtime bytes")
            hashes.append(obs.tensor(e._table)["sha256"])
            if mode == "internal":
                call = [partial(e.forward, i, data["x"], valid) for i in range(job["layers"])]
            else:
                call = [
                    partial(e.forward_routed, i, data["x"], data["ids"], data["weights"], valid)
                    for i in range(job["layers"])
                ]
            calls.append(call * 2)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                path = Path(tmp) / "graph.pt"
                obs.graph_outputs(call, data, str(path))
                errors.append(admission.evaluate(job, ds.spec, meta, path))
        require(errors[0] == errors[1], "different graph results")
        rotations = []
        for layer in range(job["layers"]):
            a, s, y = dump(engines[0], data, valid, layer, views[0])
            z, t, v = dump(engines[1], data, valid, layer, views[1])
            require(
                a.keys() == z.keys()
                and y == v == next(r["output"] for r in errors[0] if r["index"] == [0, 0, layer]),
                "work or output changed",
            )
            require(
                [(p, w) for p, _, w in s] == [(p, w) for p, _, w in t], "static placement changed"
            )
            keys = sorted(a)
            rotations.append(
                dict(
                    layer=layer,
                    output=y,
                    units=obs.sha(json.dumps(keys).encode()),
                    shared=[s, t],
                    routed=[(a[k], z[k]) for k in keys if k[1] != lim["experts"]],
                )
            )
        attempts = []
        for _ in range(2):
            before = clocks()
            runs = [time_calls(calls[i], raw=True) for i in (0, 1, 1, 0)]
            drift = [
                abs(median(runs[3 - j]["samples_us"]) / median(runs[j]["samples_us"]) - 1)
                for j in range(2)
            ]
            attempts.append(dict(before=before, after=clocks(), runs=runs, drift=drift))
            if max(drift) <= 0.03:
                break
        result = dict(
            stamp=stamp,
            route=route,
            b=b,
            mode=mode,
            identity=meta,
            artifact=provenance,
            table_hashes=hashes,
            prices=views,
            position=pos,
            rotations=rotations,
            errors=errors,
            attempts=attempts,
        )
        with gzip.open(root / f"{mode}-{index:02d}.json.gz", "xb") as f:
            f.write(json.dumps(result, allow_nan=False, separators=(",", ":")).encode())
        print(route, b, len(rotations), len(attempts), flush=True)


def main() -> None:
    out = Path(sys.argv[1])
    require(
        out.is_absolute() and not out.exists() and not out.resolve().is_relative_to(Path.cwd()),
        "fresh scratch directory required",
    )
    out.mkdir()
    env.require_idle(0)
    stamp = env.stamp() | dict(
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        seed=SEED,
        driver=obs.sha(Path(__file__).read_bytes()),
        extension=obs.sha(Path(jq._C.__file__).read_bytes()),
    )
    require(not stamp["dirty"], "dirty executable")
    ds = Dataset("W5", out / "data", SEED)
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        run_entry(out, stamp, ds, "internal", ("natural",))
        run_entry(out, stamp, ds, "external", ("uniform", "zipf:1.2", "hot:8"))


if __name__ == "__main__":
    main()
