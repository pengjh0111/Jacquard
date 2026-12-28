"""Isolate paired fragments on a common Queue image at each frame budget."""

import argparse
import base64
import tempfile
import zlib
from functools import partial
from pathlib import Path

import jacquard as jq
import torch
from archive import serial, write_once
from compare import admission, run
from compare import observations as obs
from compare.diagnostics.resources import inspect
from evidence import require
from jacquard import driver
from jacquard.tools.plancheck import check
from jqbench.engines import routed
from single_row.collect import paired


def compile_arm(prog, buckets, root, frames):
    options = {
        "compile": {
            "dispatch": "queue",
            "kernel": {"warpgroups": 2},
            "fragments": {"capacity": frames},
            "variants": [dict(family="row", N=n, S=i) for n in (8, 16) for i in (1, 2)],
            "pool": {"window": 2, "page_k": [64, 64]},
        },
        "runtime": {
            "phi": 0,
            "fragments": {"scan_limit": 1},
            "ablation": {"migrate": False, "borrow": False, "mode": "auto"},
        },
    }
    base = driver.compile(
        prog, buckets=buckets, schedule=options, out_dir=str(root / f"base-{frames}")
    )
    s = base.schedule
    built = s["compile"]
    for sharing in ("weight", "activation"):
        built["variants"].append(dict(family="share_" + sharing, N=8, S=1))
    built["modes"].append(dict(built["modes"][0], executors=["pair", "pair"]))
    for key in ("page_cost", "merge_cost", "chain_fixed", "up_source_cost", "mode", "feed"):
        del s["runtime"]["tables"][key]
    images = [
        driver.compile(
            prog,
            buckets=buckets,
            schedule=s,
            trace=trace,
            out_dir=str(root / f"pair-{frames}-{int(trace)}"),
        )
        for trace in (False, True)
    ]
    require(images[0].schedule == images[1].schedule, "trace changed pair schedule")
    return images


def probe(engine, diagnostic, job, ds, folder, data, valid, patch, weights):
    engine.set_runtime_schedule(patch)
    diagnostic.set_runtime_schedule(patch)
    resolved = engine.runtime_schedule()
    require(
        all(resolved["tables"][k] == v for k, v in patch["tables"].items()),
        "pair request differs from resolved schedule",
    )
    require(
        diagnostic.runtime_schedule() == resolved and torch.equal(engine._table, diagnostic._table),
        "pair image drift",
    )
    n = job["layers"]
    raw = engine._table.cpu().numpy().tobytes()
    result = dict(
        method="jq-f2",
        identity=obs.identity("jq-f2", data) | dict(weights=weights[:n]),
        request=patch,
        resolved=engine.runtime_schedule(),
        words=base64.b64encode(zlib.compress(raw)).decode(),
        digest=obs.sha(raw),
    )
    calls = [
        partial(engine.forward_routed, i, data["x"], data["ids"], data["weights"], valid)
        for i in range(n)
    ]
    with tempfile.TemporaryDirectory(dir=folder) as d:
        path = Path(d) / "graph.pt"
        nodes = []
        obs.graph_outputs(calls, data, str(path), None, node_log=nodes)
        result["nodes"] = nodes
        result["errors"] = admission.evaluate(job, ds.spec, result, path)
    layers = []
    for i in range(n):
        p = diagnostic.dump_plan(
            len(data["x"]),
            dict(
                layer=i,
                hidden=data["x"],
                topk_ids=data["ids"],
                topk_weights=data["weights"],
                valid_tokens=valid,
            ),
        )
        check(p)
        records = diagnostic.read_trace()
        items = records[(records["kind"] == 5) | (records["kind"] == 4)]
        fields = (
            "kind lease phase expert block row page pages variant sm warp executors delegated"
        ).split()
        packets = [[int(r[key]) for key in fields] for r in items]
        values = []
        for r in p["leases"]:
            values.append(
                [
                    r[k]
                    for k in (
                        "projection expert begin end count offset rows blocks page stop part "
                        "first_parts last_parts states width token_rows strategy "
                        "owner executor mode cost"
                    ).split()
                ]
            )
        layers.append(
            dict(
                layer=i,
                epoch=p["generation"],
                packets=packets,
                trace=obs.sha(records.tobytes()),
                transitions=int((records["kind"] == 14).sum()),
                switches=len(p["mode_changes"]),
                migrations=len(p["migrations"]),
                output=obs.tensor(p["output"])["sha256"],
                leases=values,
            )
        )
    result["layers"] = layers
    return result, calls


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    root = args.out
    require(root.is_absolute() and not root.resolve().is_relative_to(run.ROOT), "external output")
    run.env.require_idle(0)
    stamp = run.env.stamp() | dict(
        uuid=str(torch.cuda.get_device_properties(0).uuid), seed=919, pilot=args.pilot
    )
    require(args.pilot or not stamp["dirty"], "dirty pairing")
    root.mkdir()
    ds = run.Dataset("W1", root / "inputs", 919)
    spec = routed(ds.spec, "external")
    prog = driver.export(driver.JqMoEBlock.meta(spec))
    jobs = {
        b: ds.job(b, "hot:8")[0] for b in ([7, 65] if args.pilot else [1, 7, 8, 9, 16, 17, 65, 200])
    }
    n = max(job["layers"] for job in jobs.values())
    for frames in (1, 2):
        image, traced = compile_arm(prog, spec.buckets, root, frames)
        (kernel,) = image.manifest["kernels"]
        pair = [jq.Engine(image, num_layers=n) for _ in range(2)]
        diagnostic = jq.Engine(traced, num_layers=n)
        weights = []
        for i in range(n):
            state = torch.load(ds.state(i), map_location="cuda", weights_only=True)
            weights.append(obs.inputs(state))
            for engine in (*pair, diagnostic):
                engine.set_layer(
                    i, {e["name"]: state[e["param"]] for e in image.manifest["weights"]}
                )
            del state
        base = obs.artifact_record(image, pair[0])
        trace_record = obs.artifact_record(traced, diagnostic)
        physical = inspect(image.dir, kernel["name"], kernel["threads"], kernel["smem_bytes"])
        end = image.schedule["limits"]["max_tokens"]
        for b, job in jobs.items():
            data = torch.load(job["data"], map_location="cuda", weights_only=True)
            valid = torch.tensor(b, dtype=torch.int32, device="cuda")
            for share, width, states, kind in [
                ("weight", 16, 1, "stream"),
                ("activation", 8, 2, "outer"),
            ]:
                arms = {}
                metadata = {}
                for engine, label in zip(pair, ("single", "pair"), strict=True):
                    row = dict(
                        end=end, S=states, kind=kind, width=width, resident_width=8, outer_width=8
                    )
                    if label == "pair":
                        row["sharing"] = share
                    tables = dict(strategy=[row])
                    if frames == 1:
                        tables.update(
                            sigma=65536,
                            lease_target=[dict(end=end, cost=1)],
                            feed=["self"] * len(image.schedule["compile"]["variants"]),
                        )
                    print(frames, b, share, label, flush=True)
                    meta, calls = probe(
                        engine, diagnostic, job, ds, root, data, valid, dict(tables=tables), weights
                    )
                    arms[label] = calls
                    metadata[label] = meta
                trials = paired(arms)
                write_once(
                    root / f"{frames}-{b}-{share}.json",
                    serial(
                        dict(
                            stamp=stamp,
                            key=["W1", "hot:8", b],
                            share=share,
                            frames=frames,
                            artifact=base,
                            trace_artifact=trace_record,
                            ids=data["ids"].cpu().tolist(),
                            physical=physical,
                            arms=metadata,
                            attempts=trials,
                        )
                    ),
                )
        del arms, calls, engine, pair, diagnostic


if __name__ == "__main__":
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        main()
