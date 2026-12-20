"""Measure typed work in production kernels and standalone jq-lib primitives."""

import re
import subprocess
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import median

import jacquard as jq
import numpy as np
import torch
from compare.workloads import SPECS
from jacquard.tools.trace import NAMES
from jqbench import engines
from probe.reconf import measure

BATCH = [1, 8, 64, 256, 1024]
WIDTHS = [8, 16, 32]


def grid(axes, values):
    return dict(axes=axes, values=list(values))


def workers(s, kind, axes, names, points):
    rows = s.run("p13_workers", [dict(kind=kind, **args) for args in points])
    return {name: grid(axes, (median(r[name]) for r in rows)) for name in names}


def control(s):
    counts = [4, 16, 64, 128, 256]
    return workers(s, "control", [counts], ("round", "transfer"), [dict(w=w) for w in counts])


def lease(s):
    row = s.run("p13_workers", [dict(kind="lease")])[0]
    return {k: median(row[k]) for k in ("cas", "mail", "race", "progress")}


def pool(s):
    acquire = s.run("p13_workers", [dict(kind="lease")])[0]
    depth = list(range(1, 9))
    rows = s.run("p2_pages", [dict(variant="V0", k=1, kb=16, depth=n, percent=100) for n in depth])
    rates = [r["per_sm"]["median"] for r in rows]
    return {
        "pair": median(acquire["pool"]),
        "rate": grid([depth], rates),
        "peak_depth": depth[rates.index(max(rates))],
    }


def strategy(s):
    axes = [[8, 16, 32, 64], [1024, 4096]]
    return workers(
        s,
        "strategy",
        axes,
        ("gather", "permute", "tma"),
        [dict(n=n, h=h) for n, h in product(*axes)],
    )


def reduce(s):
    parts = list(range(2, 9))
    widths = [8, 16, 32, 64]
    return workers(
        s,
        "reduce",
        [parts, [64 * 4 * n for n in widths]],
        ("write", "release", "sum"),
        [dict(n=n, parts=p) for p, n in product(parts, widths)],
    )


def reconf(s):
    data = measure(s.index, Path("targets/sm90a.yaml"), [2, 8, 32], s.reps)
    s.rows.extend(data.pop("rows"))
    s.probes["p12_reconf"] = data
    return {
        name: median(x for r in s.rows for x in r[name])
        for name in ("a_to_b_ns", "b_to_a_ns", "drain_a_to_b_ns", "drain_b_to_a_ns")
    }


def source():
    return jq.MoESpec.from_json(SPECS["W1"])


def build(spec, mode, options=None, fields=None):
    return engines.jacquard(
        spec,
        mode,
        {"capabilities.trace_records": 8192, **(options or {})},
        1,
        trace=True,
        schedule={"compile": fields or {}},
    )


def samples(engine, stream, spec, b, external, iterations=5, record=False):
    x, valid = engines.inputs(spec, b)
    args = (0, x, valid)
    call = engine.forward
    if external:
        k = spec.routing.top_k
        ids = torch.arange(k, dtype=torch.int32, device=x.device).repeat(b, 1)
        args = (0, x, ids, torch.full_like(ids, 1 / k, dtype=torch.float32), valid)
        call = engine.forward_routed
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            call(*args)
        for _ in range(iterations):
            if record:
                plan = engine.dump_plan(
                    b, dict(hidden=x, valid_tokens=valid, topk_ids=ids, topk_weights=args[3])
                )
                yield engine.read_trace(), np.array([item["projection"] for item in plan["leases"]])
            else:
                call(*args)
                yield engine.read_trace()


def dispatch(s):
    spec = source()
    counts, sizes, cycles = [], [], []
    for n, limit in ((1, 8), (2, 8), (2, 16), (3, 16)):
        widths = WIDTHS[:n]
        engine, stream = build(
            spec, "external", {"capabilities.widths": widths, "capabilities.outer_width": limit}
        )
        count = len(engine.artifact.schedule["compile"]["variants"])
        cubin = engine.artifact.dir / "kernel.cubin"
        listing = subprocess.check_output(["cuobjdump", "-sass", str(cubin)], text=True)
        size = len(re.findall(r"^\s*/\*[\da-f]+\*/", listing, re.M)) * 16
        if not size:
            raise ValueError("no SASS instructions")
        points = []
        for r in samples(engine, stream, spec, 32, True):
            choices = r["dispatch_cycles"][r["kind"] < 8]
            points.append(float(np.median(choices)))
        s.rows.append(dict(variants=count, sass=size, cycles=points))
        counts.append(count)
        sizes.append(size)
        cycles.append(median(points))
        del engine
    return {"sass": grid([counts], sizes), "entry": grid([counts], cycles)}


def prologue(s):
    result = {}
    for key, path in SPECS.items():
        spec = jq.MoESpec.from_json(path)
        for mode, form in (("external", "gemv"), ("internal", "gemv"), ("internal", "mma")):
            engine, stream = build(
                spec, mode, {"capabilities.trace_records": 32768}, fields={"route": {"form": form}}
            )
            timings = defaultdict(list)
            for b in BATCH:
                runs = []
                for r in samples(engine, stream, spec, b, mode == "external"):

                    def marker(kind, r=r):
                        return int(r["t_begin"][r["kind"] == NAMES.index(kind)].min())

                    x, logits, ids, boot = map(
                        marker, ("x_ready", "logits_done", "counts_visible", "bootstrap_done")
                    )
                    sel = r[r["kind"] == NAMES.index("select_end")]
                    end = int(sel["t_end"].max())
                    runs.append(
                        dict(
                            route=logits - x,
                            select=end - logits,
                            hop=ids - end,
                            bootstrap=boot - ids,
                            total=boot - x,
                        )
                    )
                s.rows.append(dict(workload=key, mode=mode, form=form, b=b, runs=runs))
                for name in runs[0]:
                    timings[name].append(median(r[name] for r in runs))
            for name, values in timings.items():
                prefix = f"{spec.hidden}_{spec.num_experts}_{spec.routing.top_k}_{mode}_{form}"
                result[f"{prefix}_{name}"] = grid([BATCH], values)
            del engine
    return result


def unit(s):
    # Change the K extent while holding the executor and N fixed. A trace
    # row spans one chain including its waits and epilogue.
    by_key = defaultdict(list)
    base = source()
    for depth in (512, 1024, 1536, 2048):
        spec = replace(base, hidden=depth, intermediate=depth)
        engine, stream = build(spec, "external", {"capabilities.outer_width": 16})
        for mode in ("compute", "stream"):
            for strategy, widths in (
                ("stream", WIDTHS),
                ("outer", [8, 16]),
                ("resident", [8]),
                ("permute", WIDTHS),
            ):
                for n in widths:
                    table = [
                        dict(
                            end=max(spec.buckets),
                            width=n,
                            kind="stream",
                            S=1,
                            resident_width=8,
                            outer_width=min(n, 16),
                        )
                    ]
                    with torch.cuda.stream(stream):
                        engine.set_runtime_schedule(
                            {
                                "tables": {"strategy": table, "sigma": 65536},
                                "ablation": {"strategy": strategy, "mode": mode},
                            }
                        )
                    times = defaultdict(list)
                    for r, projections in samples(engine, stream, spec, n, True, record=True):
                        chains = r[r["kind"] == NAMES.index("chain")]
                        for index, matrix in enumerate(("w13", "w2")):
                            subset = chains[projections[chains["lease"]] == index]
                            elapsed = subset["t_end"] - subset["t_begin"]
                            times[matrix].append(float(np.median(elapsed)))
                    for matrix, values in times.items():
                        kind = strategy if matrix == "w13" else "tma"
                        states = 2 if kind == "outer" else 1
                        key = f"{matrix}_{n}_{states}_{kind}_{mode}"
                        by_key[key].append((depth // 64, median(values)))
                        s.rows.append(dict(key=key, pages=depth // 64, ns=values))
        del engine
    result = {}
    for key, points in by_key.items():
        x, y = np.asarray(points).T
        slope, offset = np.polyfit(x, y, 1)
        slope = max(0, float(slope))
        offset = max(0, float(offset))
        residual = np.sum((y - (slope * x + offset)) ** 2)
        spread = np.sum((y - y.mean()) ** 2)
        result[key + "_page"] = slope
        result[key + "_fixed"] = offset
        result[key + "_r2"] = float(1 - residual / spread) if spread else float(not residual)
    return result
