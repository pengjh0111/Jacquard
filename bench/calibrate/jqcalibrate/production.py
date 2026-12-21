"""Collect isolated service times and the optional production opening timestamps."""

import multiprocessing
import re
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median

import jacquard as jq
import torch
from compare.workloads import SPECS
from jacquard.runtime import weights_from_block
from jqbench import engines
from probe.reconf import measure

BATCH = [1, 8, 64, 256, 1024]
WIDTHS = [8, 16, 32, 64]


def grid(axes, values):
    return dict(axes=axes, values=list(values))


def workers(s, kind, axes, names, points):
    rows = s.run("p13_workers", [dict(args, kind=kind) for args in points])
    return {name: grid(axes, (median(r[name]) for r in rows)) for name in names}


def control(s):
    counts = [4, 16, 64, 128, 256]
    return workers(s, "control", [counts], ("round", "transfer"), [dict(w=w) for w in counts])


def lease(s):
    row = s.run("p13_workers", [dict(kind="lease")])[0]
    return {k: median(row[k]) for k in ("cas", "mail", "race", "progress", "insert", "repeat")}


def feed(s):
    row = s.run("p13_workers", [dict(kind="feed")])[0]
    return {"pickup": median(row["pickup"])}


def gather(s):
    pages = [64, 128, 256]
    shape = [dict(kind="strategy", n=n, page=k, h=4096) for n, k in product(WIDTHS, pages)]
    return workers(s, "strategy", [WIDTHS, pages], ("gather",), shape)


def strategy(s):
    sms = s.device["num_sms"]
    sizes = [8, 16, 32, 64, 128, 256]
    pack = s.run("p15_service", [dict(n=n, active=sms) for n in sizes])
    rows = s.run("p13_workers", [dict(kind="strategy", n=n, h=4096, page=64) for n in WIDTHS])
    return {
        "pack": grid([sizes], (median(row["ns"]) / n for n, row in zip(sizes, pack, strict=True))),
        "tma": grid([WIDTHS], (median(row["tma"]) for row in rows)),
    }


def reduce(s):
    parts = list(range(2, 9))
    widths = [8, 16, 32, 64]
    result = workers(
        s,
        "reduce",
        [parts, [64 * 4 * n for n in widths]],
        ("write", "release", "sum"),
        [dict(n=n, parts=p) for p, n in product(parts, widths)],
    )

    ks = [1, 2, 4, 6, 8, 16, 32]
    result.update(
        workers(s, "combine", [ks], ("combine",), [dict(kind="combine", k=k) for k in ks])
    )
    return result


def reconf(s):
    data = measure(s.index, jq.driver.package_dir() / "targets" / "sm90a.yaml", [2, 8, 32], s.reps)
    s.rows.extend(data.pop("rows"))
    s.probes["p12_reconf"] = data
    return {
        name: median(x for r in s.rows for x in r[name])
        for name in ("a_to_b_ns", "b_to_a_ns", "drain_a_to_b_ns", "drain_b_to_a_ns")
    }


def measure_opening(artifact, spec, mode, batches, repeats):
    device = torch.cuda.current_device()
    engine = jq.Engine(artifact, device=device)
    block = jq.JqMoEBlock.random(spec, device="cuda", seed=42)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    del block
    stamps = torch.empty(
        (torch.cuda.get_device_properties(device).multi_processor_count, 9),
        device="cuda",
        dtype=torch.int64,
    )
    for b in batches:
        x, valid = engines.inputs(spec, b)
        kwargs = {}
        if mode == "external":
            k = spec.routing.top_k
            ids = torch.arange(k, dtype=torch.int32, device=x.device).repeat(b, 1)
            kwargs = dict(
                topk_ids=ids, topk_weights=torch.full_like(ids, 1 / k, dtype=torch.float32)
            )
        samples = []
        for _ in range(2 + repeats):
            engine.observe(0, x, valid, stamps, **kwargs)
            row = stamps.cpu().numpy()
            origin, x_ready, logits, visible, bootstrap = row[:, :5].min(axis=0).tolist()
            issued = row[:, 5]
            usable = issued > 0
            if not usable.any():
                raise ValueError(f"no observed first page for batch {b}")
            first = max(bootstrap, int(issued[usable].min()))
            samples.append(
                dict(
                    entry=x_ready - origin,
                    route=logits - x_ready,
                    select_hop=visible - logits,
                    bootstrap=bootstrap - visible,
                    issue=first - bootstrap,
                    total=first - x_ready,
                )
            )
        yield b, samples[2:]


def sample_layout(spec, variants, form="gemv", splits=1):
    return {
        "compile": {
            "kernel": {"warpgroups": 2},
            "fragments": {"capacity": 1},
            "pool": {"window": 2, "page_k": [64, 64]},
            "route": [{"end": max(spec.buckets), "form": form, "splits": splits}],
            "variants": variants,
        }
    }


def dispatch(s):
    spec = engines.routed(jq.MoESpec.from_json(SPECS["W1"]), "external")
    counts, sizes, entries = [], [], []
    for n, limit in ((1, 8), (2, 8), (2, 16), (3, 16), (3, 8)):
        variants = [
            dict(family="row", N=width, S=state)
            for width in WIDTHS[:n]
            for state in (1, 2)
            if state == 1 or width <= limit
        ]
        artifact = jq.compile(
            spec,
            device=s.index,
            calibration=s.profile,
            _sample_opening=True,
            schedule=sample_layout(spec, variants),
        )
        if len(variants) == 4 and n == 3:
            # The six-handler entry includes both sharing directions.
            schedule = artifact.schedule
            modes = schedule["compile"]["modes"]
            modes.append(dict(modes[0], executors=["pair", "pair"]))
            tables = schedule["runtime"]["tables"]
            for share in ("weight", "activation"):
                variants.append(dict(family="share_" + share, N=WIDTHS[0], S=1))
                for field in ("page_cost", "chain_fixed", "merge_cost"):
                    tables[field].extend(tables[field][-2:])
                tables["mode"].append(0)
                tables["feed"].append("self")
            schedule["compile"]["variants"] = variants
            artifact = jq.compile(
                spec, device=s.index, schedule=schedule, calibration=s.profile, _sample_opening=True
            )
        cubin = artifact.dir / "kernel.cubin"
        listing = subprocess.check_output(["cuobjdump", "-sass", str(cubin)], text=True)
        size = len(re.findall(r"^\s*/\*[\da-f]+\*/", listing, re.M)) * 16
        if not size:
            raise ValueError("missing SASS instructions")
        _, samples = next(measure_opening(artifact, spec, "external", [32], s.reps))
        points = [row["entry"] for row in samples]
        s.rows.append(dict(variants=len(variants), sass=size, entry_ns=points))
        counts.append(len(variants))
        sizes.append(size)
        entries.append(median(points))
    return {"sass": grid([counts], sizes), "entry_ns": grid([counts], entries)}


def compile_point(point, device, dest, profile):
    key, mode, form, splits = point
    spec = engines.routed(jq.MoESpec.from_json(SPECS[key]), mode)
    variants = [dict(family="row", N=WIDTHS[0], S=state) for state in (1, 2)]
    return jq.compile(
        spec,
        device=device,
        schedule=sample_layout(spec, variants, form, splits),
        calibration=profile,
        _sample_opening=True,
        out_dir=dest,
    ), spec


def prologue(s):
    result = {}
    points = [
        (key, mode, form, splits)
        for key in SPECS
        for mode, form in (("external", "gemv"), ("internal", "gemv"), ("internal", "mma"))
        for splits in ([1] if mode == "external" else [1, 2, 4, 8])
    ]
    with (
        tempfile.TemporaryDirectory() as tmp,
        ProcessPoolExecutor(max_workers=5, mp_context=multiprocessing.get_context("spawn")) as pool,
    ):
        pending = [
            pool.submit(compile_point, point, s.index, str(Path(tmp) / str(i)), s.profile)
            for i, point in enumerate(points)
        ]
        for (key, mode, form, splits), future in zip(points, pending, strict=True):
            artifact, spec = future.result()
            print(key, mode, form, splits, flush=True)
            timings = defaultdict(list)
            for b, runs in measure_opening(artifact, spec, mode, BATCH, s.reps):
                s.rows.append(
                    dict(workload=key, mode=mode, form=form, splits=splits, b=b, runs=runs)
                )
                for name in runs[0]:
                    timings[name].append(median(r[name] for r in runs))
            for name, values in timings.items():
                prefix = (
                    f"{spec.hidden}_{spec.num_experts}_{spec.routing.top_k}_{mode}_{form}_{splits}"
                )
                result[f"{prefix}_{name}"] = grid([BATCH], values)
    return result
