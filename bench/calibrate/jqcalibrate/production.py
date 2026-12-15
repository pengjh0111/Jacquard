"""Collect command costs and event timelines from forced production kernels."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import replace
from itertools import product
from statistics import median
from typing import TYPE_CHECKING

import jacquard as jq
import numpy as np
import torch
from jacquard.runtime import weights_from_block
from jqbench import engines

if TYPE_CHECKING:
    from . import Session

BATCH = [1, 8, 64, 256, 1024]


def source() -> jq.MoESpec:
    return jq.MoESpec.from_json("specs/qwen3_30b_a3b.json")


def build(s: Session, spec: jq.MoESpec, compile_fields: dict) -> jq.Engine:
    artifact = jq.compile(
        spec, device=s.index, schedule={"all": {"compile": compile_fields}}, trace=True
    )
    engine = jq.Engine(artifact, device=s.index)
    block = jq.JqMoEBlock.random(spec, device="cuda", seed=13)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    return engine


def samples(engine: jq.Engine, spec: jq.MoESpec, b: int, active: int = 0) -> Iterator[np.ndarray]:
    x, valid = engines.inputs(spec, b)
    k = spec.routing.top_k
    if active:
        ids = torch.arange(b * k, device="cuda", dtype=torch.int32).reshape(b, k) % active
        weights = torch.full_like(ids, 1 / k, dtype=torch.float32)
        call = engine.forward_routed
        args = (0, x, ids, weights, valid)
    else:
        call = engine.forward
        args = (0, x, valid)
    for _ in range(3):
        call(*args)
    for _ in range(3):
        call(*args)
        yield engine.read_trace()


def timeline(engine: jq.Engine, rows: np.ndarray) -> dict[str, int]:
    values = {}
    for marker in engine.artifact.manifest["markers"]:
        subset = rows[rows["kind"] == marker["id"]]
        if len(subset):
            values[marker["name"]] = int(subset["t_begin"].min())
    return {key: value - values["entry"] for key, value in values.items()}


def prologue(s: Session) -> dict:
    group = {}
    for mode, form, splits, placement in [
        ("external", "mma", 1, "distributed"),
        ("internal", "gemv", 1, "replicated"),
        ("internal", "gemv", 1, "distributed"),
        ("internal", "mma", 1, "distributed"),
        ("internal", "mma", 2, "distributed"),
        ("internal", "mma", 4, "distributed"),
        ("internal", "mma", 8, "distributed"),
        ("internal", "mma", 8, "replicated"),
    ]:
        buckets = BATCH if placement == "distributed" and form == "mma" else BATCH[:2]
        spec = replace(engines.routed(source(), mode), buckets=tuple(buckets))
        cfg = {
            "prologue": {
                "router": {"form": form, "splits": splits},
                "select": {"placement": placement},
            }
        }
        engine = build(s, spec, cfg)
        key = f"{mode}_{form}_{splits}_{placement}"
        times = defaultdict(list)
        for b in buckets:
            runs = [
                timeline(engine, r)
                for r in samples(engine, spec, b, spec.routing.top_k if mode == "external" else 0)
            ]
            s.rows.append(dict(key=key, bucket=b, runs=runs))
            for name in ("ids_visible", "logits_done", "x_ready"):
                if name in runs[0]:
                    times[name].append(median(r[name] for r in runs))
        for name, values in times.items():
            group[f"{key}_{name}"] = {"axes": [buckets], "values": values}
        del engine
    return group


def plan(s: Session) -> dict:
    spec = replace(engines.routed(source(), "external"), buckets=tuple(BATCH))
    group = {}
    group["top_k"] = spec.routing.top_k
    group["experts"] = spec.num_experts
    for enabled in (False, True):
        engine = build(
            s,
            spec,
            {
                "kernel": {"pair": 1, "widths": [8, 16, 32, 64], "depth": 2, "page_k": 64},
                "claims": {"enabled": enabled},
            },
        )
        for rule, order in product(("equal_pages", "cost"), ("phase", "merged")):
            key = f"{rule}_{order}_{int(enabled)}"
            values = []
            for b in BATCH:
                axes = [spec.routing.top_k, min(spec.num_experts, b * spec.routing.top_k)]
                engine.set_runtime_schedule(
                    b,
                    {
                        "order": order,
                        "partition": {"rule": rule},
                        "claims": {
                            "phi": {"w13": 0.1 if enabled else 0, "w2": 0.1 if enabled else 0}
                        },
                    },
                )
                for active in axes:
                    runs = []
                    for r in samples(engine, spec, b, active):
                        t = timeline(engine, r)
                        runs.append(t["plan_done"] - t["plan_start"])
                    values.append(median(runs))
                    s.rows.append(dict(key=key, bucket=b, active=active, ns=runs))
            # Linear interpolation between fully concentrated and fully spread routing.
            group[key] = {"axes": [BATCH, [0, 1]], "values": values}
        del engine
    return group


def fit(points: list[list[float]]) -> dict:
    pages, times, tails = np.asarray(points, dtype=float).T
    finish = float(np.median(tails))
    design = np.column_stack((np.ones_like(pages), pages))
    if np.linalg.matrix_rank(design) != 2:
        raise ValueError("unit fit requires two distinct page counts")
    y = times - tails
    candidates = [
        np.linalg.lstsq(design, y, rcond=None)[0],
        (max(0, y.mean()), 0),
        (0, max(0, pages @ y / (pages @ pages))),
    ]
    command, page = min(
        (v for v in candidates if min(v) >= 0), key=lambda v: np.linalg.norm(design @ v - y)
    )
    residual = times - (command + page * pages + finish)
    variation = np.sum((times - times.mean()) ** 2)
    return dict(
        command=float(command),
        page=float(page),
        finish=finish,
        r2=float(1 - residual @ residual / variation) if variation else None,
        residual_ns=np.percentile(residual, [0, 10, 50, 90, 100]).tolist(),
    )


def unit(s: Session) -> dict:
    measurements = defaultdict(list)
    # Legal stream configurations for the two-stage production kernel.
    shapes = [
        (width, 1, page, False, pair)
        for page, pair, maximum in [
            (64, 1, 256),
            (64, 2, 256),
            (128, 1, 128),
            (128, 2, 256),
            (256, 1, 32),
            (256, 2, 64),
        ]
        for width in (8, 16, 32, 64, 128, 256)
        if width <= maximum
    ]
    shapes.extend([(32, 2, 64, False, 1), (8, 1, 64, True, 1)])
    for width, states, page_k, resident, pair in shapes:
        b = 2 * width
        mode = "resident" if resident else "stream"
        cfg = {
            "kernel": {
                "states": states,
                "pair": pair,
                "depth": 2,
                "page_k": page_k,
                "widths": [width],
                "act": {"depth": 2, "mode": {"w13": mode, "w2": mode}},
            }
        }
        for extent in (256, 512, 768):
            spec = replace(
                engines.routed(source(), "external"),
                buckets=(b,),
                hidden=extent,
                intermediate=extent,
            )
            engine = build(s, spec, cfg)
            kernel = engine.artifact.manifest["kernels"][0]
            step = next(o["id"] for o in kernel["opcodes"] if o["action"] == "step")
            for rows in samples(engine, spec, b, spec.routing.top_k):
                for line in kernel["lines"]:
                    name = "w13" if line["finish"] == "swiglu" else "w2"
                    part = rows[
                        (rows["line"] == line["id"])
                        & (rows["kind"] == step)
                        & (rows["warp"] % 4 == 0)
                    ]
                    for first in (0, 1):
                        subset = part[(part["block"] == 0) == bool(first)]
                        ns = (subset["t_end"] - subset["t_begin"]).astype(float)
                        finish = ns * subset["finish_cycles"] / subset["cycles"]
                        if not len(ns) or not (subset["pages"] == extent // page_k).all():
                            raise ValueError(f"unexpected unit shape {cfg}, {extent}")
                        key = f"{name}_{width}_{states}_{page_k}_{mode}_{pair}_{first}"
                        measurements[key].append(
                            [extent // page_k, float(np.median(ns)), float(np.median(finish))]
                        )
            del engine
    group = {}
    for key, points in measurements.items():
        result = fit(points)
        s.rows.append(dict(key=key, points=points, **result))
        for field in ("command", "page", "finish"):
            group[f"{key}_{field}"] = result[field]
    return group
