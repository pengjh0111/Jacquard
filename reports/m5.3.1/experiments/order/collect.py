"""Observe each additional paired key on the native measurement checkout."""

import argparse
from pathlib import Path

import jacquard as jq
import torch
from archive import serial, strict, write_once
from archive import shard as source_shard
from causality import compare
from clock_index import CASES, METHODS, check
from compare import run
from driver_stamp import origin
from evidence import check_point, require
from isolation import join_clock
from jqbench.engines import routed
from matrix import SUITES, WORKLOADS, groups_for, patch
from order.check import compare as orders
from order.check import observe
from timeline.collect import capture


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", choices=WORKLOADS, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run.env.require_idle(0)
    stamp = (
        run.env.stamp()
        | origin(__file__)
        | dict(uuid=str(torch.cuda.get_device_properties(0).uuid), seed=919)
    )
    require(not stamp["dirty"] and not stamp["driver_dirty"], "dirty order study")
    root = args.out
    require(
        root.is_absolute() and not root.resolve().is_relative_to(run.ROOT),
        "external order directory",
    )
    root.mkdir()
    w = args.workload
    shard = source_shard(args.lab / "mechanisms", w)
    ds = run.Dataset(w, shard / "inputs", 919)
    for i, key in enumerate(SUITES["mechanisms"]):
        if key in CASES or key[0] != w:
            continue
        print(i, key, flush=True)
        source = strict((shard / f"point-{i:04d}.json").read_bytes())
        require(
            tuple(source["key"]) == key
            and source["suite"] == "mechanisms"
            and all(source[k] == stamp[k] for k in ("uuid", "commit", "seed")),
            "wrong order parent",
        )
        check_point(source, groups_for("mechanisms", key), set())
        _, route, b = key
        layers = source["layers"]
        file = f"layer0-{b}.pt" if route == "captured" else f"{b}_{route}.pt"
        job = dict(
            data=str(ds.cache / file),
            layers=layers,
            states=[str(ds.cache / f"layer{j}.pt") for j in range(layers)],
        )
        folder = root / str(i)
        folder.mkdir()
        mode = "internal" if route == "natural" else "external"
        for method in METHODS:
            base = jq.prepare(routed(ds.spec, mode), cache=root / "images", schedule=patch(method))
            capture(folder, ds, job, method, mode, base, stamp | dict(key=key))
        arms = compare(folder)
        logs = [strict((folder / m / "observation.json").read_bytes()) for m in METHODS]
        data = dict(arms=arms, logs=logs)
        for arm, log in zip(check(data, key, source["commit"]), logs, strict=True):
            join_clock(log, arm, source)
        print(orders(data, observe(folder, data)), flush=True)
        write_once(folder / "reduction.json", serial(arms))


if __name__ == "__main__":
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        main()
