"""Withdraw each single-row projection in the same full-engine experiment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import torch
from archive import serial, write_once
from compare import run
from compare.descriptors import specialize
from evidence import require
from jacquard import driver
from jqbench.engines import routed
from jqbench.timing import time_calls
from matrix import patch
from timeline.collect import capture

ARMS = ("jq-f1", "jq-f0", "jq-f2")


def workload(ds, route: str) -> dict:
    if route == "natural":
        return ds.job(1, route)[0]
    # One shared expert ID and exclusive IDs in both rows. Keep the original
    # X and weights. Recompute the rotation count on the consumed IDs.
    job, _ = ds.job(2, "uniform", check=True)
    del job["check"]
    data = torch.load(job["data"], weights_only=True, map_location="cuda")
    ids = data["ids"]
    k = ids.shape[1]
    ids[0] = torch.arange(k, device=ids.device)
    ids[1] = torch.arange(k - 1, 2 * k - 1, device=ids.device)
    file = ds.cache / "mixed.pt"
    with file.open("xb") as stream:
        torch.save(data, stream)
    traffic = run.sol.traffic(routed(ds.spec, "external"), ids, 0)
    n = run.sol.layer_count(
        torch.cuda.get_device_properties(0).L2_cache_size, traffic["weight_bytes"]
    )
    return dict(job, data=str(file), layers=n, states=[ds.state(i) for i in range(n)])


def paired(normal: dict) -> list:
    attempts = []
    for _ in range(2):
        records = []
        for mask in (*normal, *reversed(normal)):
            before = run.clocks()
            stats = time_calls(normal[mask] * 2, raw=True)
            records.append(dict(mask=mask, before=before, after=run.clocks(), **stats))
        attempts.append(records)
        if all(
            abs(median(b["samples_us"]) / median(a["samples_us"]) - 1) <= 0.03
            for a, b in zip(records[: len(normal)], reversed(records[len(normal) :]), strict=True)
        ):
            break
    return attempts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", required=True, choices=("W1", "W4", "W5"))
    parser.add_argument("--route", required=True, choices=("natural", "mixed"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    root = args.out
    require(root.is_absolute() and not root.resolve().is_relative_to(run.ROOT), "fresh lab")
    require(not args.arm or args.pilot, "partial arm is a pilot")
    run.env.require_idle(0)
    stamp = run.env.stamp()
    require(args.pilot or not stamp["dirty"], "dirty single-row study")
    root.mkdir()
    ds = run.Dataset(args.workload, root / "inputs", 919)
    job = workload(ds, args.route)
    mode = "internal" if args.route == "natural" else "external"
    spec = routed(ds.spec, mode)
    stamp.update(
        seed=919,
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        key=[args.workload, args.route, 1 if mode == "internal" else 2],
        pilot=args.pilot,
    )
    common = dict(S=1, kind="packed", resident_width=8, outer_width=8)
    policy = [
        dict(**common, end=1, width=8),
        dict(**common, end=max(ds.spec.buckets), width=64, token_rows=128),
    ]
    # Export once, then assemble distinct images from the same input and
    # probe cache. All assembly completes before timing on this device.
    program = driver.export(driver.JqMoEBlock.meta(spec))
    images = {}
    for arm in (args.arm,) if args.arm else ARMS:
        normal = {}
        settings = patch(arm)
        settings["runtime"]["tables"] = dict(strategy=policy)
        dispatch = settings["compile"]["dispatch"]

        def prepare(mask, settings=settings, dispatch=dispatch, arm=arm):
            folder = root / str(mask)
            folder.mkdir(exist_ok=True)
            key = (dispatch, mask)
            print(args.workload, args.route, arm, mask, flush=True)
            if key not in images:
                images[key] = driver.compile(
                    program,
                    buckets=spec.buckets,
                    schedule=settings,
                    _probe_single_row=mask,
                    out_dir=str(folder / dispatch),
                )
            return images[key]

        # Preassemble only the exact specializations used by capture. Reuse
        # lasts for this process and each key includes a fresh image path.
        with ThreadPoolExecutor(max_workers=12) as pool:
            bases = list(pool.map(prepare, range(4)))
            tasks = []
            for base in bases:
                if arm == "jq-f0":
                    tasks.append(pool.submit(specialize, base.dir, False))
                    for trace in (False, True):
                        tasks.append(pool.submit(specialize, base.dir, True, 0, timeline=trace))
                else:
                    tasks.append(pool.submit(specialize, base.dir, None, timeline=True))
            for task in tasks:
                task.result()
        for mask, base in enumerate(bases):
            normal[mask] = capture(
                root / str(mask), ds, job, arm, mode, base, dict(stamp, probe=mask)
            )
        write_once(root / f"{arm}.json", serial(dict(stamp=stamp, attempts=paired(normal))))
        del normal


if __name__ == "__main__":
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        main()
