"""Separate wide sum acknowledgements from the extra retirement ticket."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from ack.pack import CROSS, EXTENDED, SIZES
from archive import serial, write_once
from compare import run
from compare.descriptors import specialize
from driver_stamp import check, origin
from evidence import require
from jacquard import driver
from jqbench.engines import routed
from matrix import ROUTES, WORKLOADS, patch
from single_row.collect import paired
from timeline.collect import capture


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workload", choices=WORKLOADS, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--broad", action="store_true")
    mode.add_argument("--cross", choices=("direct", "queue"))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    require(
        args.broad or args.cross or args.workload in ("W1", "W5"), "other workloads require --broad"
    )
    root = args.out
    require(root.is_absolute() and not root.resolve().is_relative_to(run.ROOT), "external output")
    run.env.require_idle(0)
    stamp = (
        run.env.stamp()
        | origin(__file__)
        | dict(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid), pilot=args.pilot)
    )
    check(stamp, pilot=args.pilot)
    require(args.pilot or not stamp["dirty"], "dirty retirement study")
    root.mkdir()
    ds = run.Dataset(args.workload, root / "inputs", 919)
    method = "jq-f2" if args.cross == "queue" else "jq-f1"
    if args.cross:
        for entry, routes in (("internal", ROUTES[:1]), ("external", ROUTES[1:])):
            folder = root / entry
            folder.mkdir()
            sweep(ds, folder, method, entry, routes, CROSS if not args.pilot else (1,), stamp, True)
    else:
        sizes = EXTENDED if args.broad else SIZES
        if args.pilot:
            sizes = (1, 1024) if args.broad else (1, 16)
        sweep(ds, root, method, "internal", ("natural",), sizes, stamp, args.broad)


def sweep(
    ds, root: Path, method: str, entry: str, routes: tuple, sizes: tuple, stamp: dict, broad: bool
) -> None:
    spec = routed(ds.spec, entry)
    program = driver.export(driver.JqMoEBlock.meta(spec))
    request = patch(method)
    base = driver.compile(
        program, buckets=spec.buckets, schedule=request, out_dir=str(root / "base")
    )
    treatments = ("normal", "wide") if broad else ("normal", "wide", "tight", "joined")
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [
            pool.submit(specialize, base.dir, None, timeline=trace, release=kind)
            for kind in treatments
            for trace in (True, False)
        ]
        for task in jobs:
            task.result()
    for route in routes:
        for b in sizes:
            job, _ = ds.job(b, route)
            point = stamp | dict(key=[ds.key, route, b], request=request)
            folder = root / str(b) if entry == "internal" else root / route / str(b)
            folder.mkdir(parents=True)
            arms = {}
            for kind in treatments:
                print(ds.key, route, b, method, kind, flush=True)
                path = folder / kind
                path.mkdir()
                arms[kind] = capture(path, ds, job, method, entry, base, point | dict(release=kind))
            for change in treatments[1:]:
                results = paired({kind: arms[kind] for kind in ("normal", change)})
                write_once(folder / (change + ".json"), serial(dict(stamp=point, attempts=results)))
            del arms


if __name__ == "__main__":
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        main()
