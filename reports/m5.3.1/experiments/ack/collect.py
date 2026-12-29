"""Separate wide sum acknowledgements from the extra retirement ticket."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from ack.pack import EXTENDED, SIZES
from archive import serial, write_once
from compare import run
from compare.descriptors import specialize
from evidence import require
from jacquard import driver
from jqbench.engines import routed
from matrix import WORKLOADS, patch
from single_row.collect import paired
from timeline.collect import capture


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workload", choices=WORKLOADS, required=True)
    parser.add_argument("--broad", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    require(args.broad or args.workload in ("W1", "W5"), "other workloads require --broad")
    root = args.out
    require(root.is_absolute() and not root.resolve().is_relative_to(run.ROOT), "external output")
    run.env.require_idle(0)
    stamp = run.env.stamp() | dict(
        seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid), pilot=args.pilot
    )
    require(args.pilot or not stamp["dirty"], "dirty retirement study")
    root.mkdir()
    ds = run.Dataset(args.workload, root / "inputs", 919)
    spec = routed(ds.spec, "internal")
    program = driver.export(driver.JqMoEBlock.meta(spec))
    base = driver.compile(
        program, buckets=spec.buckets, schedule=patch("jq-f1"), out_dir=str(root / "base")
    )
    treatments = ("normal", "wide") if args.broad else ("normal", "wide", "tight", "joined")
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [
            pool.submit(specialize, base.dir, None, timeline=trace, release=kind)
            for kind in treatments
            for trace in (True, False)
        ]
        for task in jobs:
            task.result()
    sizes = EXTENDED if args.broad else SIZES
    if args.pilot:
        sizes = (1, 1024) if args.broad else (1, 16)
    for b in sizes:
        job, _ = ds.job(b, "natural")
        point = stamp | dict(key=[args.workload, "natural", b])
        folder = root / str(b)
        folder.mkdir()
        arms = {}
        for kind in treatments:
            print(args.workload, b, kind, flush=True)
            path = folder / kind
            path.mkdir()
            arms[kind] = capture(
                path, ds, job, "jq-f1", "internal", base, point | dict(release=kind)
            )
        for change in treatments[1:]:
            results = paired({kind: arms[kind] for kind in ("normal", change)})
            write_once(folder / (change + ".json"), serial(dict(stamp=point, attempts=results)))
        del arms


if __name__ == "__main__":
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        main()
