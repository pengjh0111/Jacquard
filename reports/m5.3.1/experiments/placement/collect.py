"""Matched whole-layer comparisons of cut count and placement of equal halves."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from archive import serial, write_once
from compare import run
from compare.descriptors import specialize
from evidence import require
from jacquard import driver
from jqbench.engines import routed
from matrix import patch
from placement.check import SIZES, check_layers
from single_row.collect import paired
from timeline.collect import capture


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", type=int)
    parser.add_argument("--edges", type=Path)
    args = parser.parse_args()
    root = args.out
    require(root.is_absolute() and not root.resolve().is_relative_to(run.ROOT), "external output")
    run.env.require_idle(0)
    stamp = run.env.stamp() | dict(
        seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid), pilot=args.pilot is not None
    )
    require(not stamp["dirty"] or stamp["pilot"], "dirty placement study")
    require(args.pilot is None or args.pilot in SIZES, "unknown pilot size")
    sizes = SIZES
    if args.edges:
        from placement.defaults import boundaries

        require(args.pilot is None, "partial edge set")
        sizes, default = boundaries(args.edges, stamp["commit"])
        require(stamp["uuid"] == default["stamp"]["uuid"], "edge device")
    root.mkdir()
    ds = run.Dataset("W1", root / "inputs", 919)
    spec = routed(ds.spec, "internal")
    program = driver.export(driver.JqMoEBlock.meta(spec))
    require(min(spec.hidden, spec.intermediate) >= 3 * 128, "need at least three routed units")

    def compile_arm(sigma):
        settings = patch("jq-f1")
        settings["runtime"]["tables"] = dict(
            sigma=sigma, lease_target=[dict(cost=1, end=max(spec.buckets))]
        )
        image = driver.compile(
            program, buckets=spec.buckets, schedule=settings, out_dir=str(root / f"cuts-{sigma}")
        )
        require(
            all(
                k > 0 and depth % (2 * k) == 0
                for k, depth in zip(
                    image.schedule["compile"]["pool"]["page_k"],
                    (spec.hidden, spec.intermediate),
                    strict=True,
                )
            ),
            "two equal complete K intervals required",
        )
        return image

    with ThreadPoolExecutor(max_workers=6) as pool:
        single, split = pool.map(compile_arm, (65536, 0))
        images = {1: single, 2: split, 3: split}
        # Build the common parent exactly once before the dependent
        # views. Concurrent cache misses could otherwise assemble two images.
        for indices in ((2,), (1, 3)):
            tasks = [
                pool.submit(
                    specialize, images[k].dir, None, timeline=trace, cyclic=k, common=split.dir
                )
                for k in indices
                for trace in (True, False)
            ]
            for task in tasks:
                task.result()

    for b in (args.pilot,) if args.pilot else sizes:
        job, _ = ds.job(b, "natural")
        folder = root / str(b)
        folder.mkdir()
        arms = {}
        point = stamp | dict(key=["W1", "natural", b])
        for k, image in images.items():
            path = folder / str(k)
            path.mkdir()
            print("capture", b, k, flush=True)
            arms[k] = capture(path, ds, job, "jq-f1", "internal", image, dict(point, cyclic=k))
        index = check_layers(folder, pilot=stamp["pilot"])
        for left, right, name in [(1, 2, "partition"), (2, 3, "placement")]:
            trials = paired({k: arms[k] for k in (left, right)})
            write_once(folder / (name + ".json"), serial(dict(stamp=point, attempts=trials)))
        write_once(folder / "index.json", serial(index))
        print("complete", b, flush=True)
        del arms


if __name__ == "__main__":
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        main()
