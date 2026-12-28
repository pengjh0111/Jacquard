"""Exercise routed activation paths through the ordinary Direct execution loop."""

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
from single_row.collect import paired
from sources.check import KINDS, SIZES
from timeline.collect import capture


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workload", choices=("W1", "W4", "W5"), required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    root = args.out
    require(root.is_absolute() and not root.resolve().is_relative_to(run.ROOT), "external output")
    run.env.require_idle(0)
    stamp = run.env.stamp() | dict(
        seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid), pilot=args.pilot
    )
    require(not stamp["dirty"] or stamp["pilot"], "dirty source study")
    root.mkdir()
    ds = run.Dataset(args.workload, root / "inputs", 919)
    spec = routed(ds.spec, "internal")
    program = driver.export(driver.JqMoEBlock.meta(spec))

    def compile_arm(kind):
        settings = patch("jq-f1")
        tile = dict(S=1, width=8, resident_width=8, outer_width=8)
        settings["runtime"]["tables"] = dict(
            sigma=65536,
            strategy=[
                dict(**tile, kind=kind, end=8),
                dict(
                    S=1,
                    width=64,
                    token_rows=128,
                    resident_width=8,
                    outer_width=8,
                    kind="packed",
                    end=max(spec.buckets),
                ),
            ],
        )
        image = driver.compile(
            program, buckets=spec.buckets, schedule=settings, out_dir=str(root / kind)
        )
        specialize(image.dir, None, timeline=True, source_log=True)
        return image

    with ThreadPoolExecutor(max_workers=3) as pool:
        images = dict(zip(KINDS, pool.map(compile_arm, KINDS), strict=True))
    for b in SIZES:
        job, _ = ds.job(b, "natural")
        folder = root / str(b)
        folder.mkdir()
        arms = {}
        point = stamp | dict(key=[args.workload, "natural", b])
        for kind, image in images.items():
            path = folder / kind
            path.mkdir()
            print("capture", b, kind, flush=True)
            arms[kind] = capture(
                path, ds, job, "jq-f1", "internal", image, dict(point, activation=kind)
            )
        trials = paired(arms)
        write_once(folder / "comparison.json", serial(dict(stamp=point, attempts=trials)))
        print("complete", b, flush=True)
        del arms


if __name__ == "__main__":
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        main()
