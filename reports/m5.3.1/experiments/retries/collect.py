"""Toggle retention of only the pending Direct head. Use the ordinary worker in both arms."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jacquard as jq
import torch
from archive import serial, write_once
from compare import run
from compare.descriptors import specialize
from evidence import require
from jqbench.engines import routed
from matrix import patch
from single_row.collect import paired
from timeline.collect import CASES, capture


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--index", required=True, type=int, choices=range(len(CASES)))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run.env.require_idle(0)
    root = args.out
    require(root.is_absolute() and not root.resolve().is_relative_to(run.ROOT), "external lab")
    stamp = run.env.stamp()
    require(args.pilot or not stamp["dirty"], "dirty retry experiment")
    root.mkdir()
    w, route, b = CASES[args.index]
    stamp.update(
        key=[w, route, b],
        seed=919,
        pilot=args.pilot,
        uuid=str(torch.cuda.get_device_properties(0).uuid),
    )
    ds = run.Dataset(w, root / "inputs", 919)
    mode = "internal" if route == "natural" else "external"
    job, _ = ds.job(b, route)
    base = jq.prepare(routed(ds.spec, mode), cache=root / "images", schedule=patch("jq-f1"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        builds = [
            pool.submit(specialize, base.dir, None, timeline=t, retain=r)
            for t, r in [(True, False), (False, True), (True, True)]
        ]
        for build in builds:
            build.result()
    calls = {}
    for mask in range(2):
        folder = root / str(mask)
        folder.mkdir()
        calls[mask] = capture(folder, ds, job, "jq-f1", mode, base, dict(stamp, retain=bool(mask)))
    write_once(root / "pairs.json", serial(dict(stamp=stamp, attempts=paired(calls))))


if __name__ == "__main__":
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        main()
