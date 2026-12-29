"""Hold either launch storage or instructions constant when removing the resident option."""

import argparse
import copy
import shutil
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
from timeline.collect import capture


def reserve(image, requested, target):
    manifest = copy.deepcopy(image.manifest)
    (kernel,) = manifest["kernels"]
    require(requested > kernel["smem_bytes"], "need larger launch budget")
    kernel["smem_bytes"] = requested
    target.mkdir()
    for path in image.dir.iterdir():
        if path.is_file() and path.name not in ("manifest.json", "integrity"):
            shutil.copyfile(path, target / path.name)
    write_once(target / "manifest.json", serial(manifest))
    return driver.Artifact(target, manifest)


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
    require(args.pilot or not stamp["dirty"], "dirty storage study")
    root.mkdir()
    ds = run.Dataset(args.workload, root / "inputs", 919)
    spec = routed(ds.spec, "internal")
    program = driver.export(driver.JqMoEBlock.meta(spec))

    def build(options, name):
        return driver.compile(
            program, buckets=spec.buckets, schedule=options, out_dir=str(root / name)
        )

    base = build(patch("jq-f1"), "base")
    change = base.schedule
    for mode in change["compile"]["modes"]:
        mode["resident_bytes"] = 0
    for row in change["runtime"]["tables"]["strategy"]:
        require(row["kind"] != "resident", "cannot exclude a selected resident strategy")
        row["resident_width"] = 0
    trimmed = build(change, "trimmed")
    padded = reserve(trimmed, base.manifest["kernels"][0]["smem_bytes"], root / "padded")
    require(
        trimmed.schedule == change
        and (base.dir / "runtime.bin").read_bytes() == (trimmed.dir / "runtime.bin").read_bytes(),
        "unrelated storage intervention",
    )
    arms = {"base": base, "padded": padded, "trimmed": trimmed}
    for image in arms.values():
        specialize(image.dir, None, timeline=True)
    for b in [4] if args.pilot else [1, 4, 16, 64, 256]:
        job, _ = ds.job(b, "natural")
        point = stamp | dict(key=[args.workload, "natural", b])
        folder = root / str(b)
        folder.mkdir()
        calls = {}
        for name, image in arms.items():
            print(args.workload, b, name, flush=True)
            path = folder / name
            path.mkdir()
            calls[name] = capture(
                path, ds, job, "jq-f1", "internal", image, point | dict(storage=name)
            )
        for a, z, tag in (("base", "padded", "code"), ("padded", "trimmed", "reservation")):
            trials = paired({k: calls[k] for k in (a, z)})
            write_once(folder / (tag + ".json"), serial(dict(stamp=point, attempts=trials)))
        del calls


if __name__ == "__main__":
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        main()
