"""Check native tuning and graph captures without importing the tested frameworks."""

import argparse
import gzip
import json
import lzma
from itertools import product
from pathlib import Path
from statistics import median

from archive import serial, strict, write_once
from evidence import digest, require
from qualification import BACKENDS, verify

GRID = Path(__file__).resolve().parents[3] / "bench/compare/configs"
BATCHES = (30, 31, 46, 47)
FRAMEWORKS = ("sglang", "vllm")
AXES = dict(
    BLOCK_SIZE_M=(16, 32, 64, 128),
    BLOCK_SIZE_N=(32, 64, 128),
    BLOCK_SIZE_K=(32, 64, 128),
    GROUP_SIZE_M=(1, 8, 16, 32),
    num_warps=(4, 8),
    num_stages=(2, 3, 4),
)


def check_search(data: dict, revision: str) -> dict:
    require(set(data) == set(FRAMEWORKS), "tuning frameworks")
    cohort = {}
    summary = {}
    for name in FRAMEWORKS:
        group = data[name]
        stamp = group["stamp"]
        records = group["trials"]
        require(set(records) == set(map(str, BATCHES)) == set(group["table"]), "tuning batch set")
        require(
            stamp["commit"] == revision
            and not stamp["dirty"]
            and f"compare.tune {name} --workload W1" in stamp["command"],
            "tuning revision",
        )
        device = stamp["gpu"]["name"].replace(" ", "_")
        filename = f"E=128,N=768,device_name={device}.json"
        table = strict((GRID / name / filename).read_bytes())
        summary[name] = {}
        for batch, trial in records.items():
            b = int(batch)
            require(
                trial["framework"] == name
                and trial["key"] == "W1"
                and trial["b"] == b
                and trial["seed"] == 42
                and trial["calls"] == 1
                and trial["warmup"] == 2
                and trial["repetitions"] == 10
                and trial["uuid"]
                and trial["filename"] == filename
                and trial["version"]
                and trial["triton"]
                and all(
                    trial[k] == stamp[k] for k in ("torch", "cuda", "command", "commit", "dirty")
                )
                and trial["gpu"]["name"] == stamp["gpu"]["name"],
                "tuning identity",
            )
            require(
                cohort.setdefault(name, (trial["uuid"], trial["triton"], trial["version"]))
                == (trial["uuid"], trial["triton"], trial["version"]),
                "tuning device changed",
            )
            tensors = trial["inputs"]
            require(cohort.setdefault(b, tensors) == tensors, "mixed tuning inputs")
            for key, shape in dict(
                x=[b, 2048], ids=[b, 8], weights=[b, 8], w13=[128, 1536, 2048], w2=[128, 2048, 768]
            ).items():
                dtype = {"ids": "torch.int32", "weights": "torch.float32"}.get(
                    key, "torch.bfloat16"
                )
                require(
                    tensors[key]["shape"] == shape
                    and tensors[key]["dtype"] == dtype
                    and digest(tensors[key]["sha256"]),
                    "tuning tensor",
                )
            valid = []
            for cfg, row in zip(product(*AXES.values()), trial["records"], strict=True):
                require(row["config"] == dict(zip(AXES, cfg, strict=True)), "tuning search space")
                if "resource_error" in row:
                    require(
                        row["resource_error"] and "events_ms" not in row, "ambiguous tuning failure"
                    )
                    continue
                series = row["events_ms"]
                require(
                    len(series) == 10 and all(type(v) is float and v > 0 for v in series),
                    "tuning events",
                )
                valid.append((median([v * 1000 for v in series]), row["config"]))
            require(valid, "empty search")
            time, cfg = min(valid, key=lambda x: x[0])
            require(cfg == trial["selected"] == group["table"][batch], "wrong search winner")
            require(cfg == table[batch], "tuned config differs from installed table")
            summary[name][batch] = dict(valid=len(valid), median_us=time, config=cfg)
    return summary


def searches(lab: Path, out: Path, revision: str) -> None:
    data = {}
    for name in FRAMEWORKS:
        src = lab / f"{name}-extra"
        (path,) = (src / name).glob("*.json")
        data[name] = dict(
            stamp=strict((src / f"{name}_stamp.json").read_bytes()),
            table=strict(path.read_bytes()),
            trials={
                str(b): strict(gzip.decompress((src / f"{name}-W1-{b}.json.gz").read_bytes()))
                for b in BATCHES
            },
        )
    check_search(data, revision)
    write_once(out, lzma.compress(serial(data), preset=5))


def pack(lab: Path, out: Path, method: str, revision: str) -> None:
    src = lab / f"qual-{method}"
    expected = verify(src, method)
    records = {p.name: strict(gzip.decompress(p.read_bytes())) for p in src.glob("*.json.gz")}
    require(
        all(r["stamp"]["commit"] == revision for r in records.values()), "qualification revision"
    )
    data = lzma.compress(serial(records), preset=5)
    require(len(data) <= 5_000_000, "oversized qualification")
    write_once(out, data)
    require(verify(out, method) == expected, "qualification changed")
    print(method, sum(expected.values()), len(expected), len(data))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--method", choices=BACKENDS)
    args = parser.parse_args()
    if args.method:
        pack(args.lab, args.out, args.method, args.revision)
    else:
        searches(args.lab, args.out, args.revision)
        print(
            json.dumps(check_search(strict(lzma.decompress(args.out.read_bytes())), args.revision))
        )


if __name__ == "__main__":
    main()
