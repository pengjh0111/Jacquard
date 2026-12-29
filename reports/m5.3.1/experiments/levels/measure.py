"""Compare persistent and nonpersistent projections at the same mathematical boundary."""

import argparse
import gzip
from functools import partial
from pathlib import Path
from statistics import median
from time import time_ns

import torch
from archive import serial
from compare.admission import error_record
from compare.diagnostics.projections import Projection, build
from compare.observations import inputs, tensor
from compare.run import clocks
from driver_stamp import origin
from evidence import require
from jqbench import env
from jqbench.timing import time_calls
from matrix import WORKLOADS

ROWS = (1, 2, 4, 8, 16, 31, 32, 33, 38, 63, 64, 65)


def sample(w: str, m: int):
    h, i, *_ = WORKLOADS[w]
    gen = torch.Generator(device="cuda").manual_seed(919)

    def normal(*shape):
        return torch.randn(shape, device="cuda", generator=gen)

    x = normal(m, h).bfloat16()
    scores = torch.rand(m, device="cuda", generator=gen)
    gate, up = (normal(2, i, h) / h**0.5).bfloat16().unbind(0)
    w2 = (normal(h, i) / i**0.5).bfloat16()
    w13 = torch.stack((gate.reshape(-1, 8, h), up.reshape(-1, 8, h)), 1).reshape(-1, h)
    reference = torch.nn.functional.silu(x.float() @ gate.float().T) * (x.float() @ up.float().T)
    hidden = torch.empty_like(reference, dtype=x.dtype)
    return dict(
        x=x, scores=scores, w13=w13, w2=w2, hidden=hidden, slots=torch.empty_like(x)
    ), reference


def trial(root: Path, stamp: dict, w: str, m: int, widths: tuple, attempt: int):
    data, reference = sample(w, m)
    identity = inputs({k: data[k] for k in ("x", "w13", "w2", "scores")})
    for width in widths:
        op = Projection(root / "project.so", data, width)
        records = []
        previous = {}
        menu = list(op.menu())
        for level, phase, code, grid in (*menu, *reversed(menu)):
            call = partial(op.run, code, grid)
            if phase != "down":
                data["hidden"].fill_(float("nan"))
            data["slots"].fill_(float("nan"))
            call()
            require(not op.counters.any(), "incomplete cross-CTA departure")
            errors = {}
            for name, value in (("up", data["hidden"]), ("down", data["slots"])):
                if phase not in ("both", name):
                    continue
                ref = (
                    reference
                    if name == "up"
                    else data["scores"][:, None] * (data["hidden"].float() @ data["w2"].float().T)
                )
                errors[name] = error_record(value, ref)
                result = tensor(value)["sha256"]
                require(result == previous.setdefault(name, result), "projection bits changed")
                errors[name].update(output=result, reference=tensor(ref)["sha256"])
            before = clocks()
            started = time_ns()
            series = time_calls([call, call], raw=True)
            finished = time_ns()
            after = clocks()
            require(not op.counters.any(), "counter leaked after replay")
            for key, v in errors.items():
                observed = data["hidden" if key == "up" else "slots"]
                require(tensor(observed)["sha256"] == v["output"], "replay output changed")
            records.append(
                dict(
                    level=level,
                    phase=phase,
                    op=code,
                    grid=grid,
                    errors=errors,
                    timing=series,
                    before=before,
                    after=after,
                    attempt=attempt,
                    ordinal=len(records),
                    started=started,
                    finished=finished,
                )
            )
        yield dict(
            stamp=stamp,
            w=w,
            m=m,
            width=width,
            resources=op.resources,
            identity=identity,
            records=records,
            sms=op.sms,
            tokens=op.tokens,
            outputs=op.outputs,
            up=op.tasks(True),
            down=op.tasks(False),
        )


def sweep(root: Path, stamp: dict, w: str, m: int, widths: tuple) -> list:
    """One paired key contains every width and both directions at one row count."""
    first = list(trial(root, stamp, w, m, widths, 0))

    def unstable(row):
        runs = row["records"]
        n = len(runs) // 2
        return any(
            abs(median(b["timing"]["samples_us"]) / median(a["timing"]["samples_us"]) - 1) > 0.03
            for a, b in zip(runs[:n], reversed(runs[n:]), strict=True)
        )

    if any(unstable(r) for r in first):
        for row, again in zip(first, trial(root, stamp, w, m, widths, 1), strict=True):
            require(
                row.keys() == again.keys()
                and all(row[k] == again[k] for k in row if k != "records"),
                "projection retry inputs",
            )
            require(
                all(
                    a["errors"] == b["errors"]
                    for a, b in zip(row["records"], again["records"], strict=True)
                ),
                "projection retry output",
            )
            row["records"].extend(again["records"])
    return first


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workload", choices=tuple(WORKLOADS), required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--dot", action="store_true")
    args = parser.parse_args()
    env.require_idle(0)
    stamp = (
        env.stamp()
        | origin(__file__)
        | dict(uuid=str(torch.cuda.get_device_properties(0).uuid), seed=919, pilot=args.pilot)
    )
    require(
        args.pilot or not (stamp["dirty"] or stamp["driver_dirty"]), "dirty projection experiment"
    )
    out = args.out
    require(out.is_absolute() and not out.resolve().is_relative_to(Path.cwd()), "scratch directory")
    out.mkdir()
    stamp["build"] = build(out)
    torch.backends.cuda.matmul.allow_tf32 = False
    for m in ROWS:
        with gzip.open(out / f"rows-{m}.jsonl.gz", "xb") as stream:
            widths = (128, 8, 16, 32, 1) if args.dot else (128, 8, 16, 32)
            for entry in sweep(out, stamp, args.workload, m, widths):
                stream.write(serial(entry) + b"\n")
                print(args.workload, m, entry["width"], entry["resources"])


if __name__ == "__main__":
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        main()
