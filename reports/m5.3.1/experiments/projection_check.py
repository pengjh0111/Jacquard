"""Rebuild hot projection costs and shape accounting from bidirectional graph events."""

import gzip
import lzma
import math
from pathlib import Path
from statistics import median

from archive import strict
from event_codec import decode
from evidence import check_error, digest, numeric, require
from matrix import WORKLOADS

ROWS = (1, 2, 4, 8, 16, 31, 32, 33, 38, 63, 64, 65)


def analyze(point: dict, workload: str, m: int, stamp: dict) -> dict:
    h, i, *_ = WORKLOADS[workload]
    width = point["width"]
    token, cols = (64, 128) if width == 128 else (width, 64)
    require(
        point["w"] == workload and point["m"] == m and point["stamp"] == stamp,
        "projection identity",
    )
    require((point["tokens"], point["outputs"]) == (token, cols), "projection axes")
    blocks = math.ceil(m / token)
    tasks = {"up": blocks * 2 * i // cols, "down": blocks * h // cols}
    require(all(point[k] == v for k, v in tasks.items()), "projection tasks")
    for name, shape in (("w2", [h, i]), ("w13", [2 * i, h]), ("x", [m, h]), ("scores", [m])):
        tensor = point["identity"][name]
        require(
            tensor["shape"] == shape
            and digest(tensor["sha256"])
            and tensor["dtype"] == ("torch.float32" if name == "scores" else "torch.bfloat16"),
            "operand layout",
        )
    resources = point["resources"]
    require(
        min(resources["active"], resources["regs"], resources["dynamic"], point["sms"]) > 0,
        "projection residency",
    )
    order = []
    for op, (phase, n) in enumerate(tasks.items()):
        grid = min(point["sms"], max(1, n // 4))
        order.extend(
            [
                ("L0", phase, op, n),
                ("L1", phase, op, min(n, point["sms"])),
                ("L2-single", phase, op, grid),
                ("L2-prime", phase, op + 3, grid),
            ]
        )
    order.append(("L3", "both", 2, min(point["sms"], max(tasks.values()))))
    outputs = {}
    trials = {}
    for rec, expected in zip(point["records"], [*order, *reversed(order)], strict=True):
        require(
            tuple(rec[k] for k in ("level", "phase", "op", "grid")) == expected, "projection order"
        )
        level, phase, *_ = expected
        require(
            set(rec["errors"]) == (set(tasks) if phase == "both" else {phase}), "projection checks"
        )
        for name, error in rec["errors"].items():
            check_error(
                dict(error, illegal=[], valid=m, legal=m, invalid_score=False),
                m,
                h if name == "down" else i,
            )
            require(
                digest(error["output"])
                and digest(error["reference"])
                and outputs.setdefault(name, error) == error,
                "projection output",
            )
        timing = rec["timing"]
        require(
            timing["calls"] == 2 and timing["warmup"] == 5 and len(timing["events_ms"]) == 50,
            "projection graph",
        )
        series = []
        for raw, us in zip(timing["events_ms"], timing["samples_us"], strict=True):
            require(raw > 0, "projection event")
            numeric(us, 1000 * raw / 2, "projection denominator")
            series.append(us)
        trials.setdefault(f"{level}/{phase}", []).append(series)
    return dict(
        m=m,
        width=width,
        workload=workload,
        blocks=blocks,
        effective_flop=6 * m * h * i,
        physical_flop=6 * blocks * token * h * i,
        matrix_flop=0 if width == 1 else 6 * blocks * token * h * i,
        fp32_dot_fma=3 * m * h * i if width == 1 else 0,
        requested_weights=blocks * 6 * h * i,
        activation_bytes=2 * m * (h * tasks["up"] + i * tasks["down"]) // blocks,
        median={k: median(a + b) for k, (a, b) in trials.items()},
        drift=[k for k, (a, b) in trials.items() if abs(median(b) / median(a) - 1) > 0.03],
    )


def verify(
    root: Path,
    workload: str,
    *,
    pilot: bool = False,
    dot: bool = False,
    revision: str | None = None,
    devices: set | None = None,
) -> list:
    widths = [128, 8, 16, 32] + ([1] if dot else [])
    count = len(widths)
    result = []
    stamp = None
    if root.is_file():
        with lzma.open(root, "rb") as f:
            rows = [decode(line) for line in f]
        require(len(rows) == count * len(ROWS), "projection row population")
    else:
        require(
            {p.name for p in root.glob("rows-*.jsonl.gz")} == {f"rows-{m}.jsonl.gz" for m in ROWS},
            "projection row files",
        )
        rows = None
    for index, m in enumerate(ROWS):
        if rows is None:
            with gzip.open(root / f"rows-{m}.jsonl.gz") as infile:
                records = [strict(line) for line in infile]
        else:
            records = rows[count * index : count * index + count]
        require([r["width"] for r in records] == widths, "projection width set")
        require(
            all(r["identity"] == records[0]["identity"] for r in records),
            "mixed projection operands",
        )
        if stamp is None:
            stamp = records[0]["stamp"]
            require(
                (pilot or not stamp["dirty"])
                and (revision is None or stamp["commit"] == revision)
                and (devices is None or stamp["uuid"] in devices)
                and stamp["uuid"]
                and stamp["seed"] == 919
                and stamp["commit"]
                and all(digest(stamp["build"][k]) for k in ("source", "binary")),
                "projection origin",
            )
            if dot:
                code = stamp["build"]["code"]
                require(set(code) == set(map(str, widths)), "projection instruction set")
                for width in widths:
                    body = code[str(width)]
                    require(digest(body["sha256"]) and body["symbol"], "projection assembly")
                    ops = body["instructions"]
                    matrix = sum(n for k, n in ops.items() if k.startswith("HGMMA"))
                    if width == 1:
                        require(
                            not matrix
                            and min(ops[k] for k in ("FFMA", "LDS.128", "SHFL.DOWN", "SHFL.IDX"))
                            > 0,
                            "missing vector reduction",
                        )
                    else:
                        require(matrix > 0, "missing matrix math")
        result.extend(analyze(r, workload, m, stamp) for r in records)
    return result
