"""Rebuild hot projection costs and shape accounting from bidirectional graph events."""

import gzip
import lzma
import math
import struct
from pathlib import Path
from statistics import median

from archive import strict
from driver_stamp import check as check_driver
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
            require(
                raw > 0
                and raw <= 3.4028234663852886e38
                and struct.unpack("<f", struct.pack("<f", raw))[0] == raw,
                "projection event",
            )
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


def paired_rows(
    records: list, workload: str, m: int, stamp: dict, *, complete: bool = False
) -> list:
    """Preserve the first measurement, even when one width forces a whole-key retry."""
    size = 18
    counts = {len(entry["records"]) for entry in records}
    require(counts in ({size}, {2 * size}), "projection attempt extent")
    attempts = counts.pop() // size
    timed = any("attempt" in rec for row in records for rec in row["records"])
    by_width = [[] for _ in records]
    last = 0
    for attempt in range(attempts):
        for width, entry in enumerate(records):
            runs = entry["records"][attempt * size : (attempt + 1) * size]
            reduced = analyze(entry | dict(records=runs), workload, m, stamp)
            if attempt:
                require(
                    all(
                        a["errors"] == b["errors"]
                        for a, b in zip(entry["records"][:size], runs, strict=True)
                    ),
                    "projection retry output",
                )
            if timed:
                for ordinal, run in enumerate(runs):
                    require(
                        run["attempt"] == attempt
                        and run["ordinal"] == ordinal
                        and 0 <= last < run["started"] < run["finished"],
                        "projection trial sequence",
                    )
                    last = run["finished"]
                    for side in ("before", "after"):
                        for key in ("clocks.sm", "clocks.mem", "temperature.gpu", "power.draw"):
                            v = float(run[side][key])
                            require(math.isfinite(v) and v > 0, "projection trial state")
            by_width[width].append(reduced)
    retry = any(items[0]["drift"] for items in by_width)
    require(attempts == 1 or retry, "unnecessary projection retry")
    missing = retry and attempts == 1
    require(not (complete or timed) or not missing, "missing whole-row projection retry")
    require(not (complete or attempts == 2) or timed, "projection observation metadata")
    return [
        items[-1]
        | dict(
            attempts=[dict(median=r["median"], drift=r["drift"]) for r in items],
            missing_retry=missing,
            observed_state=timed,
        )
        for items in by_width
    ]


def verify(
    root: Path,
    workload: str,
    *,
    pilot: bool = False,
    dot: bool = False,
    revision: str | None = None,
    devices: set | None = None,
    complete: bool = False,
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
            if complete or "driver" in stamp:
                check_driver(stamp, pilot=pilot)
                require(
                    stamp["pilot"] is pilot and not stamp["gpu"]["other_processes"],
                    "projection driver origin",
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
        result.extend(paired_rows(records, workload, m, stamp, complete=complete))
    return result


def faults(path: Path) -> None:
    """Controlled clocks on a separate copy of an observed projection row."""
    from copy import deepcopy

    from evidence import Reject

    with lzma.open(path, "rb") as src:
        rows = [decode(line) for line in src]
    first = [row for row in rows if row["m"] == rows[0]["m"]]
    stamp = first[0]["stamp"]
    state = dict.fromkeys(("clocks.sm", "clocks.mem", "temperature.gpu", "power.draw"), 1)
    clock = 0
    for attempt in range(2):
        for entry in first:
            if attempt:
                entry["records"].extend(deepcopy(entry["records"]))
            for ordinal, run in enumerate(entry["records"][attempt * 18 :]):
                run.update(
                    before=state,
                    after=state,
                    attempt=attempt,
                    ordinal=ordinal,
                    started=clock + 1,
                    finished=clock + 2,
                )
                clock += 2
                ms = 2.0 if not attempt and entry is first[0] and ordinal == 0 else 1.0
                run["timing"].update(events_ms=[ms] * 50, samples_us=[500 * ms] * 50)

    def read(records):
        return paired_rows(records, first[0]["w"], first[0]["m"], stamp, complete=True)

    result = read(first)
    require(
        result[0]["attempts"][0]["drift"] == ["L0/up"]
        and all(len(i["attempts"]) == 2 and not i["drift"] for i in result),
        "projection retry fixture",
    )
    for reason in (
        "projection attempt extent",
        "missing whole-row projection retry",
        "projection trial sequence",
        "projection trial state",
        "unnecessary projection retry",
        "projection graph",
    ):
        data = deepcopy(first)
        trial = data[0]["records"]
        if reason == "projection attempt extent":
            del trial[18:]
        elif reason == "missing whole-row projection retry":
            for entry in data:
                del entry["records"][18:]
        elif reason == "projection trial sequence":
            trial[18]["attempt"] = 0
        elif reason == "projection trial state":
            trial[1]["after"] = dict(state, **{"power.draw": 0})
        elif reason == "unnecessary projection retry":
            trial[0]["timing"] = deepcopy(trial[18]["timing"])
        else:
            trial[18]["timing"]["events_ms"].pop()
        try:
            read(data)
        except Reject as exc:
            require(str(exc) == reason, "projection retry rejection")
        else:
            raise Reject("accepted " + reason)
        print("projection fault", reason)
