"""Build the report tables from clean, stamped observations."""

import json
import subprocess
from itertools import groupby, product
from pathlib import Path
from statistics import mean, median

root = Path(__file__).resolve().parents[2] / "results"


def checked(record: dict) -> dict:
    meta = record["stamp"]
    if meta["dirty"] or not meta["command"] or not meta["commit"]:
        raise ValueError(f"Unusable provenance {meta}")
    return record


def read(name: str) -> dict:
    return checked(json.loads((root / f"{name}.json").read_text()))


def lines(name: str) -> list[dict]:
    return [checked(json.loads(line)) for line in (root / f"{name}.jsonl").read_text().splitlines()]


def row(*values) -> None:
    print("|", " | ".join(map(str, values)), "|")


def header(*columns) -> None:
    print()
    row(*columns)
    row(*(["---"] * len(columns)))


def key(point: dict) -> tuple:
    return point["routing"], point["bucket"]


def latency() -> None:
    runs = {}
    flags = []
    devices = set()
    for method in ("m15", "m3", "m4", "m45"):
        sets = [read(method + suffix) for suffix in "abc"]
        devices.update(s[k]["uuid"] for s in sets for k in ("before", "after"))
        assert len({s["stamp"]["commit"] for s in sets}) == 1
        for a, b, c in zip(*(s["rows"] for s in sets), strict=True):
            assert key(a) == key(b) == key(c)
            samples = [r["samples_us"] for r in (a, b, c)]
            assert all(len(x) == 50 for x in samples)
            first, second, repeat = map(median, samples)
            delta = second / first - 1
            if abs(delta) > 0.03:
                flags.append((method, *key(a), f"{delta:+.1%}", f"{repeat:.2f}"))
            time = median(samples[0] + samples[1])
            runs[method, key(a)] = time, time / mean((a["sol_us"], b["sol_us"]))
    assert len(devices) == 1
    header("Route", "B", "M1.5", "M3", "M4", "M4.5", "vs M1.5", "SoL ×", "Wait", "Weight", "Act")
    for point in lines("profile"):
        k = key(point)
        t = point["trace"]
        old = runs.get(("m15", k))
        new, sol = runs["m45", k]
        row(
            *k,
            f"{old[0]:.2f}" if old else "—",
            *(f"{runs[m, k][0]:.2f}" for m in ("m3", "m4", "m45")),
            f"{new / old[0] - 1:+.1%}" if old else "—",
            f"{sol:.2f}",
            *(f"{t[n]:.1%}" for n in ("operand_wait", "weight_wait", "act_wait")),
        )
    header("Build", "Route", "B", "Reverse vs forward", "Repeat µs")
    for values in flags:
        row(*values)


def timeline() -> None:
    header("Route", "B", "Build", "X", "Logits", "IDs", "Plan", "Plan − IDs", "Weight", "Expert")
    for a, b in zip(lines("e2_before"), lines("timeline"), strict=True):
        assert key(a) == key(b)
        for label, point in [("WP2", a), ("WP12", b)]:
            t = point["trace"]
            names = (
                "x_ready",
                "logits_done",
                "ids_visible",
                "plan_done",
                "planning",
                "first_weight",
                "first_expert",
            )
            row(
                *key(point),
                label,
                *(f"{t[n + '_ns'] / 1000:.2f}" if n + "_ns" in t else "—" for n in names),
            )


def ablations() -> None:
    for name in [
        *(f"wp{i:02d}" for i in range(2, 13)),
        "mechanisms",
        "producers",
        "resident",
        "inflight",
        "cuts",
    ]:
        data = lines(name)
        for (case, route), points in groupby(data, lambda p: (p["case"], p["routing"])):
            batch = list(points)
            if (
                route == "natural"
                and case == "base"
                and (name == "wp02" or not name.startswith("wp"))
            ):
                header("Grid", "Case", "Route", *(p["bucket"] for p in batch))
            cells = []
            for p in batch:
                if p["status"] == "invalid":
                    cells.append("invalid")
                    continue
                t = p["trace"]
                cell = f"{p['latency_us']['median']:.1f} / {t['operand_wait']:.1%}"
                if name == "cuts":
                    cell += f" / {t['imbalance']:.2f}"
                cells.append(cell)
            row(name, case, route, *cells)


def resources() -> None:
    fills = {}
    for name in ("profile", "shared_ext", "small_f16", "synthetic"):
        for p in lines(name):
            if p["routing"] == "natural" or name == "shared_ext":
                fills[Path(p["spec"]).stem, p["bucket"]] = p["trace"]["fill"]
    dispatch = {len(r["widths"]): r["median"] for r in read("calibration_dispatch")["rows"]}
    header(
        "Spec",
        "B",
        "N",
        "Fill",
        "Code B",
        "SMEM B",
        "Regs",
        "Stack",
        "Stores",
        "Loads",
        "LDL+STL",
        "Dispatch cycles¹",
    )
    for r in read("resources")["rows"]:
        row(
            r["spec"],
            r["bucket"],
            ",".join(map(str, r["variants"])),
            f"{fills[r['spec'], r['bucket']]:.1%}",
            *(r[k] for k in ("bytes", "smem", "registers", "stack", "spill_stores", "spill_loads")),
            sum(r["local_frames"].values()),
            dispatch[len(r["variants"])],
        )
    header(
        "Producer regs", "Max stack", "Max stores", "Max loads", "Planner LDL+STL", "All LDL+STL"
    )
    for name in ("reg40", "reg112", "reg128", "resources"):
        data = read(name)
        rows = data["rows"]
        row(
            data["producer"] or "WP12",
            *(max(r[k] for r in rows) for k in ("stack", "spill_stores", "spill_loads")),
            sum(r["local_frames"].get("plan_lines.cuh", 0) for r in rows),
            sum(sum(r["local_frames"].values()) for r in rows),
        )


def calibration() -> None:
    filename = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "27c3cf2", "calibration"], text=True
    ).splitlines()
    (path,) = [p for p in filename if p.endswith(".json")]
    old = json.loads(subprocess.check_output(["git", "show", f"27c3cf2:{path}"]))["groups"]["step"][
        "ss"
    ]
    samples = read("calibration_step")["rows"]
    times = {(v["args"]["s"], v["args"]["n"], v["args"]["inflight"]): v for v in samples}
    header("States", "N", "M4 ns", "K1 page ns", "K2 page ns", "K1 fixed ns", "K2 fixed ns")
    for (s, n), value in zip(product(*old["axes"]), old["values"], strict=True):
        row(
            s,
            n,
            value,
            *(
                f"{times[s, n, k][metric]['median']:.2f}"
                for metric in ("page_ns", "command_ns")
                for k in (1, 2)
            ),
        )
    header("Widths", "Code B", "p10 cycles", "Median cycles", "p90 cycles")
    for r in read("calibration_dispatch")["rows"]:
        row(len(r["widths"]), r["code_bytes"], r["p10"], r["median"], r["p90"])


if __name__ == "__main__":
    for i, table in enumerate((latency, timeline, ablations, resources, calibration), 1):
        print(f"<!-- E{i} -->")
        table()
        print()
