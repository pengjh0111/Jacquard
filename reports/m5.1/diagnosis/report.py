"""Recompute cross-table results, check coverage and refresh the numerical appendix."""

from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
from analyze import geo, groups, percent, raw, read, table

base = Path(__file__).resolve().parent


def data(name: str) -> list[dict]:
    return read(base / (name + ".csv"))


def samples(label: str) -> list[dict]:
    return raw(base / label / "trials.jsonl")


def audit() -> str:
    devices = {
        int(x[0]): x[1].removeprefix("GPU-")
        for line in (base / "env.txt").read_text().splitlines()
        if len(x := line.split(", ")) >= 3 and x[1].startswith("GPU-")
    }
    commits = (base / "check.log").read_text().splitlines()
    assert commits[0].startswith("b40d872")
    sass = (base / "D5/sass.txt").read_text()
    assert sass.count("SASS identical True") == 4
    stamps = []

    def device(j: dict, gpu: int) -> None:
        assert j["commit"].startswith("835eef4") and not j["dirty"]
        assert int(j["gpu"]["index"]) == gpu and j["uuid"] == devices[gpu]
        stamps.append(gpu)

    checks = []
    for i, n, reject, gpu in [
        (2, 480, 0, 1),
        (3, 144, 0, 0),
        (5, 6, 0, 2),
        (6, 72, 0, 2),
        (7, 24, 6, 0),
        (9, 180, 36, 0),
        (10, 480, 0, 2),
        (11, 45, 0, 0),
    ]:
        name = "D" + str(i)
        g = samples(name)
        assert len(g) == n and len({(x["w"], x["route"], x["b"], x["case"]) for x in g}) == n
        assert sum("error" in x for x in g) == reject
        for x in g:
            device(x["stamp"], gpu)
            if "error" in x:
                assert (i == 7 and x["case"] == "D4" and x["route"] == "natural") or (
                    i == 9 and x["case"].endswith("16")
                )
                continue
            assert np.isfinite(x.get("max_error", x.get("error_max")))
            if i in [2, 10]:
                j = x["timed"]
                device(j["stamp"], gpu)
                if i == 2 or j.get("same_cut"):
                    assert j["bitwise"]
            if i in (5, 6, 7) or x["case"] == "release":
                assert x["bitwise"]
        graph = [r["runs"] for r in g if "runs" in r]
        assert all(len(row) == 1 + (row[0]["drift"] > 0.03) for row in graph)
        checks.append(
            [
                name,
                gpu,
                n,
                n - reject,
                reject,
                len(graph),
                sum(len(r) == 2 for r in graph),
                sum(r[-1]["drift"] > 0.03 for r in graph),
            ]
        )
    hist = raw(base / "D1/captures.jsonl")
    assert len(hist) == 170
    mixed = raw(base / "D1/mixed.jsonl")
    assert len(mixed) == 36
    for r in hist + mixed:
        device(r["stamp"], 2)
        assert "error" not in r
    for label, gpu in [
        ("D1/operations", 2),
        ("D1/lease64", 2),
        ("D3/combine", 0),
        ("D4/pack", 2),
        ("D4/bootstrap", 2),
        ("D5/icache", 2),
        ("D7/sources", 0),
        ("D11/reuse", 0),
    ]:
        v = raw(base / (label + ".jsonl"))
        device(v[0], gpu)
        assert v[1]["uuid"] == "GPU-" + devices[gpu]
    for w in (4, 16, 64, 128, 256):
        v = raw(base / f"D5/control{w}.jsonl")
        assert v[0]["uuid"] == "GPU-" + devices[2] and v[-1]["status"] == "ok"
    assert len(data("D2/best")) == 48 and len(data("D10/best")) == 32
    return table(
        ["set", "GPU", "rows", "accepted", "rejected", "ABBA", "retry", "final drift >3%"], checks
    )


def digest() -> str:
    parts = ["# Recomputed checks and cross-table statistics", audit()]
    overhead = []
    for k, g in groups(data("D1/overhead"), lambda r: r["instrument"]):
        overhead.append(
            [
                k,
                len(g),
                *percent([float(x["delta_us"]) for x in g]),
                median(float(x["ratio"]) for x in g),
            ]
        )
    parts.extend(
        [
            "## Observation overhead",
            table(["build", "pairs", "p10 µs", "median µs", "p90 µs", "median ratio"], overhead),
        ]
    )
    rows = data("D1/boundaries")
    dist = data("D1/distribution")
    cov = data("D1/overlap")
    out = []
    for (layout, b), g in groups(rows, lambda x: (x["layout"], int(x["b"]))):
        n = sum(int(x["count"]) for x in g)
        missing = sum(int(x["missing_pub"]) for x in g)
        assert missing == 0
        if layout == "repeat":
            continue
        lookup = {x["group"]: x for x in dist if x["layout"] == layout and int(x["b"]) == b}
        measured = [x for x in cov if x["layout"] == layout and int(x["b"]) == b]
        assert int(lookup["all"]["count"]) == n - missing
        out.append(
            [
                layout,
                b,
                n,
                missing,
                100 * sum(int(x["ahead_ns_nonzero"]) for x in measured) / (n - missing),
                *[float(lookup[k]["ns_p50"]) / 1000 for k in ("first", "later")],
            ]
        )
    parts.extend(
        [
            "## D1 publication and edge position",
            table(["menu", "B", "edges", "missing", "ahead %", "first µs", "later µs"], out),
        ]
    )
    fractions = []
    for (b, step), g in groups(
        [r for r in data("D1/step_overlap") if r["layout"] == "auto"],
        lambda r: (int(r["b"]), r["step"]),
    ):
        fractions.append(
            [
                b,
                step,
                sum(int(x["samples"]) for x in g),
                100 * sum(int(x["covered"]) for x in g) / sum(int(x["total"]) for x in g),
            ]
        )
    parts.extend(
        ["## D1 mixed auto coverage", table(["B", "service", "samples", "covered %"], fractions)]
    )
    contrast = []
    for (n, ref), g in groups(data("D2/contrasts"), lambda x: (x["case"], x["ref"])):
        contrast.append(
            [
                n,
                ref,
                geo(float(x["relative_speed"]) for x in g),
                geo(float(x["relative_speed"]) for x in g if x["b"] == "1024"),
            ]
        )
    parts.extend(
        ["## D2 ratio of paired speedups", table(["case", "control", "all", "B=1024"], contrast)]
    )
    sizes = data("D5/sizes")
    for k, g in groups(sizes, lambda r: (r["w"], r["routing"], r["build"])):
        if k[0] == "p13":
            continue
        totals = [
            sum(int(x["bytes"]) for x in g if x["type"] == name)
            for name in ("text", "line", "stack")
        ]
        assert len(set(totals)) == 1, k
    boot = data("D4/bootstrap")
    parts.extend(
        [
            "## D4 first call at W=131",
            table(
                ["experts", "ns"],
                [
                    [
                        e,
                        median(
                            int(x["total"]) for x in g if x["workers"] == "131" and x["hot"] == "0"
                        ),
                    ]
                    for e, g in groups(boot, lambda r: int(r["experts"]))
                ],
            ),
        ]
    )
    parts.extend(
        [
            "## D5 P5 graph speedup",
            str(
                round(geo(x["runs"][-1]["A"][1] / x["runs"][-1]["B"][1] for x in samples("D5")), 5)
            ),
        ]
    )
    errors = data("D6/replay/validation")
    assert len(errors) == 132
    parts.extend(
        [
            "## D6 replay accuracy",
            table(
                ["layout", "n", "used", "median absolute %"],
                [
                    [
                        k,
                        len(g),
                        sum(int(x["eligible"]) for x in g),
                        100 * median(abs(float(x["error"])) for x in g),
                    ]
                    for k, g in groups(errors, lambda x: x["layout"])
                ],
            ),
        ]
    )
    parts.extend(
        [
            "## D7 production speedup",
            table(
                ["workload", "D", "ratio"],
                [
                    [*k, geo(float(x["speed"]) for x in g)]
                    for k, g in groups(data("D7/depth"), lambda x: (x["w"], x["case"]))
                ],
            ),
        ]
    )
    moves = data("D8/moves")
    exits = data("D8/exit")
    rounds = data("D8/rounds")
    intervals = []
    for a, z in [
        ("notify", "controller"),
        ("notify", "final_begin"),
        ("final_begin", "final_end"),
        ("final_end", "exit"),
        ("notify", "exit"),
    ]:
        intervals.append(
            [z + " minus " + a, *percent([(int(x[z]) - int(x[a])) / 1000 for x in exits])]
        )
    for g, k in [(exits, "poll50"), (moves, "early"), (moves, "forecast_gain")] + [
        (rounds, k) for k in ["samples", "candidates", "transfers", "mail", "sleep", "total"]
    ]:
        intervals.append([k, *percent([int(x[k]) / 1000 for x in g])])
    parts.extend(
        [
            "## D8 controller and transfer intervals",
            f"{len(rounds)} rounds and {len(moves)} transfers.",
            table(["interval", "p10 µs", "median µs", "p90 µs"], intervals),
        ]
    )
    flags = Counter(x["timed"].get("same_cut") for x in samples("D10"))
    parts.extend(
        [
            "## D10 equal cut check",
            f"All {flags[True]} equal-cut two-part trials passed bitwise comparison. "
            f"{flags[False]} had different cuts.",
        ]
    )
    parts.extend(
        [
            "## D11 reuse",
            table(
                ["pass", "B/ns/SM"],
                [
                    [i, 2**20 / median(float(x["median"]) for x in g)]
                    for i, g in groups(data("D11/reuse"), lambda x: x["pass"])
                ],
            ),
        ]
    )
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    (base / "audit.md").write_text(digest())
