"""Generate the E0 comparisons from device samples, including exclusions."""

import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path


def analyze(path: Path) -> None:
    def read(name):
        obj = json.loads((path / (name + ".json")).read_text())
        if obj["dirty"]:
            raise RuntimeError("E0 requires clean input")
        return obj

    service = read("p15_service")
    grid = read("p14_fragments")
    menu = read("menu")
    assert grid["commit"] == service["commit"] == menu["commit"]
    sms = grid["device"]["sms"]
    assert grid["device"]["uuid"] == service["device"]["uuid"]
    lines = [f"GPU {grid['device']['name']} at {grid['commit']}", ""]

    def table(title, fields, rows):
        lines.extend(
            ["### " + title, "", "| " + " | ".join(fields) + " |", "|" + "---|" * len(fields)]
        )
        for row in rows:
            lines.append(
                "| "
                + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row)
                + " |"
            )
        lines.append("")

    samples = [r for r in grid["rows"] if r["status"] == "ok"]
    for r in samples:
        r["time"] = st.median(r["ns"])
    table("Coverage", ["Status", "Count"], Counter(r["status"] for r in grid["rows"]).items())
    valid = [r for r in service["rows"] if r["status"] == "ok"]
    stream = [r for r in valid if "k" in r]
    peak = []
    for active in sorted({r["active"] for r in stream}):
        for k in (64, 128, 256):
            a = [r for r in stream if r["active"] == active and r["k"] == k]
            best = max(a, key=lambda r: r["rate"])
            near = min(r["depth"] for r in a if r["rate"] >= 0.95 * best["rate"])
            peak.append(
                [
                    active,
                    k,
                    max(r["depth"] for r in a),
                    best["depth"],
                    near,
                    near * k / 8,
                    best["rate"],
                    best["rate"] * active / 1000,
                ]
            )
    table(
        "Cold weight stream",
        ["SMs", "PageK", "Max D", "Peak D", "First D at 95%", "KiB at 95%", "B/ns/SM", "TB/s"],
        peak,
    )
    table(
        "Four-slot acquire and return",
        ["Units per slot", "ns"],
        [(r["stride"], st.median(r["ns"])) for r in valid if "stride" in r],
    )
    table(
        "Isolated pack of 4096 BF16 columns",
        ["Tokens", "ns", "ns/token"],
        [(r["n"], st.median(r["ns"]), st.median(r["ns"]) / r["n"]) for r in valid if "n" in r],
    )

    def groups(rows, fields):
        result = defaultdict(list)
        for r in rows:
            result[tuple(r[k] for k in fields)].append(r)
        return result

    table(
        "Assembler menu",
        ["Family", "S", "Cap", "Accepted N", "Rejected N"],
        [
            (
                "token" if t else "row",
                s,
                c,
                ", ".join(str(r["n"]) for r in a if r["legal"]),
                ", ".join(str(r["n"]) for r in a if not r["legal"]) or "none",
            )
            for (t, s, c), a in sorted(groups(menu["rows"], ["token", "s", "cap"]).items())
        ],
    )
    solo = [r for r in samples if not r["pair"] and not r["source"]]
    best = []
    for (a, t, n, s), rows in sorted(groups(solo, ["active", "token", "n", "s"]).items()):
        r = max(rows, key=lambda r: r["rate"])
        best.append(
            [
                a,
                "token" if t else "row",
                n,
                s,
                r["k"],
                r["depth"],
                r["pre"],
                "delegated" if r["delegate"] else "self",
                r["time"],
                r["rate"],
            ]
        )
    table(
        "Best gathered weight rate by shape",
        ["SMs", "Family", "N", "S", "K", "D", "Pre", "Feed", "ns/page", "B/ns/SM"],
        best,
    )
    fields = ["active", "token", "n", "s", "k", "depth", "pre", "source", "pair", "delegate"]
    pack = {r["n"]: st.median(r["ns"]) for r in valid if "n" in r}

    def paired(data, field, b, adjust=False, divide=False):
        diffs = []
        for rows in groups(data, [f for f in fields if f != field]).values():
            times = {r[field]: r["time"] for r in rows}
            if 0 not in times or b not in times:
                continue
            cost = times[b]
            if adjust:
                n = 64 if rows[0]["token"] else rows[0]["n"]
                cost += pack[n] * rows[0]["k"] / 4096
            diffs.append(cost / times[0] / (2 if divide else 1))
        if not diffs:
            return ["n/a"] * 3
        return [len(diffs), sum(v < 1 for v in diffs), st.geometric_mean(diffs)]

    ratios = []
    for a in (1, sms):
        rows = [r for r in samples if r["active"] == a and not r["pair"]]
        gather = [r for r in rows if not r["source"]]
        for label, field, b in [
            ("delegated/self", "delegate", 1),
            ("pre 1/off", "pre", 1),
            ("pre full/off", "pre", -1),
        ]:
            if b < 0:
                selection = [
                    r | dict(pre=int(r["pre"] > 0)) for r in gather if r["pre"] in (0, r["depth"])
                ]
            else:
                selection = gather
            ratios.append([a, label, *paired(selection, field, abs(b))])
        ratios.append([a, "resident/gather", *paired(rows, "source", 2)])
        for b in (1, 2):
            ratios.append(
                [
                    a,
                    ["", "weight", "activation"][b] + " shared / two solo",
                    *paired(
                        [r for r in samples if r["active"] == a and not r["source"]],
                        "pair",
                        b,
                        divide=True,
                    ),
                ]
            )
        for n in (8, 16, 32, 64):
            raw = [r for r in rows if r["n"] == n and not r["token"]]
            ratios.append([a, f"dense/gather N={n}", *paired(raw, "source", 1)])
            ratios.append([a, f"pack+dense/gather N={n}", *paired(raw, "source", 1, True)])
    table("Matched time ratios", ["SMs", "Comparison", "Pairs", "Wins", "Geomean"], ratios)
    lines.extend(
        [
            "Each ratio divides the first alternative by the second. "
            "A win means a ratio below one. The packed ratio charges one distributed "
            "pack per 4096-element K span and one row tile. Additional row tiles can "
            "amortize this charge. Resident time excludes initial placement. The "
            "cooperative ratio divides a paired duration by two solo durations. "
            "These ratios omit overlap across independent executors.",
            "",
        ]
    )
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, active in zip(axes, [1, sms], strict=True):
        for k, color in zip((64, 128, 256), ("#006e74", "#ce5818", "#584193"), strict=True):
            data = [r for r in stream if r["active"] == active and r["k"] == k]
            ax.plot(
                [r["depth"] * k / 8 for r in data],
                [r["rate"] for r in data],
                ".-",
                color=color,
                label=f"PageK {k}",
            )
        ax.grid(axis="y", alpha=0.25)
        ax.set_xlabel("In-flight weight bytes per SM (KiB)")
        ax.set_title(f"{active} active SM" + ("s" if active > 1 else ""))
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Cold weight stream (B/ns per SM)")
    axes[1].legend(frameon=False)
    fig.savefig(path / "stream.png", dpi=150)
    (path / "results.md").write_text("\n".join(lines))


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
