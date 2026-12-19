"""Validate the clean schema-4 profile against the raw group files and report fit quality."""

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent


def score(y, prediction):
    center = mean(y)
    residual = sum((a - b) ** 2 for a, b in zip(y, prediction, strict=True))
    spread = sum((v - center) ** 2 for v in y)
    return 1 - residual / spread if spread else float(not residual)


def main():
    (profile,) = (HERE.parents[3] / "calibration").glob("*.json")
    data = json.loads(profile.read_text())
    assert data["schema"] == 4
    groups = {}
    for path in sorted((HERE / "raw").glob("calibration_*.json")):
        name = path.stem.removeprefix("calibration_")
        entry = json.loads(path.read_text())
        assert entry["device"]["key"] == data["device"]["key"]
        assert not entry["stamp"]["dirty"] and entry["stamp"] == data["stamps"][name]
        assert entry["group"] == data["groups"][name], name
        groups[name] = entry["rows"]
    assert groups.keys() == data["groups"].keys()
    rows = [
        "# Calibration quality",
        "",
        "Values and raw rows match the installed device profile.",
        "The remaining groups use measured medians or interpolation between measured points.",
        "Only unit and step estimate affine costs.",
        "",
        "| Group | Raw rows |",
        "|---|---:|",
    ]
    rows += [f"| {name} | {len(values)} |" for name, values in groups.items()]
    rows += [
        "",
        "## Production chain fits",
        "",
        "Each observation is the median chain time for one depth and activation setting.",
        "Down-projection fits pool the settings sharing the same TMA key.",
        "",
        "| Key | Points | Page ns | Fixed ns | R² |",
        "|---|---:|---:|---:|---:|",
    ]
    unit = data["groups"]["unit"]
    points = defaultdict(list)
    for item in groups["unit"]:
        points[item["key"]].append((item["pages"], median(item["ns"])))
    bad = []
    for key, samples in sorted(points.items()):
        slope, offset = unit[key + "_page"], unit[key + "_fixed"]
        r = score([y for x, y in samples], [slope * x + offset for x, y in samples])
        assert math.isclose(r, unit[key + "_r2"], abs_tol=1e-8)
        if r < 0.9:
            bad.append(key)
        rows.append(f"| {key} | {len(samples)} | {slope:.2f} | {offset:.2f} | {r:.4f} |")
    rows += ["", f"{len(bad)} of {len(points)} unit fits fall below 0.9."]
    if bad:
        rows += [
            "",
            "These observations include variable operand waits and contention.",
            "Clipping a negative intercept changes the optimum. The residuals below",
            "are measured minus predicted ns by page count, including repeats.",
            "The sample does not isolate the contribution of each source.",
            "",
        ]
        for key in bad:
            diffs = [
                f"{x} pages {y - unit[key + '_page'] * x - unit[key + '_fixed']:+.0f}"
                for x, y in points[key]
            ]
            rows += [f"- {key} — " + ", ".join(diffs)]
    rows += [
        "",
        "## Resident MMA step",
        "",
        "The slope and intercept are medians of paired differences.",
        "R² here compares the two median endpoints. Two depths cannot validate linearity.",
        "",
        "| S | N | In flight | R² |",
        "|---:|---:|---:|---:|",
    ]
    for item in groups["step"]:
        axes = item["args"]
        y = [item[t + "_ns"]["median"] for t in ("short", "long")]
        pred = [
            item[t + "_pages"] * item["page_ns"]["median"] + item["command_ns"]["median"]
            for t in ("short", "long")
        ]
        rows.append(f"| {axes['s']} | {axes['n']} | {axes['inflight']} | {score(y, pred):.4f} |")
    (HERE / "fits.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
