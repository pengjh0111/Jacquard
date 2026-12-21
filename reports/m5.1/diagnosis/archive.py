"""Collect the per-event clock differences and graph samples without build products."""

import json
import lzma
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from collect import summary
from events import columns

from build import load, path

here = Path(__file__).parent
root = Path(os.environ["JQ_DIAG"])
data = root / "data"


def combine(job):
    d, name, table = job
    dst = here / d / (name + ".csv")
    stem = "D3" if table == "items" else "timeline"
    with (root / (name + ".csv")).open("w") as f:
        f.write("w,route,b,layout," + columns[table].replace(" ", ",") + "\n")
        for p in sorted((root / "reduced" / stem).glob("*/" + table + ".csv")):
            w, route, b, case = p.parent.name.split("-")
            if d == "D8" and (
                case != "default" or route not in ["natural", "zipf:1.2"] or w not in ["W1", "W5"]
            ):
                continue
            if d == "D4" and case != "default":
                continue
            if d == "D5" and (
                w != "W1"
                or route not in ("natural", "uniform")
                or case not in (("repeat",) if table == "bootstrap_calls" else ("default", "small"))
            ):
                continue
            if d == "D1" and case in ("auto", "stream", "compute"):
                p = root / "reduced" / "mixed" / p.parent.name / p.name
            prefix = f"{w},{route},{b},{case},"
            for line in p.read_text().splitlines():
                f.write(prefix + line + "\n")
    src = root / (name + ".csv")
    if src.stat().st_size > 1000000:
        # Bytewise delta-free CSV. Preserve the original clock quantization.
        with lzma.open(str(dst) + ".xz", "wb", preset=6) as f:
            f.write(src.read_bytes())
        compressed = Path(str(dst) + ".xz")
        if compressed.stat().st_size > 5000000:
            content = compressed.read_bytes()
            for i in range(0, len(content), 4000000):
                Path(str(compressed) + "." + str(i // 4000000)).write_bytes(
                    content[i : i + 4000000]
                )
            compressed.unlink()
    else:
        shutil.copy(src, dst)


def save(p, rows):
    with p.open("w") as f:
        for r in rows:
            print(json.dumps(r, separators=(",", ":")), file=f)


def records(d):
    for p in sorted((data / d).glob("*.json")):
        r = json.loads(p.read_text())
        if "error" in r:
            if d == "D9":
                assert r["case"].endswith("16"), r
            else:
                assert d == "D7" and r["route"] == "natural" and r["case"] == "D4", r
            r["error"] = (
                "route.splits outside [1,8]"
                if d == "D9"
                else "static_assert(sizeof(Storage)<=Config::smem) failed"
            )
        if d in ("D2", "D10"):
            r["timed"] = json.loads((data / (d + "_boundaries") / p.name).read_text())
        if d in ("D3", "timeline", "mixed") and p.with_suffix(".npy").exists():

            class Info:
                pass

            e = Info()
            e.artifact = load(
                path(r["w"], "internal" if r["route"] == "natural" else "external", r["n"])
            )
            r.update(summary(np.load(p.with_suffix(".npy")), e))
        if d == "D9" and "error" not in r:
            j = np.load(p.with_suffix(".npz"))
            t, a = j["t"], j["a"]
            # Track each selecting warp, including a second token when B exceeds grid warps.
            starts = {}
            reduce = []
            top = []
            for _warp, ts, k, x in a.tolist():
                if k == 24:
                    starts[x] = ts
                if k == 25:
                    reduce.append(ts - starts[x])
                    starts[x] = ts
                if k == 26:
                    top.append(ts - starts[x])
            k = a[a[:, 2] == 20]
            sm = k[:, 0] // (
                load(path(r["w"], "internal", r["n"])).manifest["kernels"][0]["threads"] // 32
            )
            wait = a[a[:, 2] == 22]
            sw = wait[:, 0] // (
                load(path(r["w"], "internal", r["n"])).manifest["kernels"][0]["threads"] // 32
            )
            r["parts"] = [
                int(np.median(arr))
                for arr in (
                    k[:, 1] - t[sm, 1],
                    t[sm, 2] - k[:, 1],
                    reduce,
                    top,
                    t[sw, 3] - wait[:, 1],
                )
            ]
            r["body_max"] = int(max(k[:, 1] - t[sm, 1]))
        yield r


def main():
    columns.update(
        expert=(
            "lease expert owner h_plan issue_plan miss_plan first_timing miss_timing "
            "tests issue_timing pack_plan"
        ),
        span=(
            "lease col0 col1 span_producers producers h_ns completion_ns "
            "conservative_ns publication_ns"
        ),
        idle="sm up down gap",
    )
    mapping = [
        ("D1", "transitions", "transitions"),
        ("D1", "step_overlap", "step_overlap"),
        ("D3", "items", "items"),
        ("D4", "opening_cta", "opening_cta"),
        ("D4", "packed", "packed"),
        ("D4", "readiness", "readiness"),
        ("D5", "bootstrap_calls", "bootstrap_calls"),
        ("D5", "controller", "rounds"),
        ("D5", "opening", "opening_cta"),
        ("D6", "expert_timeline", "expert"),
        ("D6", "kspan", "span"),
        ("D6", "idle", "idle"),
    ] + [("D8", k, k) for k in ["rounds", "moves", "exit"]]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(combine, mapping))

    for d, names in {
        "D1": ["operations", "lease64"],
        "D3": ["combine"],
        "D4": ["bootstrap", "pack"],
        "D5": ["icache", "control4", "control16", "control64", "control128", "control256"],
        "D7": ["sources"],
        "D11": ["reuse"],
    }.items():
        for n in names:
            shutil.copy(data / (n + ".jsonl"), here / d / (n + ".jsonl"))
    shutil.copy(data / "sizes.csv", here / "D5/sizes.csv")
    save(here / "D1/captures.jsonl", records("timeline"))
    save(here / "D1/mixed.jsonl", records("mixed"))
    for i in [2, 3, 5, 6, 7, 9, 10, 11]:
        d = f"D{i}"
        save(here / d / "trials.jsonl", records(d))


if __name__ == "__main__":
    main()
