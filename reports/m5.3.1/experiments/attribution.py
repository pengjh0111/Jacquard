"""Recompute the paired diagnostic contrasts without treating replays as independent keys."""

import lzma
from pathlib import Path
from statistics import geometric_mean

import numpy as np
from archive import check_suite, mechanism_keys, point_record, serial
from evidence import require
from matrix import GROUPS, SUITES, WORKLOADS


def matched(point: dict) -> dict:
    groups = point["groups"]
    key = tuple(point["key"])
    w, route, b = key
    attempts = {name: len(group["attempts"]) for name, group in groups.items()}
    last = {name: group["attempts"][-1] for name, group in groups.items()}
    drift = {name: group["drift"] for name, group in last.items() if group["drift"]}

    def times(attempt):
        return {
            g: {m: v["attempts"][attempt]["results"][m]["median"] for m in GROUPS[g]}
            for g, v in groups.items()
        }

    def ratios(sample):
        release = sample["release"]
        baseline, n, peer = (release[m] for m in GROUPS["release"])
        results = {"R53/N": baseline / n, "peer/N": peer / n, "N/peer": n / peer}
        for prefix in ("", "bounded-"):
            if prefix + "construction" not in sample:
                continue
            f0, f1a = (sample[prefix + "construction"][m] for m in GROUPS["construction"])
            f1b, f2 = (sample[prefix + "selection"][m] for m in GROUPS["selection"])
            results.update(
                {
                    prefix + k: v
                    for k, v in {
                        "F0/peer": f0 / peer,
                        "F1/F0": f1a / f0,
                        "F2/F1": f2 / f1b,
                        "F1b/F1a": f1b / f1a,
                    }.items()
                }
            )
        return results

    allocations = {}
    for name in groups:
        if not name.endswith(("selection", "construction")):
            continue
        methods = GROUPS[name]
        resources = [groups[name]["admission"][m]["run"]["physical"][0] for m in methods]
        allocations[name] = dict(
            equal=all(c["resources"] for c in point["comparison"] if c["group"] == name),
            values=[
                {
                    k: r[k]
                    for k in (
                        "active",
                        "registers",
                        "barriers",
                        "local",
                        "static",
                        "dynamic",
                        "cubin_bytes",
                    )
                }
                for r in resources
            ],
        )
    require(
        all(
            c["semantics"] and c["decomposition"] and c["placement"] and c["supply"]
            for c in point["comparison"]
        ),
        "work mismatch",
    )
    n = times(-1)
    return dict(
        key=key,
        uuid=point["uuid"],
        layers=point["layers"],
        drift=drift,
        attempts=attempts,
        shared=bool(WORKLOADS[w][-1]),
        median=n,
        first=ratios(times(0)),
        last=ratios(n),
        regression=n["release"]["jq-default"] > 1.03 * n["release"]["jq-r53"],
        allocations=allocations,
    )


def estimate(pairs: list) -> dict:
    if not pairs:
        return dict(count=0)
    values = np.log(np.array(pairs, dtype=np.float64))
    result = dict(count=len(pairs), geomean=geometric_mean(pairs), min=min(pairs), max=max(pairs))
    if len(pairs) > 1:
        # The whole key is the sampling unit. Preserve its paired numerator
        # and denominator and keep the original stratum cardinalities.
        rng = np.random.default_rng(0)
        indices = rng.integers(0, len(pairs), size=(10000, len(pairs)))
        result["key_bootstrap_95"] = np.exp(
            np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
        ).tolist()
    return result


def summarize(root: Path, suite: str, *, workload: str | None = None) -> dict:
    require(workload is None or suite == "mechanisms", "unexpected paired shard")
    keys = SUITES[suite] if workload is None else mechanism_keys(workload)
    (revision,) = check_suite(root, suite, keys, 919)
    rows = {}
    for path in sorted(root.glob("points-*.jsonl.xz")):
        for line in lzma.decompress(path.read_bytes()).splitlines():
            item = matched(point_record(line))
            rows[tuple(item["key"])] = item
    all_rows = [rows[k] for k in keys if k[1] != "captured"]
    bridges = [rows[k] for k in keys if k[1] == "captured"]
    scopes = {"all": all_rows}
    for row in all_rows:
        w, route, b = row["key"]
        band = "1-4" if b <= 4 else "8" if b == 8 else "16-256" if b <= 256 else "512-1024"
        for label in (w, route, "batch " + band, "shared" if row["shared"] else "routed only"):
            scopes.setdefault(label, []).append(row)

    def clean(row, metric):
        prefix = "bounded-" if metric.startswith("bounded-") else ""
        d = row["drift"]
        peers = d.get("release", [])
        x = d.get(prefix + "construction", [])
        y = d.get(prefix + "selection", [])
        return {
            "R53/N": not set(peers).intersection(("jq-default", "jq-r53")),
            "peer/N": not set(peers).intersection(("jq-default", "sglang-triton")),
            "N/peer": not set(peers).intersection(("jq-default", "sglang-triton")),
            "F0/peer": "jq-f0" not in x and "sglang-triton" not in peers,
            "F1/F0": not x,
            "F2/F1": not y,
            "F1b/F1a": "jq-f1" not in x + y,
        }[metric.removeprefix(prefix)]

    if bridges:
        scopes["layer-zero external"] = bridges
    estimates = {}
    for label, observations in scopes.items():
        estimates[label] = {}
        for k in all_rows[0]["last"]:
            estimates[label][k] = dict(
                first=estimate([p["first"][k] for p in observations]),
                last=estimate([p["last"][k] for p in observations]),
                no_drift=estimate([p["last"][k] for p in observations if not p["drift"]]),
                pair_clean=estimate([p["last"][k] for p in observations if clean(p, k)]),
            )
    report = dict(revision=revision, seed=919, suite=suite, rows=all_rows, estimates=estimates)
    if workload is not None:
        report["shard"] = workload
    if bridges:
        report["bridges"] = bridges
    return report


def verify(root: Path, suite: str, summary: Path | None = None) -> dict:
    result = summarize(root, suite)
    if summary:
        require(serial(result) == summary.read_bytes().rstrip(b"\n"), "diagnostic summary mismatch")
    return result
