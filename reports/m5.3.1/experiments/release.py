"""Match qualified native competitors to exact layer Graph timings, then aggregate by key."""

import hashlib
import lzma
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean

import numpy as np
from archive import check_suite, point_record, serial, strict
from evidence import Reject, numeric, require
from matrix import RELEASE, WORKLOADS

NORMAL = "jq-default"
PREVIOUS = "jq-r53"
FIXED = "sglang-triton"


def content(point: dict) -> str:
    run = point["groups"]["release"]["admission"][NORMAL]["run"]
    info = run["identity"]
    w, route, _ = point["key"]
    key = (w, route == "natural", info["valid"], info["inputs"], info["weights"])
    return hashlib.sha256(serial(key)).hexdigest()


def contrast(attempt: dict) -> dict:
    records = attempt["results"]
    require(
        {m for m in records if m.startswith("jq-")} == {NORMAL, PREVIOUS}
        and FIXED in records
        and all(v["graph"] and v["median"] > 0 for v in records.values()),
        "release boundary",
    )
    times = {m: obs["median"] for m, obs in records.items()}
    # An explicitly disabled tuner is a descriptive row. Library implementations
    # with no manual tuning interface retain their native identity.
    eligible = {
        m: times[m]
        for m, obs in records.items()
        if not m.startswith("jq-")
        and obs["source"] != "untuned"
        and obs.get("autotune") is not False
    }
    require(FIXED in eligible, "missing tuned reference")
    winner = min(eligible, key=lambda m: (times[m], m))
    n = times[NORMAL]
    ratios = {
        "R53/N": times[PREVIOUS] / n,
        "fixed/N": times[FIXED] / n,
        "peer/N": times[winner] / n,
        "N/peer": n / times[winner],
    }
    drift = set(attempt["drift"])
    clean = {
        k: not drift.intersection((NORMAL, peer))
        for k, peer in zip(ratios, (PREVIOUS, FIXED, winner, winner), strict=True)
    }
    return dict(
        ratios=ratios,
        clean=clean,
        winner=winner,
        ranked=sorted(eligible),
        drift=sorted(drift),
        regression=n > 1.03 * times[PREVIOUS],
        timing={m: [v[k] for k in ("p10", "median", "p90")] for m, v in records.items()},
    )


def point_row(point: dict) -> dict:
    group = point["groups"]["release"]
    traffic = point["traffic"]
    bw = point["bandwidth_Bps"]
    require(bw > 0 and traffic["sol_bytes"] > traffic["weight_bytes"] > 0, "traffic bound")
    attempts = group["attempts"]
    for attempt in attempts:
        derived = contrast(attempt)
        primary = attempt["results"][NORMAL]
        require(primary["speedups"].keys() == set(derived["ranked"]), "qualified ranking")
        for peer, ratio in primary["speedups"].items():
            numeric(ratio, attempt["results"][peer]["median"] / primary["median"], "pair speedup")
        numeric(primary["fastest_ratio"], derived["ratios"]["peer/N"], "strongest peer")
        for method, record in attempt["results"].items():
            observed = group["admission"][method]["run"]
            for k in (
                "method",
                "source",
                "config",
                "identity",
                "autotune",
                "api",
                "shared",
                "router_output",
            ):
                require(record.get(k) == observed.get(k), "release metadata " + k)
            numeric(
                record["sol_ratio"],
                record["median"] * bw / 1e6 / traffic["sol_bytes"],
                "lower bound ratio",
            )
    last = attempts[-1]["results"][NORMAL]
    return dict(
        key=point["key"],
        uuid=point["uuid"],
        content=content(point),
        layers=point["layers"],
        first=contrast(attempts[0]),
        last=contrast(attempts[-1]),
        attempts=len(attempts),
        traffic=traffic,
        lower_us=traffic["sol_bytes"] * 1e6 / bw,
        N_over_bound=last["sol_ratio"],
        jq_extra_bytes=last["jq_extra_bytes"],
    )


def estimate(rows: list, metric: str, mode: str) -> dict:
    turn = "first" if mode == "first" else "last"
    by_model = defaultdict(list)
    chosen = []
    for row in rows:
        data = row[turn]
        if (mode == "no_drift" and data["drift"]) or (mode == "pair" and not data["clean"][metric]):
            continue
        ratio = data["ratios"][metric]
        by_model[row["key"][0]].append(ratio)
        chosen.append((ratio, row["key"]))
    if not chosen:
        return dict(count=0)
    ratios = [x for x, _ in chosen]
    require(np.isfinite(ratios).all() and min(ratios) > 0, "invalid release ratios")
    rng = np.random.default_rng(52217)
    # Pairing is within a key. Keep every workload stratum at its observed size.
    draws = np.zeros(10000)
    for values in by_model.values():
        draws += np.log(rng.choice(values, (len(draws), len(values)))).sum(axis=1)
    inverse = metric == "N/peer"
    return dict(
        count=len(chosen),
        geomean=geometric_mean(ratios),
        p10_p50_p90=np.quantile(ratios, [0.1, 0.5, 0.9]).tolist(),
        paired95=np.exp(np.quantile(draws / len(chosen), [0.025, 0.975])).tolist(),
        worst=(max if inverse else min)(chosen),
        faster_N=sum((1 / x if inverse else x) > 1.03 for x in ratios),
        slower_N=sum((x if inverse else 1 / x) > 1.03 for x in ratios),
    )


def aggregate(rows: list) -> dict:
    scopes = defaultdict(list)
    for row in rows:
        w, route, b = row["key"]
        band = "1-4" if b <= 4 else "8" if b == 8 else "16-256" if b <= 256 else "512-1024"
        for label in ("all", w, route, "B=" + band, "shared" if WORKLOADS[w][-1] else "routed"):
            scopes[label].append(row)
    return {
        label: dict(
            winners=Counter(x["last"]["winner"] for x in samples),
            regressions=sum(x["last"]["regression"] for x in samples),
            metrics={
                metric: {
                    mode: estimate(samples, metric, mode)
                    for mode in ("first", "last", "no_drift", "pair")
                }
                for metric in rows[0]["last"]["ratios"]
            },
        )
        for label, samples in scopes.items()
    }


def summarize(root: Path, suite: str, seed: int) -> dict:
    require(suite in ("regression", "holdout"), "release suite")
    require(
        seed == 7301 if suite == "regression" else seed not in (919, 7301, 15913), "release seed"
    )
    return _population(root, suite, seed, RELEASE)


def regression_shard(root: Path, workload: str) -> dict:
    """Read one complete seed-7301 stratum without granting a release gate."""
    require(workload in WORKLOADS, "regression workload")
    keys = tuple(key for key in RELEASE if key[0] == workload)
    return _population(root, "regression", 7301, keys) | dict(scope="partial", workload=workload)


def _population(root: Path, suite: str, seed: int, keys: tuple) -> dict:
    (revision,) = check_suite(root, suite, keys, seed)
    result = {}
    for shard in sorted(root.glob("points-*.jsonl.xz")):
        for line in lzma.decompress(shard.read_bytes()).splitlines():
            row = point_row(point_record(line))
            result[tuple(row["key"])] = row
    rows = [result[key] for key in keys]
    distinct = {}
    for row in rows:
        distinct.setdefault(row["content"], row)
    return dict(
        revision=revision,
        seed=seed,
        suite=suite,
        rows=rows,
        ordinary=aggregate(rows),
        distinct=aggregate(list(distinct.values())),
        content_groups=len(distinct),
        regressions=[row["key"] for row in rows if row["last"]["regression"]],
    )


def verify(root: Path, suite: str, seed: int, summary: Path | None = None) -> dict:
    result = summarize(root, suite, seed)
    if summary is not None:
        require(serial(result) == serial(strict(summary.read_bytes())), "release summary mismatch")
    return result


def faults() -> None:
    from copy import deepcopy

    def method(value, source="native"):
        return dict(median=value, p10=value, p90=value, source=source, graph=True)

    results = {
        NORMAL: method(2),
        PREVIOUS: method(1),
        FIXED: method(3, "tuned"),
        "native": method(1.5),
        "off": dict(method(0.5), autotune=False),
    }
    trial = dict(results=results, drift=["native"])
    check = contrast(trial)
    require(
        check["winner"] == "native"
        and not check["clean"]["N/peer"]
        and check["clean"]["fixed/N"]
        and check["regression"],
        "winner and pair drift",
    )
    for field in ("jq-f0", "no graph", "untuned"):
        changed = deepcopy(trial)
        if field == "jq-f0":
            changed["results"][field] = method(0.25)
        elif field == "no graph":
            changed["results"][FIXED]["graph"] = False
        else:
            changed["results"][FIXED]["source"] = "untuned"
        try:
            contrast(changed)
        except Reject as exc:
            require(
                str(exc)
                == ("missing tuned reference" if field == "untuned" else "release boundary"),
                "wrong release diagnostic",
            )
        else:
            raise Reject("accepted unqualified comparison")
