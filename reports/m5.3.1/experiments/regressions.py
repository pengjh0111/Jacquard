"""Join independent native sessions without attributing a regression from correlated changes."""

import hashlib
import lzma
from collections import Counter
from pathlib import Path

from archive import check_suite, point_record, serial
from evidence import Reject, require
from matrix import EXPERIMENTS
from tail_check import contrast
from tail_matrix import historical, populations


def fingerprint(value: object) -> str:
    return hashlib.sha256(serial(value)).hexdigest()


def materialize(p: dict, captures: set) -> dict:
    """Extract the evidence used for cross-session comparability after check_point."""
    sessions = {}
    for name, group in p["groups"].items():
        counts = contrast(group, name, p["layers"])
        latest = group["attempts"][-1]
        arms = {}
        for method in EXPERIMENTS[name]:
            item = group["admission"][method]
            run = item["run"]
            identity = run["identity"]
            plan = run["plans"]
            arm = latest["results"][method]
            for cap in [run["capture"]] + [
                obs["capture"]
                for attempt in group["attempts"]
                for obs in attempt["results"][method]["observations"]
            ]:
                require(cap not in captures, "duplicated session capture")
                captures.add(cap)
            resources = [
                {
                    k: physical[k]
                    for k in ("static", "dynamic", "active", "registers", "local", "barriers")
                }
                | {k: kernel[k] for k in ("threads", "grid", "workers", "resources")}
                for kernel, physical in zip(
                    run["artifact"]["resources"], run["physical"], strict=True
                )
            ]
            arms[method] = dict(
                us=arm["median"],
                drift=method in latest["drift"],
                calls=run["calls"],
                counts=counts[method],
                input=fingerprint([identity["inputs"], identity["weights"], identity["valid"]]),
                implementation=fingerprint(
                    [
                        identity["commit"],
                        run["artifact"]["resolved"],
                        [r["sass"] for r in run["physical"]],
                    ]
                ),
                resources=resources,
                layers=[
                    {
                        k: layer[k]
                        for k in (
                            "layer",
                            "ids",
                            "output",
                            "decomposition",
                            "owner",
                            "cost",
                            "phases",
                            "supply",
                            "split_parts",
                            "last",
                            "first_issue",
                            "transfers",
                            "leases",
                        )
                    }
                    for layer in plan
                ],
            )
        sessions[name] = arms
    return dict(
        time=p["time"],
        uuid=p["uuid"],
        key=p["key"],
        seed=p["seed"],
        revision=p["commit"],
        groups=sessions,
    )


def common(data: list) -> None:
    require(len(data) >= 2, "missing native session")
    require(len({p["time"] for p in data}) == len(data), "repeated session")
    require(
        len({(p["uuid"], p["seed"], tuple(p["key"]), p["revision"]) for p in data}) == 1,
        "device, seed, revision or key changed",
    )
    require(
        len(
            {
                (arm["input"], arm["calls"])
                for p in data
                for methods in p["groups"].values()
                for arm in methods.values()
            }
        )
        == 1,
        "cross-session input or rotation changed",
    )


def changes(a: dict, b: dict) -> dict:
    return {
        f: [
            i for i, (x, y) in enumerate(zip(a["layers"], b["layers"], strict=True)) if x[f] != y[f]
        ]
        for f in (
            "ids",
            "output",
            "decomposition",
            "owner",
            "cost",
            "phases",
            "supply",
            "split_parts",
        )
    }


def compare(a: dict, b: dict, prior: tuple | None) -> dict:
    common([a, b])
    native = [p["groups"]["native"] for p in (a, b)]
    changed = {}
    for method in EXPERIMENTS["native"]:
        x, y = [m[method] for m in native]
        diff = changes(x, y)
        if (
            x["implementation"] != y["implementation"]
            or x["resources"] != y["resources"]
            or any(diff.values())
        ):
            changed[method] = dict(
                implementation=x["implementation"] != y["implementation"],
                resources=x["resources"] != y["resources"],
                layers=diff,
            )
    pairs = {}
    for old, new in [("jq-r52", "jq-r53"), ("jq-r53", "jq-default"), ("jq-r52", "jq-default")]:
        ratios = [m[new]["us"] / m[old]["us"] for m in native]
        drift = [m[old]["drift"] or m[new]["drift"] for m in native]
        if any(drift) or old in changed or new in changed:
            status = "confounded"
        elif min(ratios) > 1.03:
            status = "reproduced"
        elif max(ratios) > 1.03:
            status = "unstable"
        else:
            status = "below_threshold"
        pairs[old + "/" + new] = dict(
            new_over_old=ratios,
            drift=drift,
            status=status,
            changed=[changes(m[old], m[new]) for m in native],
        )
    return dict(
        key=a["key"],
        uuid=a["uuid"],
        historical=prior,
        paired=pairs,
        session_changes=changed,
        measurements=native,
    )


def join(root: Path, *, interventions: bool = False) -> dict:
    keys = populations()["history"]
    old = historical()
    sessions = []
    captures = set()
    commits = set()
    for name in ("history-a", "history-b") + (("tails",) if interventions else ()):
        records = {}
        suite = "tails" if name == "tails" else "history"
        commits.update(check_suite(root / name, suite, keys, 7301))
        for file in sorted((root / name).glob("points-*.jsonl.xz")):
            for raw in lzma.decompress(file.read_bytes()).splitlines():
                point = point_record(raw)
                records[tuple(point["key"])] = materialize(point, captures)
        sessions.append(records)
    require(len(commits) == 1, "intervention revision changed")
    rows = []
    for key in keys:
        observations = [s[key] for s in sessions]
        common(observations)
        entry = compare(*observations[:2], old.get(key))
        if interventions:
            groups = observations[2]["groups"]
            direct = entry["measurements"][0]["jq-default"]
            entry["controls"] = groups
            entry["work_changes"] = {
                name: changes(direct, next(iter(pair.values()))) for name, pair in groups.items()
            }
        rows.append(entry)
    counts = {
        k: dict(Counter(row["paired"][k]["status"] for row in rows if row["historical"]))
        for k in rows[0]["paired"]
    }
    return dict(revision=commits.pop(), seed=7301, historical=counts, rows=rows)


def faults() -> None:
    base = dict(input="x", calls=2)
    record = dict(
        time=1,
        uuid="one",
        key=["W1", "natural", 1],
        seed=7301,
        revision="a",
        groups={"native": {"m": base}},
    )
    second = record | dict(time=2)
    common([record, second])
    for mutation, reason in [
        (dict(time=1), "repeated session"),
        (dict(uuid="two"), "device, seed, revision or key changed"),
        (
            dict(groups={"native": {"m": base | dict(input="y")}}),
            "cross-session input or rotation changed",
        ),
    ]:
        try:
            common([record, second | mutation])
        except Reject as e:
            require(str(e) == reason, "wrong repeat diagnostic")
        else:
            raise Reject("accepted unrelated repeat")


def describe(data: dict) -> dict:
    """Preserve paired orientation, drift, negative results and the action denominator."""
    from statistics import geometric_mean

    import numpy as np

    rows = data["rows"]
    require([tuple(r["key"]) for r in rows] == list(populations()["actions"]), "action population")
    result = {}
    for workload in ("all", "W1", "W2", "W3", "W4", "W5"):
        bucket = {}
        selected = [row for row in rows if workload == "all" or row["key"][0] == workload]
        for group in selected[0]["groups"]:
            a, b = EXPERIMENTS[group]
            instances = [r["groups"][group] for r in selected]
            measures = [s["us"][a] / s["us"][b] for s in instances]
            keep = [x for x, s in zip(measures, instances, strict=True) if not s["drift"]]
            stats = {}
            for name, values in (("all", measures), ("clean", keep)):
                stats[name] = dict(n=len(values))
                if not values:
                    continue
                # Resample whole keys within each workload. No independent-event assumption.
                families = {}
                for row, m, s in zip(selected, measures, instances, strict=True):
                    if name == "all" or not s["drift"]:
                        families.setdefault(row["key"][0], []).append(m)
                rng = np.random.default_rng(75241)
                draw = np.concatenate(
                    [rng.choice(x, (10000, len(x))) for x in families.values()], axis=1
                )
                stats[name].update(
                    geomean=geometric_mean(values),
                    ci95=np.quantile(np.exp(np.log(draw).mean(axis=1)), [0.025, 0.975]).tolist(),
                    p10_p50_p90=np.quantile(values, [0.1, 0.5, 0.9]).tolist(),
                    wins=sum(x > 1.03 for x in values),
                    losses=sum(1 / x > 1.03 for x in values),
                )
            obs = {}
            for arm in (a, b):
                counts = [s["actions"][arm] for s in instances]
                totals = Counter()
                for count in counts:
                    totals.update({k: v for k, v in count.items() if k != "loans"})
                    for loan in count.get("loans", []):
                        totals.update(loan)
                obs[arm] = dict(
                    total=totals,
                    keys_with_transfer=sum(r["transfers"] > 0 for r in counts),
                    keys_with_switch=sum(r["switches"] > 0 for r in counts),
                )
            bucket[group] = dict(methods=[a, b], ratios=stats, diagnostic=obs)
        result[workload] = bucket
    return result


def dispositions(data: dict) -> dict:
    """Keep repeated losses and one-session interventions as distinct estimates."""
    from matrix import TAIL

    rows = data["rows"]
    require([tuple(row["key"]) for row in rows] == list(populations()["tails"]), "tail population")
    old = historical()
    groups = ("selection", "migration", "direct-reserve", "queue-reserve", "joint")
    cohorts = {"historical": [], "tail": [], "union": [], "new_loss": []}
    details = []
    for row in rows:
        key = tuple(row["key"])
        require(set(row["controls"]) == set(groups), "tail contrasts")
        native = row["paired"]
        loss = native["jq-r52/jq-r53"]["status"]
        increment = native["jq-r53/jq-default"]["status"]
        residual = native["jq-r52/jq-default"]["status"]
        require(row["historical"] == old.get(key), "frozen tail membership")
        controls = {}
        for name in groups:
            left, right = EXPERIMENTS[name]
            a, b = (row["controls"][name][m] for m in (left, right))
            require(not any(changes(a, b).values()), "within-intervention plan changed")
            controls[name] = dict(
                methods=[left, right],
                first_over_second=a["us"] / b["us"],
                drift=a["drift"] or b["drift"],
                resources=a["resources"] == b["resources"],
                transfers=b["counts"]["transfers"],
                baseline_matches=not any(row["work_changes"][name].values()),
            )
        migration = controls["migration"]
        require(migration["resources"], "migration changed resource budget")
        repeated = key in old and loss == "reproduced"
        opportunity = (
            migration["transfers"] > 0
            and migration["baseline_matches"]
            and not migration["drift"]
            and migration["first_over_second"] > 1.03
        )
        item = dict(
            key=key,
            historical=key in old,
            native_status=loss,
            incremental_status=increment,
            residual_status=residual,
            controls=controls,
            migration_opportunity=opportunity,
            decision=(
                "retest migration against native controls"
                if repeated and opportunity
                else "isolate residual on a matched template"
                if repeated or increment == "reproduced"
                else "retain both sessions and repeat on release"
            ),
        )
        details.append(item)
        for name in ("union", key[0]):
            cohorts.setdefault(name, []).append(item)
        if key in old:
            cohorts["historical"].append(item)
        if key in TAIL:
            cohorts["tail"].append(item)
        if increment == "reproduced":
            cohorts["new_loss"].append(item)

    def summary(selected):
        from statistics import geometric_mean

        result = {}
        for name in groups:
            pairs = [r["controls"][name] for r in selected]
            ratios = [r["first_over_second"] for r in pairs]
            clean = [r["first_over_second"] for r in pairs if not r["drift"]]
            result[name] = dict(
                n=len(pairs),
                gm=geometric_mean(ratios) if ratios else None,
                drift_free=geometric_mean(clean) if clean else None,
                n_clean=len(clean),
                matched_resource=sum(p["resources"] for p in pairs),
                matching_plan=sum(p["baseline_matches"] for p in pairs),
                transferred=sum(p["transfers"] for p in pairs),
                wins=sum(v > 1.03 for v in ratios),
                losses=sum(v < 1 / 1.03 for v in ratios),
            )
        return dict(
            contrasts=result,
            native=Counter(r["native_status"] for r in selected),
            incremental=Counter(r["incremental_status"] for r in selected),
            residual=Counter(r["residual_status"] for r in selected),
            migration_opportunity=sum(r["migration_opportunity"] for r in selected),
            repeated_with_opportunity=sum(
                r["historical"]
                and r["native_status"] == "reproduced"
                and r["migration_opportunity"]
                for r in selected
            ),
        )

    return dict(
        revision=data["revision"],
        seed=data["seed"],
        cohorts={k: summary(v) for k, v in cohorts.items()},
        details=details,
    )


def priority(root: Path) -> dict:
    """Check supplemental sessions independently of the frozen historical denominator."""
    keys = populations()["priority"]
    original = historical()
    observations = {key: [] for key in keys}
    captures = set()
    for folder in (root.parent / "priority-8bd2a8d", root / "priority-a", root / "priority-b"):
        check_suite(folder, "priority", keys, 7301)
        for file in sorted(folder.glob("points-*.jsonl.xz")):
            for line in lzma.decompress(file.read_bytes()).splitlines():
                point = point_record(line)
                observations[tuple(point["key"])].append(materialize(point, captures))
    rows = []
    for key, samples in observations.items():
        common(samples)
        require(len(samples) == 3, "priority session count")
        entry = compare(*samples[1:], original[key])
        entry["interventions"] = []
        for sample in samples:
            direct = sample["groups"]["native"]["jq-default"]
            a, b = (sample["groups"]["migration"][m] for m in EXPERIMENTS["migration"])
            require(
                a["resources"] == b["resources"] and not any(changes(a, b).values()),
                "migration plans or physical resources changed",
            )
            entry["interventions"].append(
                dict(
                    time=sample["time"],
                    native={m: v["us"] for m, v in sample["groups"]["native"].items()},
                    drift=[m for m, v in sample["groups"]["native"].items() if v["drift"]],
                    queue=a["us"],
                    migrate=b["us"],
                    drift_migration=a["drift"] or b["drift"],
                    transfers=b["counts"]["transfers"],
                    work_difference=changes(direct, a),
                )
            )
        rows.append(entry)
    return dict(rows=rows)
