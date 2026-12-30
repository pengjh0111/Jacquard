"""Read-only reconstruction of timings and admission from individual captures."""

import base64
import hashlib
import math
import re
import zlib
from statistics import median

import numpy as np
from matrix import CEILINGS, EXPERIMENTS, R52, R53, REGISTER_CAP, WORKLOADS, patch


class Reject(ValueError):
    pass


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise Reject(reason)


def digest(value: str) -> bool:
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def numeric(actual: float, expected: float, reason: str) -> None:
    require(
        type(actual) in (int, float)
        and math.isfinite(actual)
        and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15),
        reason,
    )


def check_error(row: dict, valid: int, width: int) -> None:
    illegal = row["illegal"]
    require(
        len(set(illegal)) == len(illegal)
        and all(0 <= i < valid for i in illegal)
        and row["valid"] == valid
        and row["legal"] == valid - len(illegal)
        and row["legal"] >= 0.999 * valid
        and not row["invalid_score"],
        "router coverage",
    )
    m = row["metrics"]
    count = row["legal"] * width
    require(
        m["elements"] == count and m["outside"] == m["nonfinite"] == 0 and m["passed"] is True,
        "oracle violations",
    )
    witness = row["witness"]
    require(
        len(witness) == (4 if count else 0)
        and all(0 <= i < count and math.isfinite(y) and math.isfinite(r) for i, y, r in witness),
        "oracle witness",
    )
    require(
        len({i for i, _, _ in witness}) == len(set(map(tuple, witness))), "oracle witness collision"
    )
    scale = max((abs(r) for _, _, r in witness), default=0.0)
    expected = dict(
        reference_max=scale, max_abs=0.0, normalized=0.0, relative=0.0, rtol=0.01, atol=0.01 * scale
    )
    for _, y, r in witness:
        diff = abs(y - r)
        limit = 0.01 * scale + 0.01 * abs(r)
        require(diff <= limit, "element tolerance")
        expected["max_abs"] = max(expected["max_abs"], diff)
        expected["relative"] = max(
            expected["relative"], diff / max(abs(r), float(np.finfo("f").tiny))
        )
        expected["normalized"] = max(expected["normalized"], diff / limit if limit else 0.0)
    for name, value in expected.items():
        numeric(m[name], value, "oracle " + name)


def check_schedule(run: dict, method: str) -> None:
    requested = patch(method)
    require(run["patch"] == requested, "requested schedule")
    artifact = run["artifact"]
    doc = artifact["resolved"]
    require(doc["schema"] == {"jq-r52": 4, "jq-r53": 7}.get(method, 9), "schedule schema")
    runtime = doc["runtime"]
    binary = zlib.decompress(base64.b64decode(artifact["runtime"], validate=True))
    require(
        hashlib.sha256(binary).hexdigest() == artifact["files"]["runtime.bin"], "runtime digest"
    )
    words = np.frombuffer(binary, dtype="<u4")
    control = len(words) - doc["limits"]["max_tokens"] - 9
    require(
        control > 0
        and words[control] == int(runtime["ablation"]["migrate"])
        and words[11] == int(runtime["ablation"]["borrow"])
        and words[1] == runtime["fragments"]["scan_limit"]
        and words[4] == runtime["phi"]
        and words[9] == runtime["pool"]["preissue"]["depth"],
        "runtime words",
    )
    if doc["schema"] == 9:
        from schedule_words import check

        check(doc, words)
    if requested:
        require(
            doc["compile"]["dispatch"] == requested["compile"]["dispatch"]
            and runtime["phi"] == 0
            and runtime["fragments"]["scan_limit"]
            == requested["runtime"]["fragments"]["scan_limit"]
            and all(
                runtime["ablation"][k] == v for k, v in requested["runtime"]["ablation"].items()
            ),
            "resolved schedule",
        )
    require(run["source"] == ("manual" if requested else "default"), "schedule provenance")
    for file in (
        "kernel.cu",
        "kernel.cubin",
        "manifest.json",
        "input.mlir",
        "schedule.json",
        "probes.json",
        "device.json",
        "policy.yaml",
    ):
        require(digest(artifact["files"][file]), "artifact fingerprint")
    require(bool(artifact["resources"]), "missing kernel resources")


def check_admission(item: dict, method: str, point: dict, captures: set) -> tuple:
    run = item["run"]
    info = run["identity"]
    w, route, b = point["key"]
    h, _, _, k, _ = WORKLOADS[w]
    layers = point["layers"]
    require(
        run["method"] == method
        and isinstance(run["capture"], str)
        and run["capture"]
        and run["capture"] not in captures,
        "admission identity",
    )
    captures.add(run["capture"])
    require(run["graph"] is True and run["calls"] == 2 * layers, "graph boundary")
    require(info["uuid"] == point["uuid"] and info["valid"] == b, "device or valid")
    x = info["inputs"]["x"]
    require(
        x["shape"] == [b, h] and x["dtype"] == "torch.bfloat16" and digest(x["sha256"]),
        "input fingerprint",
    )
    require(len(info["weights"]) == layers and all(row for row in info["weights"]), "weight count")
    for state in info["weights"]:
        for name in (
            ["jq_w13", "jq_w2"]
            + (["jq_w_router"] if route == "natural" else [])
            + (["jq_ws13", "jq_ws2"] if WORKLOADS[w][-1] else [])
        ):
            require(
                digest(state[name]["sha256"])
                and state[name]["shape"]
                and state[name]["dtype"] == "torch.bfloat16",
                "weight fingerprint",
            )
    if route != "natural":
        for field in ("weights", "ids"):
            t = info["inputs"][field]
            require(t["shape"] == [b, k] and digest(t["sha256"]), "external route shape")
    if method.startswith("jq-"):
        require(
            info["commit"] == {"jq-r52": R52, "jq-r53": R53}.get(method, point["commit"])
            and info["dirty"] is False
            and digest(info["extension"]),
            "native revision",
        )
        check_schedule(run, method)
    else:
        require(
            info["version"]
            and (
                (run["source"] in ("tuned", "bundled") and run["config"])
                or (point["suite"] in ("regression", "holdout") and run["source"] == "native")
            ),
            "tuning provenance",
        )
    check_replays(item["errors"], info, point["key"])
    return info["inputs"], info["weights"]


def check_replays(errors: list, info: dict, key: tuple) -> None:
    require(not replay_changes(errors, info, key), "replay mismatch")


def replay_changes(errors: list, info: dict, key: tuple) -> list:
    """Validate every row before reporting unequal repetitions."""
    w, route, b = key
    h = WORKLOADS[w][0]
    layers = len(info["weights"])
    x = info["inputs"]["x"]
    expected = {(r, p, i) for r in range(2) for p in range(2) for i in range(layers)}
    expected.update([(2, 1, layers - 1), (3, 1, layers - 1)])
    require(
        len(errors) == len(expected) and {tuple(v["index"]) for v in errors} == expected,
        "layer coverage",
    )
    stable = {}
    changes = []
    for row in errors:
        replay, _, layer = row["index"]
        require(
            all(digest(row[f]) for f in ("x", "output", "reference", "ids", "weights")),
            "result fingerprint",
        )
        require((row["x"] == x["sha256"]) == (replay != 3), "replay input")
        if route != "natural":
            require(
                all(row[f] == info["inputs"][f]["sha256"] for f in ("ids", "weights")),
                "external route mismatch",
            )
        check_error(row, b, h)
        result = tuple(row[f] for f in ("ids", "weights", "output"))
        if replay != 3:
            previous = stable.setdefault(layer, result)
            for field, old, new in zip(("ids", "weights", "output"), previous, result, strict=True):
                if old != new:
                    changes.append(
                        dict(index=row["index"], field=field, original=old, observed=new)
                    )
    return changes


def check_series(table: dict, admission: dict, captures: set) -> list:
    runs = table["observations"]
    require(len(runs) == 2, "direction count")
    values = []
    for observation in runs:
        identity = {
            k: v
            for k, v in observation.items()
            if k
            not in ("warmup", "events_ms", "samples_us", "capture", "preparation", "plans", "loans")
        }
        require(
            identity
            == {
                k: v
                for k, v in admission.items()
                if k not in ("capture", "preparation", "plans", "loans", "nodes")
            },
            "admission and timing identity",
        )
        require(
            isinstance(observation["capture"], str)
            and observation["capture"]
            and observation["capture"] not in captures,
            "capture reuse",
        )
        captures.add(observation["capture"])
        samples = observation["samples_us"]
        events = observation["events_ms"]
        require(len(events) == len(samples) == 50 and observation["warmup"] == 5, "sample count")
        for ms, us in zip(events, samples, strict=True):
            require(ms > 0 and math.isfinite(ms), "invalid event")
            numeric(us, ms * 1000 / observation["calls"], "sample normalization")
        values.append(samples)
    medians = list(map(median, values))
    require(len(table["rounds"]) == 2, "round count")
    for actual, expected in zip(table["rounds"], medians, strict=True):
        numeric(actual, expected, "round median")
    for name, quantile in (("p10", 0.1), ("median", 0.5), ("p90", 0.9)):
        numeric(table[name], float(np.quantile(values[0] + values[1], quantile)), "pooled " + name)
    return medians


def check_point(
    point: dict,
    groups: tuple,
    captures: set,
    *,
    catalog: dict | None = None,
    drivers: dict | None = None,
) -> list:
    require(
        (point["suite"] in ("regression", "holdout")) == (catalog is not None),
        "missing or unexpected qualification",
    )
    require(
        point["dirty"] is False and re.fullmatch("[a-f0-9]{40}", point["commit"]),
        "dirty or unknown code",
    )
    require(0 < point["layers"] <= 16 and point["uuid"], "layer count or UUID")
    require(set(point["groups"]) == set(groups), "experiment coverage")
    # A standalone historical reduction can lack the entire driver stamp.
    # Formal gates and release comparisons always require it.
    if (
        drivers is not None
        or catalog is not None
        or point["suite"] in CEILINGS
        or any(k in point for k in ("driver", "driver_sha256", "driver_dirty"))
    ):
        from driver_stamp import bind

        bind(point, drivers if drivers is not None else {})
    if "construction" in groups and point["kind"] == "measurement":
        require(
            point["comparison"]
            == paired_plans(point["groups"], point["layers"], suite=point["suite"]),
            "arm comparison",
        )
    common = None
    rows = []
    for group in groups:
        session = point["groups"][group]
        methods = EXPERIMENTS[group]
        if group == "release" and catalog is not None:
            from peers.catalog import methods as admitted
            from peers.catalog import verify_run

            methods = admitted(catalog, point["key"][0])
            for method in methods:
                require(method in session["admission"], "missing qualified method " + method)
                verify_run(catalog, point, session["admission"][method]["run"])
        require(set(session["admission"]) == set(methods), "admission coverage")
        for method in methods:
            observed = check_admission(session["admission"][method], method, point, captures)
            if common is None:
                common = observed
            require(common == observed, "switched input")
        if group == "migration":
            left, right = (session["admission"][m]["run"]["artifact"] for m in methods)
            require(
                left["files"]["kernel.cubin"] == right["files"]["kernel.cubin"], "migration cubin"
            )
            import copy

            fixed = copy.deepcopy(left["resolved"])
            fixed["runtime"]["ablation"]["migrate"] = True
            require(fixed == right["resolved"], "migration isolation")
        retry = True
        attempts = session["attempts"]
        require(1 <= len(attempts) <= 2, "attempt count")
        for i, attempt in enumerate(attempts):
            require(retry, "unexpected retry")
            if point["kind"] == "measurement":
                clocks = attempt["clocks"]
                require(len(clocks) == 2 and all(len(r) == 2 for r in clocks), "direction clocks")
                for turn in clocks:
                    for state in turn:
                        require(
                            state["processes"]
                            and set(state["processes"]) <= set(session["worker_pids"]),
                            "foreign GPU processes",
                        )
                        require(
                            all(
                                0 < float(state[k]) < math.inf
                                for k in (
                                    "clocks.sm",
                                    "clocks.mem",
                                    "temperature.gpu",
                                    "power.draw",
                                )
                            ),
                            "invalid telemetry",
                        )
            table = attempt["results"]
            require(
                attempt["order"] == list(methods) and set(table) == set(methods), "method domain"
            )
            drift = []
            for method in methods:
                record = table[method]
                require(record.get("graph") is True and "error" not in record, "non-graph method")
                admission = session["admission"][method]["run"]
                require(record["source"] == admission["source"], "tuning provenance")
                f, r = check_series(record, admission, captures)
                if abs(r / f - 1) > 0.03:
                    drift.append(method)
                rows.append(
                    [
                        *point["key"],
                        point["seed"],
                        group,
                        i,
                        method,
                        *[record[n] for n in ("p10", "median", "p90")],
                        f,
                        r,
                        method in drift,
                    ]
                )
            order = [
                [m, table[m]["observations"][direction]["capture"]]
                for direction in range(2)
                for m in (methods[::-1] if direction else methods)
            ]
            require(attempt["sequence"] == order, "ABBA order")
            require(attempt["drift"] == drift, "drift decision")
            retry = bool(drift)
        require(not retry or len(attempts) == 2, "missing retry")
    return rows


def paired_plans(groups: dict, layers: int, *, suite: str = "") -> list:
    """Keep hardware isolation distinct from matching work and ownership."""
    runs = []
    reference = None
    comparisons = []
    pairs = ["construction", "selection"]
    if "bounded-construction" in groups:
        pairs.extend(["bounded-construction", "bounded-selection"])
    for name in pairs:
        base_run = groups[name]["admission"][EXPERIMENTS[name][0]]["run"]
        baseline = base_run["physical"]
        resources = base_run["artifact"]["resources"]
        for method in EXPERIMENTS[name]:
            item = groups[name]["admission"][method]
            run = item["run"]
            ceiling = 0
            if name.startswith("bounded-") or suite in CEILINGS:
                doc = run["artifact"]["resolved"]
                limits = doc["limits"]
                unit = limits["reg_step"]
                capacity = limits["registers"] // doc["compile"]["kernel"]["threads"]
                ceiling = (
                    min(capacity, CEILINGS.get(suite, REGISTER_CAP), limits["reg_max"])
                    // unit
                    * unit
                )
                require(ceiling >= limits["reg_min"], "illegal resource cap")
            require(run["ceiling"] == ceiling, "resource intervention")
            for resource, stats in zip(run["artifact"]["resources"], run["physical"], strict=True):
                require(
                    resource["resources"]["registers"] == stats["registers"]
                    and (not ceiling or stats["registers"] <= ceiling)
                    and stats["active"] > 0
                    and resource["smem_bytes"] == stats["dynamic"]
                    and stats["instructions"]
                    and digest(stats["sass"])
                    and stats["barriers"] > 0,
                    "physical resources",
                )
            plans = run["plans"]
            require([p["layer"] for p in plans] == list(range(layers)), "plan rotation")
            for p in plans:
                error = next(e for e in item["errors"] if tuple(e["index"]) == (0, 0, p["layer"]))
                require(
                    p["ids"] == error["ids"] and p["output"] == error["output"],
                    "plan and graph disagree",
                )
                require(
                    p["leases"] > 0 and p["epoch"] > 0 and p["transfers"] == p["migrations"] == 0,
                    "unexpected placement",
                )
                require(
                    p["supply"] == run["artifact"]["resolved"]["runtime"]["tables"]["feed"],
                    "provider binding",
                )
            if method == "jq-f0":
                records = run["preparation"]["records"]
                require(
                    len(records) == 2 * layers and digest(run["descriptor"]["blob"]),
                    "F0 capture coverage",
                )
                for i, p in enumerate(plans):
                    require(
                        records[i]["ids"] == p["ids"] and records[i]["count"] == p["leases"],
                        "stale F0 descriptor",
                    )
                changed = next(e for e in item["errors"] if e["index"][0] == 3)
                require(records[-1]["ids"] == changed["ids"], "stale changed-input descriptor")
            if reference is None:
                reference = plans
            for p, q in zip(reference, plans, strict=True):
                match = dict(
                    semantics=(p["ids"], p["output"]) == (q["ids"], q["output"]),
                    decomposition=p["decomposition"] == q["decomposition"]
                    and p["phases"] == q["phases"],
                    placement=p["owner"] == q["owner"] and p["executor"] == q["executor"],
                    supply=p["supply"] == q["supply"],
                )
                require(all(match.values()), "unequal arms " + name + " " + method)

                def budget(rows):
                    return [
                        {k: r[k] for k in ("threads", "grid", "workers", "smem_bytes", "resources")}
                        for r in rows
                    ]

                def allocation(items):
                    return [
                        tuple(
                            i[f]
                            for f in (
                                "static",
                                "dynamic",
                                "active",
                                "local",
                                "registers",
                                "barriers",
                            )
                        )
                        for i in items
                    ]

                comparisons.append(
                    dict(
                        group=name,
                        method=method,
                        layer=p["layer"],
                        **match,
                        local_order=None,
                        resources=budget(resources) == budget(run["artifact"]["resources"])
                        and allocation(baseline) == allocation(run["physical"]),
                    )
                )
            runs.append(run)
    for i in range(0, len(runs), 4):
        require(runs[i + 1]["artifact"] == runs[i + 2]["artifact"], "two F1 artifacts differ")
        for j, r in enumerate(runs[i : i + 4]):
            require(
                r["artifact"]["resolved"] == runs[j]["artifact"]["resolved"],
                "resource schedule changed",
            )
    return comparisons
