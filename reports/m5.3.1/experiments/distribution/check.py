"""Join full-K diagnostics to the particular clean graph they replayed."""

import hashlib
import math
from statistics import median

import numpy as np
from archive import serial
from driver_stamp import check
from evidence import check_error, digest, numeric, require
from matrix import SMOKE, WORKLOADS

CASES = (SMOKE[0], SMOKE[2], ("W3", "hot:8", 1024), SMOKE[3], SMOKE[5], ("W1", "captured", 1))


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def routes(layer: dict, witness: dict, b: int, k: int, e: int) -> dict:
    raw = np.asarray(layer["ids"])
    scores = np.asarray(layer["scores"], dtype="<f4")
    require(
        raw.shape == scores.shape == (b, k)
        and raw.dtype.kind in "iu"
        and np.all((raw >= 0) & (raw < e))
        and np.isfinite(scores).all()
        and np.array_equal(layer["scores"], scores)
        and sha(raw.astype("<i4").tobytes()) == witness["ids"]
        and sha(scores.tobytes()) == witness["weights"],
        "parent routing",
    )
    return {int(expert): scores[raw == expert] for expert in np.unique(raw)}


def allocation(res: dict) -> None:
    require(
        set(res) == {"active", "regs", "static", "dynamic", "local"}
        and all(type(v) is int and v >= 0 for v in res.values())
        and min(res["active"], res["regs"], res["dynamic"]) > 0,
        "projection resources",
    )


def check_expert(
    row: dict, scores: np.ndarray, h: int, i: int, sms: int, shared: bool, isolated: bool
) -> list:
    m = len(scores)
    tokens, cols = (32, 64) if shared else (64, 128)
    require((row["m"], row["tokens"], row["cols"]) == (m, tokens, cols), "expert geometry")
    for name, shape in (("w13", [2 * i, h]), ("w2", [h, i]), ("x", [m, h]), ("scores", [m])):
        t = row[name]
        require(
            t["shape"] == shape
            and digest(t["sha256"])
            and t["dtype"] == ("torch.float32" if name == "scores" else "torch.bfloat16"),
            "expert operands",
        )
    require(row["scores"]["sha256"] == sha(scores.tobytes()), "slot order")
    res = row["resources"]
    allocation(res)
    if isolated:
        compact, budget = row["single"], row["budget"]
        allocation(compact)
        allocation(budget)
        # Three 64-element BF16 pages per frame. Only the launch allocation
        # changes between these two invocations of the standalone body.
        require(
            compact["dynamic"] == 3 * 64 * 2 * (tokens + cols)
            and 2 * compact["dynamic"] == budget["dynamic"] == res["dynamic"]
            and all(compact[k] == budget[k] for k in ("regs", "static", "local"))
            and compact["active"] >= budget["active"],
            "projection frame budget",
        )
    blocks = math.ceil(m / tokens)
    order = []
    for op, (phase, width) in enumerate((("up", 2 * i), ("down", h))):
        tasks = blocks * (width // cols)
        require(width % cols == 0 and row[phase] == tasks, "projection work")
        grid = min(sms, max(1, tasks // 4))
        if isolated:
            order.extend([["L0-single", phase, 5 + op, tasks], ["L0-budget", phase, 7 + op, tasks]])
        order.extend(
            [
                ["L0", phase, op, tasks],
                ["L1", phase, op, min(tasks, sms)],
                ["L2-single", phase, op, grid],
                ["L2-prime", phase, op + 3, grid],
            ]
        )
    order.append(["L3", "both", 2, min(sms, max(row["up"], row["down"]))])
    require(row["menu"] == order, "projection grids")
    return [(x, y) for x, y, *_ in order]


def launches(layers: list, build: dict, record: dict, index: int) -> None:
    # cuGraphGetNodes does not guarantee node order. Preserve the enclosing
    # layer and sweep order, and compare multisets only inside each layer.
    actual = record["launches"]
    require(len(actual) == 2 * len(layers), "projection graph layers")
    for observed, layer in zip(actual, layers * 2, strict=True):
        expected = []
        for row in layer["experts"]:
            level, _, _, grid = row["menu"][index]
            allocation = {"L0-single": "single", "L0-budget": "budget"}.get(level, "resources")
            table = "code" if allocation == "resources" else "standalone"
            width = str(row["cols"] if row["cols"] == 128 else row["tokens"])
            expected.append(
                dict(
                    type=0,
                    name=build[table][width]["kernel"],
                    grid=[grid, 1, 1],
                    block=[128, 1, 1],
                    dynamic=row[allocation]["dynamic"],
                )
            )
        require(
            sorted(map(serial, observed)) == sorted(map(serial, expected)),
            "projection graph kernels",
        )


def timing(rec: dict, n: int) -> list:
    for side in ("before", "after"):
        for k in ("clocks.sm", "clocks.mem", "temperature.gpu", "power.draw"):
            v = float(rec[side][k])
            require(math.isfinite(v) and v > 0, "projection state")
    t = rec["timing"]
    require(
        t["calls"] == 2 * n
        and t["warmup"] == 5
        and len(t["events_ms"]) == len(t["samples_us"]) == 50,
        "projection samples",
    )
    for ms, us in zip(t["events_ms"], t["samples_us"], strict=True):
        require(ms > 0 and float(np.float32(ms)) == ms, "projection event")
        numeric(us, ms * 1000 / (2 * n), "projection denominator")
    return t["samples_us"]


def mma(data: dict) -> set[str]:
    return {
        op
        for op, count in data["instructions"].items()
        if op.startswith("HGMMA") and type(count) is int and count > 0
    }


def verify(doc: dict, point: dict, key: tuple, *, pilot: bool = False) -> dict:
    stamp = doc["stamp"]
    check(stamp, pilot=pilot)
    require(
        key in CASES
        and key == tuple(point["key"]) == tuple(stamp["key"])
        and point["suite"] == ("smoke" if key in SMOKE else "mechanisms")
        and stamp["uuid"] == point["uuid"]
        and stamp["commit"] == point["commit"]
        and stamp["seed"] == point["seed"] == 919
        and point["kind"] == "measurement"
        and stamp["pilot"] is pilot
        and (pilot or (stamp["dirty"] is False and stamp["driver_dirty"] is False))
        and doc["parent"] == sha(serial(point)),
        "projection origin",
    )
    build = stamp["build"]
    require(
        digest(build["source"]) and digest(build["binary"]) and build["command"],
        "projection binary",
    )
    w, _, b = key
    h, i, e, k, shared = WORKLOADS[w]
    isolated = "standalone" in build
    require(
        all(("launches" in record) == isolated for record in doc["records"])
        and all(
            ("single" in expert) == ("budget" in expert) == isolated
            for layer in doc["layers"]
            for expert in layer["experts"]
        ),
        "incomplete standalone projection evidence",
    )
    for width in ("32", "128") if shared else ("128",):
        body = build["code"][width]
        require(
            digest(body["sha256"]) and mma(body),
            "projection instructions",
        )
        if isolated:
            tile = build["standalone"][width]

            require(
                digest(tile["sha256"])
                and tile["sha256"] != body["sha256"]
                and mma(body) == mma(tile)
                and all(
                    f"::{name}<{width}u, false>" in image["symbol"]
                    and f"{len(name)}{name}ILj{width}ELb0EE" in image["kernel"]
                    for name, image in (("standalone", tile), ("project", body))
                ),
                "standalone projection instructions",
            )
    n, sms = point["layers"], doc["sms"]
    require(
        type(sms) is int and sms > 0 and n == len(doc["layers"]) == len(doc["errors"]) > 0,
        "projection rotation",
    )
    parent = point["groups"]["construction"]["admission"]["jq-f1"]
    default = point["groups"]["release"]["admission"]["jq-default"]
    order = None
    tasks = {"up": 0, "down": 0}
    groups = []
    for idx, (layer, errors) in enumerate(zip(doc["layers"], doc["errors"], strict=True)):
        a, z = [
            [row for row in item["errors"] if row["index"] == [0, 0, idx]]
            for item in (parent, default)
        ]
        require(
            len(a) == len(z) == 1
            and all(a[0][name] == z[0][name] for name in ("x", "ids", "weights")),
            "different L4 and L5 routing",
        )
        require(
            layer["output"] == a[0]["output"]
            and layer["weights"] == parent["run"]["identity"]["weights"][idx],
            "different layer",
        )
        expected = routes(layer, a[0], b, k, e)
        if shared:
            expected[e] = np.ones(b, dtype="<f4")
        require([r["expert"] for r in layer["experts"]] == list(expected), "expert coverage")
        groups.append(len(expected))
        for row in layer["experts"]:
            expert = row["expert"]
            current = check_expert(
                row, expected[expert], h, shared if expert == e else i, sms, expert == e, isolated
            )
            require(order is None or current == order, "mixed projection menu")
            order = current
            for name in tasks:
                tasks[name] += row[name]
        require(errors.keys() == tasks.keys(), "projection phases")
        for name, width in (("up", k * i + shared), ("down", (k + bool(shared)) * h)):
            error = errors[name]
            check_error(dict(error, illegal=[], valid=b, legal=b, invalid_score=False), b, width)
            require(digest(error["output"]) and digest(error["reference"]), "projection values")
    size = 2 * len(order)
    require(len(doc["records"]) in (size, 2 * size), "projection directions")
    attempts = []
    for start in range(0, len(doc["records"]), size):
        require(not attempts or attempts[-1]["drift"], "unnecessary projection retry")
        records = doc["records"][start : start + size]
        samples = {}
        for rec, (level, phase) in zip(records, [*order, *reversed(order)], strict=True):
            require((rec["level"], rec["phase"]) == (level, phase), "projection sequence")
            if isolated:
                launches(doc["layers"], build, rec, order.index((level, phase)))
            names = tasks if phase == "both" else [phase]
            require(
                rec["outputs"]
                == [{name: err[name]["output"] for name in names} for err in doc["errors"]],
                "projection replay",
            )
            samples.setdefault(f"{level}/{phase}", []).append(timing(rec, n))
        attempts.append(
            dict(
                median={k: median(a + b) for k, (a, b) in samples.items()},
                drift=[k for k, (a, b) in samples.items() if abs(median(b) / median(a) - 1) > 0.03],
            )
        )
    require(pilot or len(attempts) == 2 or not attempts[0]["drift"], "missing projection retry")
    result = dict(key=key, layers=n, experts=groups, tasks=tasks, attempts=attempts)
    if isolated:
        result["launches"] = sum(len(nodes) for rec in doc["records"] for nodes in rec["launches"])
    return result


def faults(doc: dict, point: dict, key: tuple, *, pilot: bool = False) -> None:
    import copy

    from evidence import Reject

    verify(doc, point, key, pilot=pilot)
    for message in (
        "projection origin",
        "incomplete standalone projection evidence",
        "standalone projection instructions",
        "projection frame budget",
        "projection graph layers",
        "projection graph kernels",
        "parent routing",
        "slot order",
        "projection grids",
        "projection replay",
        "projection samples",
        "projection denominator",
        "expert coverage",
    ):
        bad = copy.deepcopy(doc)
        first = bad["layers"][0]
        group = first["experts"][0]
        record = bad["records"][0]
        if message == "projection origin":
            bad["stamp"]["uuid"] = "unrelated"
        elif message == "incomplete standalone projection evidence":
            del bad["stamp"]["build"]["standalone"]
        elif message == "standalone projection instructions":
            build = bad["stamp"]["build"]
            build["standalone"]["128"] = build["code"]["128"]
        elif message == "projection frame budget":
            group["single"]["dynamic"] = group["budget"]["dynamic"]
        elif message == "projection graph layers":
            record["launches"].pop()
        elif message == "projection graph kernels":
            record["launches"][0][0]["dynamic"] += 1
        elif message == "parent routing":
            first["ids"][0][0] = (first["ids"][0][0] + 1) % WORKLOADS[key[0]][2]
        elif message == "slot order":
            group["scores"]["sha256"] = "0" * 64
        elif message == "projection grids":
            group["menu"][0][-1] += 1
        elif message == "projection replay":
            record["outputs"].pop()
        elif message == "projection samples":
            record["timing"]["events_ms"].pop()
        elif message == "projection denominator":
            record["timing"]["samples_us"][0] *= 2
        else:
            first["experts"].pop()
        try:
            verify(bad, point, key, pilot=pilot)
        except Reject as exc:
            require(str(exc) == message, "projection fault diagnostic")
        else:
            raise Reject("accepted " + message)
