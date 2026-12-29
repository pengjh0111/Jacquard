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


def check_expert(row: dict, scores: np.ndarray, h: int, i: int, sms: int, shared: bool) -> list:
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
    require(
        all(
            type(res[k]) is int and res[k] >= 0
            for k in ("active", "regs", "static", "dynamic", "local")
        )
        and min(res["active"], res["regs"], res["dynamic"]) > 0,
        "projection resources",
    )
    blocks = math.ceil(m / tokens)
    order = []
    for op, (phase, width) in enumerate((("up", 2 * i), ("down", h))):
        tasks = blocks * (width // cols)
        require(width % cols == 0 and row[phase] == tasks, "projection work")
        grid = min(sms, max(1, tasks // 4))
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
    for width in ("32", "128") if shared else ("128",):
        body = build["code"][width]
        require(
            digest(body["sha256"])
            and any(
                op.startswith("HGMMA") and count > 0 for op, count in body["instructions"].items()
            ),
            "projection instructions",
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
                row, expected[expert], h, shared if expert == e else i, sms, expert == e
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
    return dict(key=key, layers=n, experts=groups, tasks=tasks, attempts=attempts)


def faults(doc: dict, point: dict, key: tuple, *, pilot: bool = False) -> None:
    import copy

    from evidence import Reject

    verify(doc, point, key, pilot=pilot)
    for message in (
        "projection origin",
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
