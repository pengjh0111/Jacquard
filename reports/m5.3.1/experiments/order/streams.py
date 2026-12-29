"""Retain the exact per-WG ticket sequences for an intermediate mechanism run."""

import hashlib
import lzma
from pathlib import Path

import clock_index
import isolation
from archive import mechanism_keys, serial, strict, write_once
from evidence import digest, require
from gates import check_physical, parent, physical
from matrix import SMOKE, SUITES
from order.check import inspect


def sha(obj: object) -> str:
    return hashlib.sha256(serial(obj)).hexdigest()


def expand(data: dict) -> list:
    """A ticket names a frame. Its order in a WG is stored independently."""
    owners = bytes.fromhex(data["owners"])
    groups = {}
    offset = 0
    for c, count in enumerate(data["length"]):
        require(type(count) is int and 0 <= count <= len(owners) - offset, "CTA ticket count")
        for t, g in enumerate(owners[offset : offset + count]):
            groups.setdefault((c, g), []).append(t)
        offset += count
    require(offset == len(owners), "incomplete ticket data")
    changed = set()
    for c, g, seq in data["permutations"]:
        require(
            (c, g) not in changed and sorted(seq) == groups[c, g] and seq != sorted(seq),
            "local ticket permutation",
        )
        groups[c, g] = seq
        changed.add((c, g))
    return [[c, g, seq] for (c, g), seq in sorted(groups.items())]


def compact(row: dict, layer: dict, workers: int) -> dict:
    ctas = [{} for _ in range(workers)]
    permutations = []
    for c, g, seq in row["order"]:
        for t in seq:
            ctas[c][t] = g
        if seq != sorted(seq):
            permutations.append([c, g, seq])
    owners = bytes(block[i] for block in ctas for i in range(len(block)))
    result = dict(
        trace=row["trace"],
        digest=sha(row["order"]),
        length=list(map(len, ctas)),
        owners=owners.hex(),
        permutations=permutations,
        **{
            k: layer[k]
            for k in ("layer", "chains", "distinct_executors", "leases", "order", "domain")
        },
    )
    require(expand(result) == row["order"], "lossy WG ticket column")
    return result


def retain(doc: dict, key: tuple, point: dict) -> dict:
    check_physical(doc, key, point)
    arms = {}
    for row, log, stream in zip(doc["arms"], doc["logs"], doc["streams"], strict=True):
        kernel = log["artifacts"][1]["record"]["resources"][0]
        arms[row["method"]] = [
            compact(entry, layer, kernel["workers"])
            for entry, layer in zip(stream, row["layers"], strict=True)
        ]
    traces = {log["method"]: [t["digest"] for t in log["traces"]] for log in doc["logs"]}
    return dict(
        parent=sha(point), stamp=doc["arms"][0]["stamp"], record=sha(doc), arms=arms, traces=traces
    )


def keys(workload: str | None) -> tuple:
    return SUITES["mechanisms"] if workload is None else mechanism_keys(workload)


def extract(lab: Path, path: Path, workload: str | None = None) -> None:
    entries = [retain(physical(lab, k), k, parent(lab, k)) for k in keys(workload)]
    write_once(path, lzma.compress(serial(entries)))


def compare(entry: dict, point: dict) -> dict:
    stamp = entry["stamp"]
    require(
        entry["parent"] == sha(point)
        and digest(entry["record"])
        and stamp["dirty"] is False
        and stamp["command"]
        and all(stamp[k] == point[k] for k in ("commit", "seed", "uuid", "key"))
        and set(entry["arms"]) == set(entry["traces"]) == set(clock_index.METHODS),
        "WG stream parent",
    )
    arms = []
    for method in clock_index.METHODS:
        pair = "selection" if method == "jq-f2" else "construction"
        run = point["groups"][pair]["admission"][method]["run"]
        (kernel,) = run["artifact"]["resources"]
        workers = kernel["workers"]
        layers = []
        for plan, data, trace in zip(
            run["plans"], entry["arms"][method], entry["traces"][method], strict=True
        ):
            require(
                data["layer"] == plan["layer"]
                and data["leases"] == plan["leases"]
                and len(data["length"]) == workers
                and digest(data["domain"])
                and digest(data["order"]),
                "WG stream plan",
            )
            seq = expand(data)
            row = dict(trace=data["trace"], order=seq)
            require(
                inspect(row, dict(digest=trace), data, kernel["threads"] // 32, workers)
                == data["digest"],
                "WG stream digest",
            )
            layers.append((data, seq))
        arms.append(layers)
    result = []
    for a, b in zip(arms[:2], arms[1:], strict=True):
        same = permuted = equal_ctas = ctas = 0
        for (left, u), (right, v) in zip(a, b, strict=True):
            require(
                all(left[k] == right[k] for k in ("order", "domain", "length", "chains")),
                "WG allocation",
            )
            same += u == v

            # Keep CTA identity and the local sequence. Remove just the physical group ID.
            def partitions(stream: list, counts: list) -> list:
                groups = [[] for _ in counts]
                for c, _, seq in stream:
                    groups[c].append(seq)
                return [sorted(g) for g in groups if g]

            x, y = partitions(u, left["length"]), partitions(v, right["length"])
            permuted += x == y
            equal_ctas += sum(i == j for i, j in zip(x, y, strict=True))
            ctas += len(x)
        result.append(dict(exact=same, permutation=permuted, same_ctas=equal_ctas, ctas=ctas))
    return dict(key=point["key"], layers=point["layers"], pairs=result)


def read(path: Path, smoke: Path, mechanisms: Path, workload: str | None = None) -> list:
    captures = set()
    points = isolation.points(
        mechanisms.parent, "mechanisms", captures, directory=mechanisms, workload=workload
    )
    selected = isolation.points(smoke.parent, "smoke", captures, directory=smoke)
    for key in SMOKE:
        if workload is not None and key[0] != workload:
            continue
        isolation.contrasts(points[key], selected[key])
    points.update(selected)
    require(len({p["commit"] for p in points.values()}) == 1, "mixed stream revisions")
    records = strict(lzma.decompress(path.read_bytes()))
    return [compare(doc, points[key]) for key, doc in zip(keys(workload), records, strict=True)]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workload")
    args = parser.parse_args()
    extract(args.lab, args.out, args.workload)
