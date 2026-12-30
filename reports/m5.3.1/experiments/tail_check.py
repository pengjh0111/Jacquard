"""Cross-check the native regression sessions and independently resolved interventions."""

import base64
import copy
import lzma
import zlib
from pathlib import Path

import numpy as np
from archive import check_suite, point_record
from evidence import digest, require
from loans import check as check_loans
from matrix import EXPERIMENTS
from tail_matrix import historical, populations


def observations(item: dict, n: int) -> dict:
    run = item["run"]
    art = run["artifact"]
    rows = run["plans"]
    require([p["layer"] for p in rows] == list(range(n)), "action rotation")
    require(len(art["resources"]) == len(run["physical"]) > 0, "action resources")
    for kernel, physical in zip(art["resources"], run["physical"], strict=True):
        require(
            physical["registers"] == kernel["resources"]["registers"]
            and physical["active"] > 0
            and physical["dynamic"] == kernel["smem_bytes"]
            and digest(physical["sass"]),
            "action residency",
        )
    rt = art["resolved"]["runtime"]
    for r in rows:
        e = next(t for t in item["errors"] if t["index"] == [0, 0, r["layer"]])
        require((r["ids"], r["output"]) == (e["ids"], e["output"]), "action output")
        last = r["last"]
        require(
            r["epoch"] > 0
            and 0 <= last["id"] < r["leases"]
            and 0 <= r["delayed"] <= r["leases"]
            and 0 <= r["split_parts"] < r["leases"]
            and 0 <= r["switches"] <= r["leases"]
            and 0 < r["first_issue"] <= last["issue_ns"] <= last["start_ns"] <= last["end_ns"]
            and all(digest(r[k]) for k in ("cost", "owner", "executor", "decomposition"))
            and r["supply"] == rt["tables"]["feed"],
            "action lease identity",
        )
        require(
            0 <= r["transfers"] <= r["leases"] and len(r["transfer_kinds"]) == r["migrations"],
            "migration actions",
        )
        if not rt["ablation"]["migrate"]:
            require(not r["transfers"] and not r["migrations"], "unrequested transfer")
    return {
        k: sum(r[k] for r in rows)
        for k in ("leases", "transfers", "migrations", "switches", "delayed", "split_parts")
    }


def contrast(session: dict, group: str, n: int) -> dict:
    methods = EXPERIMENTS[group]
    admission = session["admission"]
    result = {m: observations(admission[m], n) for m in methods}
    if group == "borrowing":
        for m in methods:
            result[m]["loans"] = check_loans(admission[m], n)
    runs = [admission[m]["run"] for m in methods]
    artifacts = [r["artifact"] for r in runs]
    if group == "native":
        require(len({r["identity"]["interpreter"] for r in runs}) == 3, "native interpreter reuse")
        require(len({r["identity"]["package"] for r in runs}) == 3, "native package reuse")
    else:
        left, right = artifacts
        protect = group.endswith("-reserve")
        if group not in ("selection", "joint"):
            expected = copy.deepcopy(left["resolved"])
            rt = expected["runtime"]
            if group == "scanning":
                rt["fragments"]["scan_limit"] = 2
            elif not protect:
                field, value = {
                    "migration": ("migrate", True),
                    "borrowing": ("borrow", True),
                    "modes": ("mode", "auto"),
                }[group]
                rt["ablation"][field] = value
            require(expected == right["resolved"], "intervention changed unrelated schedule")
            require(
                (left["files"]["kernel.cubin"] != right["files"]["kernel.cubin"]) == protect,
                "intervention binary",
            )
            a, b = [
                np.frombuffer(
                    zlib.decompress(base64.b64decode(x["runtime"], validate=True)), dtype="<u4"
                )
                for x in artifacts
            ]
            ctrl = len(a) - expected["limits"]["max_tokens"] - 9
            offsets = {
                "migration": [ctrl],
                "borrowing": [11],
                "scanning": [1],
                "modes": [ctrl - 516],
            }
            require(
                a.shape == b.shape and np.flatnonzero(a != b).tolist() == offsets.get(group, []),
                "intervention device words",
            )
            if group == "modes":
                require((a[ctrl - 516], b[ctrl - 516]) == (1, 0), "mode encoding")
        for a, b in zip(runs[0]["plans"], runs[1]["plans"], strict=True):
            require(
                all(
                    a[k] == b[k]
                    for k in ("ids", "output", "decomposition", "owner", "phases", "supply", "cost")
                ),
                "intervention changed work",
            )
    return result


def read(
    root: Path, suite: str, seed: int, *, drivers: dict | None = None, captures: set | None = None
) -> dict:
    keys = populations()[suite]
    require(seed == 7301 or (seed == 919 and suite == "actions"), "intervention seed")
    (revision,) = check_suite(root, suite, keys, seed, drivers=drivers, captures=captures)
    old = historical()
    rows = {}
    for path in sorted(root.glob("points-*.jsonl.xz")):
        for raw in lzma.decompress(path.read_bytes()).splitlines():
            p = point_record(raw)
            key = tuple(p["key"])
            groups = {}
            for group, s in p["groups"].items():
                obs = contrast(s, group, p["layers"])
                last = s["attempts"][-1]
                us = {m: last["results"][m]["median"] for m in EXPERIMENTS[group]}
                groups[group] = dict(actions=obs, us=us, drift=last["drift"])
            row = dict(key=key, uuid=p["uuid"], historical=old.get(key), groups=groups)
            if "native" in groups:
                native = groups["native"]["us"]
                r52, r53, n = (native[m] for m in EXPERIMENTS["native"])
                row.update(reproduced=r53 > 1.03 * r52, new=n > 1.03 * r53, residual=n > 1.03 * r52)
            rows[key] = row
    return dict(revision=revision, seed=seed, rows=[rows[k] for k in keys])
