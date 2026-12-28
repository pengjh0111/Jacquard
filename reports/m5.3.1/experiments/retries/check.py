"""Validate one retry window at a time in physical CTA order, across control hand-offs."""

from pathlib import Path
from statistics import median

import numpy as np
from archive import strict
from causality import analyze_arm, union
from clock_index import CASES
from evidence import digest, require
from single_row.check import pairs


def sequence(counts, records, warps: int, retained: bool) -> dict:
    v, c, t = records["value"], records["code"], records["time"]
    s = np.repeat(np.arange(len(counts)), counts)
    starts = np.flatnonzero(c == 54)
    require(len(starts) and starts[-1] + 1 < len(c), "incomplete direct attempt")
    hit = c[starts + 1] == 119
    ends = starts + 1 + hit
    require(
        ends[-1] < len(c)
        and hit.sum() == (c == 119).sum()
        and len(ends) == np.isin(c, [55, 56]).sum()
        and np.isin(c[ends], [55, 56]).all()
        and (v[starts + 1] == v[starts]).all()
        and (v[starts] == v[ends]).all()
        and (s[starts] == s[ends]).all()
        and (t[starts] <= t[starts + 1]).all()
        and (t[starts + 1] <= t[ends]).all(),
        "direct attempt pairing",
    )
    # CTA control can move across warps. Device globaltimer supplies one
    # common clock and no two control items in a CTA may be live at once.
    issued = {}
    for i in np.flatnonzero(c == 59):
        key = (int(s[i] // warps), int(v[i]))
        require(key not in issued, "duplicate direct issue")
        issued[key] = (int(t[i]), int(s[i]))
    order = np.lexsort((t[starts], s[starts] // warps))
    retries = cross = blocked = busy = 0
    pending = {}
    repeated = []
    blocked_ns = []
    all_ns = []
    seen = {}
    for j in order:
        a, b = int(starts[j]), int(ends[j])
        warp = int(s[a])
        cta = warp // warps
        key = (cta, int(v[a]))
        start, stop = int(t[a]), int(t[b])
        require(key in issued and start <= stop <= issued[key][0], "stale direct head")
        since = start
        same = False
        if cta in pending:
            prev, old, finish, available, first = pending[cta]
            require(finish <= start, "overlapping direct attempts")
            same = key == prev
            if same:
                retries += 1
                since = first
                cross += int(warp != old)
                busy += int(available)
                blocked += int(not available)
                repeated.append((start, stop))
            else:
                require(
                    available and finish <= issued[prev][0] <= start and old == issued[prev][1],
                    "head advanced without grant",
                )
                blocked_ns.append(issued[prev][0] - first)
        require(bool(hit[j]) == (retained and same), "direct reuse witness")
        seen[key] = cta
        pending[cta] = key, warp, stop, c[b] == 55, since
        all_ns.append(stop - start)
    for key, warp, finish, available, first in pending.values():
        require(
            available and finish <= issued[key][0] and warp == issued[key][1],
            "unfinished direct head",
        )
        blocked_ns.append(issued[key][0] - first)
    require(
        seen.keys() == issued.keys() and len(issued) + retries == len(starts), "attempt coverage"
    )
    return dict(
        attempts=len(starts),
        retries=retries,
        hits=int(hit.sum()),
        cross_warp=cross,
        after_wait=blocked,
        after_resource=busy,
        longest_ns=max(blocked_ns),
        attempt_median_ns=median(all_ns),
        retry_union_ns=union(repeated),
    )


def inspect(root: Path, retained: bool) -> list:
    meta = strict((root / "observation.json").read_bytes())
    result = []
    for i in range(len(meta["traces"])):
        with np.load(root / f"layer-{i}.npz", allow_pickle=False) as raw:
            result.append(sequence(raw["counts"], raw["records"], meta["warps"], retained))
    return result


def verify(root: Path, *, pilot: bool = False, bundle: dict | None = None) -> dict:
    if bundle is not None:
        require(len(bundle["arms"]) == 2 and not pilot, "retention arm coverage")
    data = strict((root / "pairs.json").read_bytes()) if bundle is None else bundle["data"]
    stamp = data["stamp"]
    require(
        tuple(stamp["key"]) in CASES and stamp["pilot"] == pilot and (pilot or not stamp["dirty"]),
        "retry origin",
    )
    baseline = None
    results = []
    binaries = set()
    for mask in range(2):
        path = root / str(mask) / "jq-f1"
        if bundle is None:
            check = analyze_arm(path, pilot=pilot)
            meta = strict((path / "observation.json").read_bytes())
            attempts = inspect(path, bool(mask))
        else:
            from retries.index import reconstruct

            meta, check, attempts = reconstruct(bundle["arms"][mask], bool(mask))
        require(check["stamp"] == dict(stamp, retain=bool(mask)), "retention flag")
        normal, trace = meta["artifacts"]
        art = normal["record"]
        cfg = art["resolved"]
        runtime = cfg["runtime"]
        require(
            cfg["compile"]["dispatch"] == "direct"
            and runtime["phi"] == 0
            and runtime["fragments"]["scan_limit"] == 1
            and not runtime["ablation"]["borrow"]
            and not runtime["ablation"]["migrate"]
            and runtime["ablation"]["mode"] == "compute",
            "nonfixed direct",
        )
        for instance in (normal, trace):
            rec = instance["record"]
            physical = instance["physical"]
            require(
                rec["runtime"] == art["runtime"]
                and rec["resolved"] == cfg
                and rec["files"]["kernel.cu"] == art["files"]["kernel.cu"]
                and digest(physical["sass"])
                and physical["active"] > 0
                and physical["registers"] == rec["resources"][0]["resources"]["registers"],
                "retention resources",
            )
            binaries.add(rec["files"]["kernel.cubin"])
        (kernel,) = art["resources"]
        n = len(check["layers"])
        node = dict(
            type=0,
            name=kernel["name"],
            grid=[kernel["grid"], 1, 1],
            block=[kernel["threads"], 1, 1],
            dynamic=kernel["smem_bytes"],
        )
        require(meta["nodes"] == [[node]] * (2 * n), "retention graph")
        work = [(r["domain"], r["order"]) for r in check["layers"]]
        equivalent = (
            check["identity"],
            work,
            cfg,
            art["runtime"],
            art["files"]["kernel.cu"],
            meta["errors"],
        )
        baseline = baseline or equivalent
        require(baseline == equivalent, "retention changed work, local order or output")
        for a, p in zip(attempts, check["layers"], strict=True):
            require(
                a["attempts"] - a["retries"] == p["leases"] and a["after_wait"] == p["unready"],
                "retry accounting",
            )
        results.append(
            dict(
                attempts=attempts, resources=normal["physical"], perturbation=check["perturbation"]
            )
        )
    require(len(binaries) == 4, "unchanged direct binary")
    stats = pairs(data["attempts"], n, masks=2)
    return dict(stamp=stamp, arms=[dict(row, **stats[i]) for i, row in enumerate(results)])


def faults() -> None:
    """Two physical warps hand the head back after a wait and a failed grant."""
    from evidence import Reject

    fmt = [("time", "<u8"), ("code", "<u4"), ("value", "<u4")]
    records = np.array(
        [
            (1, 54, 4),
            (2, 56, 4),
            (7, 54, 4),
            (8, 119, 4),
            (9, 55, 4),
            (10, 59, 4),
            (3, 54, 4),
            (4, 119, 4),
            (5, 55, 4),
        ],
        dtype=fmt,
    )
    counts = np.array([6, 3])
    row = sequence(counts, records, 2, True)
    require(
        (row["hits"], row["cross_warp"], row["after_wait"], row["after_resource"]) == (2, 2, 1, 1),
        "retry fixture",
    )
    for field, i, change, reason in (
        ("code", 3, 0, "direct attempt pairing"),
        ("value", 7, 9, "direct attempt pairing"),
        ("time", 6, 1, "overlapping direct attempts"),
        ("time", 5, 8, "stale direct head"),
    ):
        broken = records.copy()
        broken[field][i] = change
        try:
            sequence(counts, broken, 2, True)
        except Reject as exc:
            if str(exc) != reason:
                raise
        else:
            raise Reject(f"accepted changed {field} at {i}")
