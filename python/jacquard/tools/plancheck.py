"""Read the device lease log and verify coverage without computing a schedule."""

import heapq
from collections import Counter, defaultdict
from typing import Any

import numpy as np

FIELDS = (
    "id owner executor projection expert block begin end rows pages count offset "
    "cost width issue_ns end_ns start_ns first_parts last_parts publish_ns issues states "
    "strategy switch_ns mode "
    "done_cost completed issued idle page stop blocks part selection_ns blocked_ns token_rows"
).split()


TRANSFERS = "id transfer_ns source destination late_ns early_ns transfer_kind receive_ns".split()


def decode(snapshot: np.ndarray, manifest: dict) -> dict[str, Any]:
    require(snapshot.ndim == 1 and snapshot.nbytes % 8 == 0, "unaligned log", snapshot.shape)
    words = snapshot.view("<u8")
    header = manifest["plan_header_words"]
    require(3 <= header <= len(words), "truncated header", (header, len(words)))
    tail = header + int(words[0]) * len(FIELDS)
    moves = int(words[header - 1])
    if (
        manifest["lease_words"] != len(FIELDS)
        or manifest["transfer_words"] != len(TRANSFERS)
        or max(moves, int(words[0])) > manifest["plan_capacity"]
        or len(words) != tail + moves * len(TRANSFERS)
    ):
        raise ValueError("lease log disagrees with compiled layout")
    rows = words[header:tail].reshape(-1, len(FIELDS))
    transfers = words[tail:].reshape(-1, len(TRANSFERS))
    kernel = manifest["kernels"][0]
    leases = [dict(zip(FIELDS, row, strict=True)) for row in rows.tolist()]
    end = 2 + 2 * kernel["workers"]
    packs = end + manifest["layer"]["experts"]
    layer = manifest["layer"]
    capacity = manifest["publication_capacity"]
    slots = manifest["plan_tokens"] * layer["top_k"]
    stride = manifest["hidden_log_stride"]
    shared = layer["shared_intermediate"] or 0
    marks = slots * (layer["intermediate"] // 32) + manifest["plan_tokens"] * (shared // 32)
    start = packs + stride * (slots + manifest["plan_tokens"] * bool(shared))
    require(capacity == marks and start + 2 * marks + 1 == header, "publication capacity", marks)
    records = words[start : header - 1].reshape(-1, 2)
    used = np.flatnonzero(records[:, 0] | records[:, 1])
    publications = {}
    for i, (stamp, tag) in zip(used.tolist(), records[used].tolist(), strict=True):
        require(0 < stamp < (1 << 64) - 1, "missing or duplicate publication", i)
        publications[i] = dict(mark_ns=stamp, epoch=tag >> 32, lease=tag & 0xFFFFFFFF)
    return {
        "plan_tokens": manifest["plan_tokens"],
        "publications": publications,
        "pack_ns": words[end:packs].tolist(),
        "hidden_stride": manifest["hidden_log_stride"],
        "hidden_ns": words[packs:start].tolist(),
        "generation": int(words[1]),
        "forecasts": [
            dict(bootstrap_ns=a, predicted_end_ns=b)
            for a, b in words[2:end].reshape(-1, 2).tolist()
        ],
        "leases": leases,
        "progress": [{k: r[k] for k in ["executor", "end_ns", *FIELDS[25:29]]} for r in leases],
        "mode_changes": [
            {k: r[k] for k in ["executor", "switch_ns", "mode", "id"]}
            for r in leases
            if r["switch_ns"]
        ],
        "migrations": [dict(zip(TRANSFERS, row, strict=True)) for row in transfers.tolist()],
        "inbox_capacity": kernel["inbox_capacity"],
        "layer": manifest["layer"],
        "page_k": manifest["page_k"],
        "workers": kernel["workers"],
    }


def require(condition: bool, problem: str, key: object) -> None:
    if not condition:
        raise ValueError(f"plancheck {problem} at {key}")


def _check_publications(plan: dict, contributors: dict) -> None:
    """Join each merged band to its winning split part, before the device release.

    A lease can execute multiple units concurrently. start_ns is only observed
    for the first unit. publish_ns and a whole-block event store maxima.
    """
    records = plan["publications"]
    epoch = plan["generation"]
    require(0 < epoch < 1 << 32, "generation", epoch)
    require(records.keys() == contributors.keys(), "publication domain", len(records))
    hidden = Counter()
    maxima = Counter()
    for index, entries in contributors.items():
        mark = records[index]
        stamp, winner = mark["mark_ns"], mark["lease"]
        require(mark["epoch"] == epoch, "stale publication epoch", index)
        require(winner in entries, "wrong publishing part", (index, winner))
        for i, (unit, event) in entries.items():
            lease = plan["leases"][i]
            lower = lease["start_ns"] if unit == lease["begin"] else lease["issue_ns"]
            require(lower <= stamp, "publication precedes contributor", (index, i))
            if i == winner:
                require(stamp <= lease["end_ns"], "publication after retirement", i)
                maxima[i] = max(maxima[i], stamp)
                hidden[event] = max(hidden[event], stamp)
    for lease in plan["leases"]:
        i = lease["id"]
        require(lease["publish_ns"] == maxima[i], "lease publication maximum", i)
    observed = {i: t for i, t in enumerate(plan["hidden_ns"]) if t}
    require(observed == dict(hidden), "event publication maximum", len(observed))


def check(plan: dict[str, Any]) -> None:
    layer = plan["layer"]
    shared = layer["experts"]
    require(all(e >= -1 for token in plan["ids"] for e in token), "invalid expert", "negative")
    require(len(plan["ids"]) <= plan["plan_tokens"], "token capacity", len(plan["ids"]))
    require(all(len(row) == layer["top_k"] for row in plan["ids"]), "slot extent", layer["top_k"])
    require(len(plan["pack_ns"]) == shared, "pack log extent", shared)
    contributors = defaultdict(dict)
    counts = Counter(e for token in plan["ids"] for e in token if e >= 0)
    require(all(e < shared for e in counts), "invalid expert", counts)
    if layer["shared_intermediate"] and plan["ids"]:
        counts[shared] = len(plan["ids"])
    workers = plan["workers"]
    base = {}
    tokens = 0
    for e in sorted(counts):
        base[e] = tokens
        tokens += counts[e]
    costs = Counter()
    ownership = {}
    geometry = {}
    cuts = {}
    cursor = defaultdict(int)
    timeline = defaultdict(list)
    eligible = defaultdict(list)
    history = defaultdict(list)
    stamp = 0
    for event in plan["migrations"]:
        i = event["id"]
        require(0 <= i < len(plan["leases"]), "transfer lease id", i)
        require(0 < event["transfer_ns"] and stamp <= event["transfer_ns"], "transfer order", i)
        stamp = event["transfer_ns"]
        history[i].append(event)
    previous = None
    for i, lease in enumerate(plan["leases"]):
        e, p = lease["expert"], lease["projection"]
        begin, end = lease["begin"], lease["end"]
        page, stop = lease["page"], lease["stop"]
        key = (p, e != shared, e, begin, page)
        require(lease["id"] == i and lease["issues"] == 1, "missing or duplicate execution", i)
        require(e in counts and p in (0, 1), "unknown work", key)
        require(previous is None or key > previous, "key order", key)
        previous = key
        inner = layer["shared_intermediate"] if e == shared else layer["intermediate"]
        rows = (layer["hidden"] if p else 2 * inner) // 64
        pages = (inner if p else layer["hidden"]) // plan["page_k"][p]
        n, states = lease["width"], lease["states"]
        require(n > 0 and states in (1, 2) and (not p or states == 1), "tile shape", i)
        strategy = lease["strategy"]
        require(strategy in range(6), "unknown strategy", strategy)
        require(n % 8 == 0 and (strategy == 4 or (n & (n - 1)) == 0), "variant width", n)
        require((states == 2) == (strategy in (1, 5)), "strategy states", i)
        require(not p or strategy in (0, 4), "Down source", i)
        require(e != shared or strategy == 0, "shared source", i)
        require(strategy != 2 or counts[e] <= n, "resident extent", i)
        if strategy in (4, 5):
            require(lease["mode"] == 1 and e != shared, "unpaired executor", i)
            if lease["strategy"] == 4:
                require(n % 16 == 0 and states == 1, "weight sharing", i)
            else:
                require(p == 0 and states == 2, "activation sharing", i)
        transposed = lease["token_rows"]
        if transposed:
            require(
                e != shared
                and n == 64
                and strategy in (0, 3)
                and states == 1
                and transposed in (128, 192, 256),
                "token tile",
                i,
            )
        span = transposed // 64 if transposed else states
        blocks = (counts[e] + n - 1) // n
        require(
            lease["blocks"] == blocks and lease["pages"] == pages and lease["rows"] * span == rows,
            "matrix extent",
            i,
        )
        shape = (n, span, lease["first_parts"], transposed, strategy)
        require(
            geometry.setdefault((e, p), shape) == shape and lease["last_parts"] == shape[2],
            "inconsistent cut target",
            i,
        )
        if p:
            require(
                (e, 0) in geometry
                and geometry[e, 0][0] == n
                and geometry[e, 0][3] == transposed
                and (geometry[e, 0][4] == 4) == (strategy == 4),
                "projection mismatch",
                key,
            )
        first = begin % blocks
        require(
            lease["block"] == first
            and lease["count"] == min(n, counts[e] - first * n)
            and lease["offset"] == (0 if e == shared else base[e]) + first * n,
            "token block mismatch",
            i,
        )
        require(
            0 <= begin < end <= blocks * lease["rows"]
            and 0 <= page < stop <= pages
            and lease["cost"] > 0,
            "unit or page extent",
            i,
        )
        require(end == begin + 1 or (page == 0 and stop == pages), "partial multi-unit lease", i)
        require(cursor[e, p] == begin * pages + page, "page gap or overlap", key)
        cursor[e, p] = (end - 1) * pages + stop
        part = lease["part"]
        require(
            0 <= part < shape[2]
            and (part == 0) == (page == 0)
            and (part + 1 == shape[2]) == (stop == pages),
            "part numbering",
            i,
        )
        require(
            cuts.setdefault((e, p, part), (page, stop)) == (page, stop), "inconsistent cut point", i
        )
        if part:
            require(plan["leases"][i - 1]["part"] == part - 1, "part order", i)
        worker, owner = lease["executor"], lease["owner"]
        require(0 <= worker < workers and 0 <= owner <= workers, "invalid executor", key)
        costs[owner] += lease["cost"]
        if e != shared:
            require(ownership.get(p, 0) <= owner, "discontiguous phase assignment", key)
            ownership[p] = owner
        holder = owner
        arrived = 0
        intervals = []
        for event in history[i]:
            kind = event["transfer_kind"]
            target = event["destination"]
            require(
                kind in (1, 2)
                and holder == event["source"]
                and 0 <= target < workers
                and target != holder,
                "transfer endpoints",
                key,
            )
            require(event["transfer_ns"] <= lease["issue_ns"], "transfer after issue", key)
            if kind == 1:
                require(
                    holder < workers
                    and event["late_ns"] >= event["early_ns"] >= event["transfer_ns"],
                    "invalid migration",
                    key,
                )
            else:
                require(holder == workers, "pool ownership", key)
            if holder < workers and arrived < event["transfer_ns"]:
                intervals.append((holder, arrived, event["transfer_ns"]))
            arrived = event["receive_ns"]
            require(not arrived or arrived >= event["transfer_ns"], "receipt before transfer", i)
            if not arrived:
                # A second CAS can leave a stale message in flight at shutdown.
                arrived = lease["issue_ns"]
            holder = target
        require(holder == worker, "ownership", key)
        require(0 < lease["issue_ns"] <= lease["start_ns"] <= lease["end_ns"], "lifetime", key)
        ready = 0
        stride = plan["hidden_stride"]
        require(stride in (1, layer["intermediate"] // 32), "hidden log stride", stride)
        if not p:
            for unit in range(begin, end):
                band, block = divmod(unit, blocks)
                offset = block * n
                event = (base[e] + offset) * stride
                if e != shared:
                    index = (base[e] + offset) * (inner // 32) + band
                    if stride > 1:
                        event += band
                else:
                    routed = plan["plan_tokens"] * layer["top_k"] * (layer["intermediate"] // 32)
                    index = routed + offset * (inner // 32) + band
                contributors[index][i] = (unit, event)
        if p:
            for unit in range(begin, min(end, begin + blocks)):
                slot = (base[e] + unit % blocks * n) * stride
                bands = 1
                if stride > 1 and e != shared:
                    up = geometry[e, 0]
                    bands = 2 * inner // (64 * up[1])
                # Use the producer's span. Down resets the row state count.
                first_band = page * bands // pages
                last_band = (stop * bands + pages - 1) // pages
                for index in range(slot + first_band, slot + last_band):
                    require(index < len(plan["hidden_ns"]), "truncated hidden log", index)
                    t = plan["hidden_ns"][index]
                    require(0 < t <= lease["issue_ns"], "hidden dependency", (key, index))
                    ready = max(ready, t)
        elif lease["strategy"] == 3:
            ready = plan["pack_ns"][e]
            require(0 < ready <= lease["issue_ns"], "packed activation dependency", key)
        lease["ready_ns"] = ready
        intervals.append((worker, arrived, lease["issue_ns"]))
        for w, lower, upper in intervals:
            blocked = lease["blocked_ns"]
            observed = blocked if lower <= blocked < upper else 0
            eligible[w].append((max(ready, observed, lower), i, upper))
        timeline[worker].append(lease)
    require(len(plan["forecasts"]) == workers, "forecast count", workers)
    for w, forecast in enumerate(plan["forecasts"]):
        require(
            forecast["predicted_end_ns"] - forecast["bootstrap_ns"] == costs[w], "bootstrap cost", w
        )
    for e in counts:
        for p in range(2):
            require((e, p) in geometry, "missing tokens", e)
            n, span, _, _, _ = geometry[e, p]
            inner = layer["shared_intermediate"] if e == shared else layer["intermediate"]
            rows = (layer["hidden"] if p else 2 * inner) // (64 * span)
            pages = (inner if p else layer["hidden"]) // plan["page_k"][p]
            require(
                cursor[e, p] == rows * pages * ((counts[e] + n - 1) // n), "missing pages", (e, p)
            )
    _check_publications(plan, contributors)
    for w, entries in timeline.items():
        arrivals = sorted(eligible[w])
        pending = []
        pos = 0
        for entry in sorted(entries, key=lambda item: item["issue_ns"]):
            now = entry["selection_ns"]
            require(0 < now <= entry["issue_ns"], "selection time", entry["id"])
            while pos < len(arrivals) and arrivals[pos][0] < now:
                _, key, issued = arrivals[pos]
                heapq.heappush(pending, (key, issued))
                pos += 1
            while pending and pending[0][1] <= entry["issue_ns"]:
                heapq.heappop(pending)
            require(
                not pending or pending[0][0] > entry["id"],
                "P1 issue order",
                (w, entry["id"], pending[:2], now),
            )
