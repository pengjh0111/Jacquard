"""Independently decode coupled execution, unit costs and physical trace records."""

import base64
import hashlib
import zlib
from collections import Counter

import numpy as np
from evidence import check_replays, digest, require
from matrix import WORKLOADS
from placement.check import paired

SIZES = (1, 7, 8, 9, 16, 17, 65, 200)
KINDS = ("weight", "activation")
ARMS = ("single", "pair")


def sha(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def binding(base: dict, arm: dict, sharing: str, coupled: bool, frames: int) -> tuple:
    cfg, limits = base["compile"], base["limits"]
    runtime = arm["resolved"]
    tables = runtime["tables"]
    end = limits["max_tokens"]
    weight = sharing == "weight"
    width, states, kind = (16, 1, "stream") if weight else (8, 2, "outer")
    row = dict(end=end, S=states, kind=kind, width=width, resident_width=8, outer_width=8)
    if coupled:
        row["sharing"] = sharing
    variants = cfg["variants"]
    requested = dict(strategy=[row])
    if frames == 1:
        requested.update(
            sigma=65536, lease_target=[dict(end=end, cost=1)], feed=["self"] * len(variants)
        )
    require(
        arm["request"] == dict(tables=requested)
        and all(tables[k] == value for k, value in requested.items()),
        "pair request",
    )
    origin = base["runtime"]
    require(
        not runtime["ablation"]["migrate"]
        and not runtime["ablation"]["borrow"]
        and runtime["ablation"]["mode"] == "auto"
        and runtime["phi"] == 0
        and runtime["fragments"]["scan_limit"] == 1
        and all(
            runtime[k] == v
            for k, v in origin.items()
            if k not in ("tables", "control", "lease", "prefetch")
        )
        and (frames == 1 or all(tables[k] == origin["tables"][k] for k in ("feed", "sigma"))),
        "pair controls",
    )
    blob = zlib.decompress(base64.b64decode(arm["words"], validate=True))
    require(sha(blob) == arm["digest"], "pair table checksum")
    words = np.frombuffer(blob, dtype="<u4")
    workers = limits["workers"] - cfg["controllers"]
    start = 12 + cfg["kernel"]["threads"] // 32 + 2 * workers
    first = start + end + 1
    targets = []
    for item in tables["lease_target"]:
        targets.extend([item["cost"]] * (item["end"] + 1 - len(targets)))
    require(
        words[3] == tables["sigma"]
        and len(targets) == end + 1
        and words[start:first].tolist() == targets,
        "pair lease target",
    )
    limit = first + 6 * (limits["record_stride"] + 1)
    feed = limit + 4 + 256
    phases = []
    for p in (0, 1):
        share = coupled and (weight or p == 0)
        family = "share_" + sharing if share else "row"
        size = 8 if share else width
        s = 1 if p or share else states
        variant = dict(family=family, N=size, S=s)
        require(variants.count(variant) == 1, "pair binding")
        v = variants.index(variant)
        key = 2 * v + p
        code = size // 8 + ((160 if weight else 192) if share else 64 * (s - 1))
        delegate = tables["feed"][v] == "delegate"
        require(words[feed + code] == delegate and not (share and delegate), "pair provider")
        price = tables["page_cost"][key]
        fixed = tables["chain_fixed"][key]
        merge = tables["merge_cost"][key]
        require(min(price, fixed, merge) > 0, "pair price")
        strategy = (4 if weight else 5) if share else int(s == 2)
        phases.append((code, delegate, price, fixed + merge, strategy))
    tag = width | (states << 16) | (phases[0][-1] << 24)
    expected = [tag, phases[0][2], phases[1][2], phases[0][3], phases[1][3], 0]
    require(np.all(words[first:limit].reshape(-1, 6) == expected), "pair variant words")
    return width, states, phases


def coverage(record: dict, counts: Counter, decoded: tuple, frames: int, workers: int) -> tuple:
    width, states, phases = decoded
    h, inner, _, _, _ = WORKLOADS["W1"]
    by_expert = {e: sum(n for x, n in counts.items() if x < e) for e in counts}
    expected = {
        (p, e, u)
        for p in (0, 1)
        for e, n in counts.items()
        for u in range(
            ((n + width - 1) // width) * ((h if p else 2 * inner) // 64 // (1 if p else states))
        )
    }
    pages = {}
    owners = {}
    required = Counter()
    totals = Counter()
    require(
        record["epoch"] > 0
        and record["migrations"] == 0
        and digest(record["trace"])
        and record["switches"] == record["transitions"],
        "pair trace",
    )
    for lease, values in enumerate(record["leases"]):
        (
            p,
            e,
            lo,
            hi,
            count,
            offset,
            rows,
            blocks,
            start,
            stop,
            part,
            parts,
            last,
            s,
            w,
            token,
            strategy,
            owner,
            executor,
            mode,
            cost,
        ) = values
        require(p in (0, 1) and e in counts, "pair work key")
        code, delegate, price, fixed, kind = phases[p]
        full = (inner if p else h) // 64
        require(
            w == width
            and s == (1 if p else states)
            and token == 0
            and kind == strategy
            and mode == int(kind >= 4)
            and 0 <= executor == owner < workers
            and blocks == (counts[e] + w - 1) // w
            and rows * 64 * s == (h if p else 2 * inner)
            and 0 <= lo < hi <= blocks * rows
            and count == min(w, counts[e] - (lo % blocks) * w)
            and offset == by_expert[e] + lo % blocks * w,
            "pair geometry",
        )
        require(
            0 <= part < parts == last <= full
            and (parts == 1 or (frames > 1 and hi == lo + 1))
            and (start, stop) == (part * full // parts, (part + 1) * full // parts),
            "pair cuts",
        )
        require(
            cost == (hi - lo) * ((stop - start) * price + (fixed if stop == full else 0)),
            "pair lease price",
        )
        for unit in range(lo, hi):
            key = (p, e, unit)
            require(key in expected and pages.get(key, 0) == start, "pair contribution")
            pages[key] = stop
            owners[key, part] = (owner, parts, start, stop)
            packet = (lease, p, e, unit % blocks, unit // blocks, start, stop - start, code, owner)
            required[5, packet, 8 if mode else 4, int(delegate)] += 1
            if delegate:
                required[4, packet, 1, 0] += 1
            totals["chains"] += 1
            totals["delegated"] += int(delegate)
            totals["coupled"] += mode
            totals["split"] += int(parts > 1)
            totals["pages"] += stop - start
    require(
        pages.keys() == expected
        and all(stop == (inner if p else h) // 64 for (p, _, _), stop in pages.items()),
        "pair domain",
    )
    for packet in record["packets"]:
        k, *coords, warp, participants, delegated = packet
        key = k, tuple(coords), participants, delegated
        require(
            required[key] > 0 and 0 <= warp < 8 and warp % participants == 0,
            "pair physical executor",
        )
        required[key] -= 1
    require(not any(required.values()), "pair missing execution")
    totals["switches"] = record["transitions"]
    return totals, owners


def point(doc: dict, revision: str, *, pilot: bool = False) -> dict:
    stamp = doc["stamp"]
    frames, share = doc["frames"], doc["share"]
    keys = doc["key"]
    b = keys[2]
    require(
        keys[:2] == ["W1", "hot:8"]
        and share in KINDS
        and frames in (1, 2)
        and stamp["pilot"] == pilot
        and stamp["commit"] == revision
        and stamp["seed"] == 919
        and (pilot or not stamp["dirty"])
        and stamp["uuid"]
        and not stamp["gpu"]["other_processes"],
        "pair provenance",
    )
    base = doc["artifact"]
    traced = doc["trace_artifact"]
    plan = base["resolved"]
    cfg = plan["compile"]
    require(
        plan == traced["resolved"]
        and plan["schema"] == 9
        and cfg["dispatch"] == "queue"
        and len(cfg["entries"]) == 1
        and cfg["pool"]["page_k"] == [64, 64]
        and cfg["fragments"]["capacity"] == frames
        and cfg["kernel"]["threads"] == 256
        and base["files"]["kernel.cubin"] != traced["files"]["kernel.cubin"]
        and digest(doc["physical"]["sass"])
        and doc["physical"]["active"] > 0,
        "pair image",
    )
    (kernel,) = base["resources"]
    ids = np.array(doc["ids"], dtype="<i4")
    require(ids.shape == (b, 8) and np.all((ids >= 0) & (ids < 128)), "pair ids")
    counts = Counter(ids.ravel().tolist())
    require(set(doc["arms"]) == set(ARMS), "pair arms")
    reference = doc["arms"]["single"]["identity"]
    n = len(reference["weights"])
    stats = {}
    owners = []
    outputs = []
    for key in ARMS:
        arm = doc["arms"][key]
        info = arm["identity"]
        require(
            info == reference
            and info["commit"] == revision
            and info["uuid"] == stamp["uuid"]
            and info["dirty"] == stamp["dirty"]
            and info["valid"] == b
            and info["inputs"]["ids"]["sha256"] == sha(ids.tobytes())
            and arm["method"] == "jq-f2",
            "pair inputs",
        )
        check_replays(arm["errors"], info, keys)
        node = dict(
            type=0,
            name=kernel["name"],
            grid=[kernel["grid"], 1, 1],
            block=[kernel["threads"], 1, 1],
            dynamic=kernel["smem_bytes"],
        )
        require(n == len(arm["layers"]) > 0 and arm["nodes"] == [[node]] * (2 * n), "pair Graph")
        params = binding(plan, arm, share, key == "pair", frames)
        totals = Counter()
        locations = {}
        hashes = []
        for i, layer in enumerate(arm["layers"]):
            expected = next(r for r in arm["errors"] if r["index"] == [0, 0, i])
            require(layer["layer"] == i and layer["output"] == expected["output"], "pair output")
            hashes.append(layer["output"])
            row, mapping = coverage(layer, counts, params, frames, kernel["workers"])
            totals.update(row)
            locations.update({(i, k): v for k, v in mapping.items()})
        stats[key] = dict(totals)
        owners.append(locations)
        outputs.append(hashes)
    left, right = owners
    common = left.keys() & right.keys()
    matched = [k for k in common if left[k][1:] == right[k][1:]]
    equal = len(matched) == len(left) == len(right)
    require(frames != 1 or equal, "single frame cuts")
    require(not equal or outputs[0] == outputs[1], "equal cuts changed output")
    return dict(
        key=keys,
        frames=frames,
        share=share,
        matched=len(matched),
        equal=equal,
        moved=sum(left[k][0] != right[k][0] for k in matched),
        arms=stats,
        **paired(doc, list(ARMS), 2 * n),
    )
