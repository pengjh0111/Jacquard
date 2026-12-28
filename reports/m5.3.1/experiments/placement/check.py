"""Verify real split participants, phase-local numbering and whole-graph samples."""

import base64
import hashlib
import lzma
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from archive import serial, strict
from causality import analyze_arm
from evidence import check_replays, digest, numeric, require
from matrix import WORKLOADS

SIZES = (30, 31, 32, 46, 47, 64)


def historical() -> dict:
    base = Path(__file__).resolve().parents[3] / "m5.2" / "results"
    calls = {}
    with lzma.open(base / "final_replay.jsonl.xz", "rb") as source:
        for line in source:
            entry = strict(line)["inputs"]
            key = tuple(entry[:3])
            require(key not in calls, "repeated R52 replay")
            where = {}
            for p, cta, work in entry[10]:
                for ordinal, items in work:
                    require(ordinal not in where, "repeated R52 executor")
                    where[ordinal] = (p, cta, len(items))
            calls[key] = where
    totals = Counter()
    with lzma.open(base / "logical.jsonl.xz", "rb") as source:
        for line in source:
            table = strict(line)
            key = table["w"], table["b"], table["route"]
            if key not in calls:
                continue
            locations = calls.pop(key)
            require(set(locations) == set(range(len(table["leases"]))), "R52 execution domain")
            groups = defaultdict(dict)
            for index, lease in enumerate(table["leases"]):
                owner, p, expert, start, stop = lease[:5]
                part, count = lease[8:10]
                actual, cta, n = locations[index]
                require(p == actual and stop - start == n, "R52 execution unit count")
                if count < 2:
                    continue
                for u in range(start, stop):
                    pair = groups[p, expert, u]
                    require(count == 2 and part not in pair, "R52 duplicate part")
                    pair[part] = (owner, cta)
            for pair in groups.values():
                require(set(pair) == {0, 1}, "R52 missing part")
                totals["same_owner"] += pair[0][0] == pair[1][0]
                totals["same_executor"] += pair[0][1] == pair[1][1]
                totals["pairs"] += 1
            totals["keys"] += 1
    require(
        not calls and totals == dict(keys=60, pairs=26470, same_owner=22873, same_executor=22621),
        "R52 locality census",
    )
    return dict(totals)


def locality(folder: Path, meta: dict, layer: int) -> dict:
    with np.load(folder / f"layer-{layer}.npz", allow_pickle=False) as file:
        records = file["records"]
        warp = np.repeat(np.arange(len(file["counts"])), file["counts"])
    tags = records["code"]
    values = records["value"]
    times = records["time"]
    workers = meta["artifacts"][0]["record"]["resources"][0]["workers"]
    warps = meta["warps"]
    policy = meta["stamp"]["cyclic"]
    parts = 1 if policy == 1 else 2
    groups = defaultdict(dict)
    phases = defaultdict(list)
    winners = {
        (int(warp[i] // warps), int(values[i])) for i in np.flatnonzero(np.isin(tags, [70, 72]))
    }
    load = [0] * workers
    # analyze_arm has already checked the entire identity packet, exact
    # contributors, publication, lifetime and the complete K endpoints.
    ordinal = {}
    for i in np.flatnonzero(tags == 100):
        packet = list(map(int, values[i : i + 22]))
        (
            ticket,
            unit,
            owner,
            page,
            part,
            total,
            block,
            variant,
            strategy,
            event,
            row,
            feed,
            count,
            offset,
            width,
            token,
            states,
        ) = packet[:17]
        lease, desc = packet[-2:]
        cta = int(warp[i] // warps)
        wg = int(warp[i] % warps) // 4
        phase = desc >> 31
        expert = (desc >> 16) & 16383
        pages = desc & 65535
        require(
            cta == owner < workers
            and total == parts
            and part < parts
            and pages > 0
            and page == part * pages,
            "placement cut or owner",
        )
        key = (
            phase,
            expert,
            unit,
            block,
            variant,
            strategy,
            event,
            row,
            feed,
            count,
            offset,
            width,
            token,
            states,
        )
        require(part not in groups[key], "duplicate observed split")
        if not part:
            ordinal[key] = lease
        groups[key][part] = (
            cta,
            wg,
            int(times[i + 18]),
            int(times[i + 19]),
            (cta, ticket) in winners,
        )
        phases[phase].append((lease, part, cta))
        load[cta] += pages
    require(set(phases) == {0, 1}, "missing projection")
    base = 0
    for phase in range(2):
        members = sorted(phases[phase])
        n, rem = divmod(len(members), parts)
        require(n >= 3 and rem == 0 and workers >= 3, "insufficient cyclic domain")
        # Invert the permutation independently on the logical ordinal.
        step = next(d for d in (1, 2) if d % workers and (n - d) % workers)
        for index, (lease, part, cta) in enumerate(members):
            u = index // parts
            slot = (u - step) % n if part and policy == 3 else u
            require(
                lease == base + index and part == index % parts and cta == slot % workers,
                "cyclic ownership",
            )
        base += len(members)
    counts = Counter(
        units=len(groups), same_cta=0, overlap=0, distinct_local_groups=0, second_wins=0
    )
    example = None
    flags = bytearray()
    for key in sorted(groups, key=ordinal.get):
        pair = groups[key]
        require(
            sorted(pair) == list(range(parts)) and sum(row[4] for row in pair.values()) == 1,
            "split coverage or publication",
        )
        if parts == 1:
            continue
        a, b = pair[0], pair[1]
        local = a[0] == b[0]
        overlap = max(a[2], b[2]) < min(a[3], b[3])
        require(
            local == (policy == 2) and (not (local and overlap) or a[1] != b[1]), "split locality"
        )
        require(a[1] < 4 and b[1] < 4, "worker group encoding")
        flags.append(a[1] | (b[1] << 2) | (int(overlap) << 4) | (int(b[4]) << 5))
        counts.update(
            same_cta=int(local),
            overlap=int(overlap),
            distinct_local_groups=int(local and a[1] != b[1]),
            second_wins=int(b[4]),
        )
        if example is None or overlap and not example["overlap"]:
            example = dict(unit=key, first=a, second=b, overlap=overlap)
    return dict(
        counts=counts,
        flags=base64.b64encode(flags).decode(),
        phase_units=[len(phases[p]) // parts for p in (0, 1)],
        partial_payload_bytes=sum(
            k[9] * (k[12] or 64 * k[13]) * 4 * parts for k in groups if parts > 1
        ),
        load_pages=load,
        example=example,
        units=hashlib.sha256(serial(sorted(groups))).hexdigest(),
    )


def check_layers(folder: Path, *, pilot: bool = False, compact: dict | None = None) -> list:
    results = []
    for policy in (1, 2, 3):
        if compact is None:
            path = folder / str(policy) / "jq-f1"
            derived = analyze_arm(path, pilot=pilot)
            meta = strict((path / "observation.json").read_bytes())
            layers = [locality(path, meta, i) for i in range(len(derived["layers"]))]
        else:
            meta = compact["observations"][policy - 1]
            layers = compact["index"][policy - 1]["layers"]
            derived = summary(meta, layers)
        stamp = meta["stamp"]
        require(stamp["cyclic"] == policy and stamp["pilot"] == pilot, "placement image")
        schedule = meta["artifacts"][0]["record"]["resolved"]
        require(schedule == meta["artifacts"][1]["record"]["resolved"], "trace schedule")
        resources = [
            (a["record"]["files"]["kernel.cubin"], a["physical"]) for a in meta["artifacts"]
        ]
        binaries = [
            zlib.decompress(base64.b64decode(a["record"]["runtime"], validate=True))
            for a in meta["artifacts"]
        ]
        require(len(binaries) == 2 and binaries[0] == binaries[1], "trace device table")
        for binary, artifact in zip(binaries, meta["artifacts"], strict=True):
            files = artifact["record"]["files"]
            require(
                hashlib.sha256(binary).hexdigest() == files["runtime.bin"]
                and digest(files["kernel.cubin"])
                and digest(files["kernel.cu"]),
                "placement artifact",
            )
        words = np.frombuffer(binaries[0], dtype="<u4")
        require(
            words[-1] == int(policy == 3) and words[3] == (65536 if policy == 1 else 0),
            "placement words",
        )
        if policy == 1:
            initial = resources
            baseline = words
        else:
            require(
                initial == resources
                and baseline.shape == words.shape
                and np.flatnonzero(baseline != words).tolist()
                == ([3] if policy == 2 else [3, len(words) - 1]),
                "placement changed image, budget or unrelated word",
            )
        tables = schedule["runtime"]["tables"]
        require(tables["sigma"] == (65536 if policy == 1 else 0), "partition control")
        require(
            schedule["compile"]["dispatch"] == "direct"
            and schedule["compile"]["kernel"]["max_parts"] == 2
            and tables["lease_target"]
            and all(t["cost"] == 1 for t in tables["lease_target"]),
            "placement template",
        )
        # Normalize only on a private copy. The raw schedule is evidence.
        schedule = strict(serial(schedule))
        schedule["runtime"]["tables"]["sigma"] = 0
        inputs = [
            meta["identity"]["inputs"],
            meta["identity"]["weights"],
            [(e["ids"], e["weights"]) for e in meta["errors"]],
        ]
        if policy == 1:
            common = schedule
            identity = inputs
            key = {k: v for k, v in stamp.items() if k != "cyclic"}
        else:
            require(
                common == schedule
                and identity == inputs
                and key == {k: v for k, v in stamp.items() if k != "cyclic"},
                "placement changed schedule, inputs or route",
            )
            require(
                [x["units"] for x in layers] == [x["units"] for x in results[0]["layers"]],
                "changed logical units",
            )
        if policy == 2:
            outputs = derived["identity"]
        if policy == 3:
            require(outputs == derived["identity"], "placement changed output bits")
        results.append(
            dict(
                layers=layers,
                stamp=stamp,
                artifacts=[a["physical"] for a in meta["artifacts"]],
                images=[image for image, _ in resources],
                table=hashlib.sha256(binaries[0]).hexdigest(),
                perturbation=derived["perturbation"],
                traces=meta["traces"],
            )
        )
    return results


def paired(doc: dict, methods: list, calls: int) -> dict:
    attempts = doc["attempts"]
    need = True
    require(1 <= len(attempts) <= 2, "attempt count")
    for raw in attempts:
        require(
            need and [row["mask"] for row in raw] == methods + methods[::-1], "placement attempt"
        )
        for entry in raw:
            require(
                entry["calls"] == calls
                and entry["warmup"] == 5
                and len(entry["samples_us"]) == len(entry["events_ms"]) == 50,
                "placement call count",
            )
            for clock in (entry["before"], entry["after"]):
                require(
                    all(
                        float(clock[k]) > 0
                        for k in ("clocks.sm", "clocks.mem", "power.draw", "temperature.gpu")
                    ),
                    "placement clock",
                )
            for ms, us in zip(entry["events_ms"], entry["samples_us"], strict=True):
                require(ms > 0, "placement event")
                numeric(us, ms * 1000 / calls, "placement normalization")
        values = [
            (a["samples_us"], b["samples_us"])
            for a, b in zip(raw[: len(methods)], reversed(raw[len(methods) :]), strict=True)
        ]
        need = any(abs(median(b) / median(a) - 1) > 0.03 for a, b in values)
    require(not need or len(attempts) == 2, "placement missing retry")
    return dict(drift=need, us=[median(a + b) for a, b in values])


def verify_layer(meta: dict, layer: dict, trace: dict) -> None:
    """Recount the compact observations without inferring overlap from CTA identity."""
    stamp = meta["stamp"]
    w, _, b = stamp["key"]
    h, inner, _, k, _ = WORKLOADS[w]
    policy = stamp["cyclic"]
    parts = 1 if policy == 1 else 2
    record = meta["artifacts"][0]["record"]
    workers = record["resources"][0]["workers"]
    pages = record["resolved"]["compile"]["pool"]["page_k"]
    n = sum(layer["phase_units"])
    require(
        workers >= 3
        and n > 0
        and digest(layer["units"])
        and digest(trace["digest"])
        and trace["events"] >= 22 * parts * n
        and 0 < trace["maximum"] <= meta["capacity"],
        "placement trace extent",
    )
    flags = np.frombuffer(base64.b64decode(layer["flags"], validate=True), dtype=np.uint8)
    left = flags & 3
    right = (flags >> 2) & 3
    overlap = (flags & 16) != 0
    require(
        len(flags) == (n if parts == 2 else 0)
        and (flags < 64).all()
        and (left * 4 < meta["warps"]).all()
        and (right * 4 < meta["warps"]).all()
        and (policy != 2 or not np.any((left == right) & overlap)),
        "placement physical groups",
    )
    require(
        layer["counts"]
        == dict(
            units=n,
            same_cta=n if policy == 2 else 0,
            overlap=int(overlap.sum()),
            distinct_local_groups=int((left != right).sum()) if policy == 2 else 0,
            second_wins=int((flags >> 5).sum()),
        ),
        "placement locality counts",
    )
    expected = [0] * workers
    for units, extent, page in zip(layer["phase_units"], (h, inner), pages, strict=True):
        require(units >= 3 and page > 0 and extent % (page * parts) == 0, "placement phase")
        # Rotation permutes the second-half work. Each ordinal still owns
        # the same number of equal-cost K pages for the phase.
        for cta in range(workers):
            expected[cta] += ((units + workers - 1 - cta) // workers) * (extent // page)
    require(expected == layer["load_pages"], "placement page balance")
    payload = 0 if parts == 1 else b * k * (2 * inner + h) * parts * 4
    require(payload == layer["partial_payload_bytes"], "placement partial payload")
    ex = layer["example"]
    if parts == 1:
        require(ex is None, "unexpected split")
        return
    a, c = ex["first"], ex["second"]
    require(
        a[4] != c[4]
        and (a[0] == c[0]) == (policy == 2)
        and 0 < a[2] <= a[3]
        and 0 < c[2] <= c[3]
        and (max(a[2], c[2]) < min(a[3], c[3])) == ex["overlap"] == bool(overlap.any()),
        "placement sample window",
    )


def summary(meta: dict, layers: list) -> dict:
    info = meta["identity"]
    stamp = meta["stamp"]
    require(
        meta["method"] == "jq-f1"
        and info["commit"] == stamp["commit"]
        and info["dirty"] == stamp["dirty"]
        and info["uuid"] == stamp["uuid"]
        and info["valid"] == stamp["key"][2],
        "placement provenance",
    )
    check_replays(meta["errors"], info, stamp["key"])
    n = len(info["weights"])
    require(n == len(layers) > 0, "placement layer count")
    for i, (layer, trace) in enumerate(zip(layers, meta["traces"], strict=True)):
        row = next(r for r in meta["errors"] if r["index"] == [0, 0, i])
        require(
            trace["layer"] == i and all(trace[k] == row[k] for k in ("output", "ids")),
            "placement replay identity",
        )
        verify_layer(meta, layer, trace)
    rounds = meta["timing"]
    require(len(rounds) == 6, "placement perturbation")
    for measurement in rounds:
        samples = measurement["samples_us"]
        require(
            measurement["calls"] == 2 * n and measurement["warmup"] == 5 and len(samples) == 50,
            "placement perturbation extent",
        )
        for ms, us in zip(measurement["events_ms"], samples, strict=True):
            require(ms > 0, "placement perturbation event")
            numeric(us, 1000 * ms / (2 * n), "placement perturbation conversion")
    return dict(
        identity=hashlib.sha256(
            serial(
                [
                    info["inputs"],
                    info["weights"],
                    [(r["index"], r["ids"], r["output"]) for r in meta["errors"]],
                ]
            )
        ).hexdigest(),
        perturbation=[
            median(rounds[i]["samples_us"] + rounds[5 - i]["samples_us"]) for i in range(3)
        ],
    )
