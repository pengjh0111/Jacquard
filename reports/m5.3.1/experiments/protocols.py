"""Check the exact compiler domain, encoded services and worker triplets."""

import base64
import gzip
import hashlib
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from archive import strict
from bundle import read
from evidence import digest, require
from matrix import WORKLOADS

# These expectations are independent of both the injection driver and the archive.
SUFFIX = {
    "drop_slot_domain": (7, "missing dependency local"),
    "wrong_map": (7, "incompatible view map"),
    "wrong_input": (7, "wrong activation source"),
    "slot_domain": (7, "incorrect token/slot domain"),
    "x_type": (7, "operand dtype disagrees"),
    "hidden_type": (7, "operand dtype disagrees"),
    "wrong_ids": (7, "ordered slot reduction"),
    "wrong_reduction": (7, "ordered slot reduction"),
    "missing_line": (7, "missing routed line"),
    "wrong_weight_layout": (7, "interleave group does not match"),
    "bad_stride": (7, "incompatible record columns"),
    "drop_slots": (7, "missing dependency valid_pairs"),
    "drop_hidden": (7, "missing dependency expert_rows"),
    "select_k": (7, "selector route bindings"),
    "omit_shared": (7, "shared reduction input disagrees"),
    "drop_router_units": (7, "missing dependency router_units"),
    "drop_shared_rows": (7, "missing dependency shared_rows"),
    "drop_valid_tokens": (7, "missing dependency valid_tokens"),
    "bad_after": (8, "missing w13 dependency"),
    "split_pointer": (8, "split or snap pointer"),
    "mode_eligibility": (8, "inconsistent eligibility"),
    "bad_barrier": (8, "incorrect full or empty"),
    "bad_phase": (8, "invalid initial phase"),
    "warp_dtype": (8, "warp.worktype.T"),
    "missing_feed_opcode": (9, "unbound feed worktype"),
    "missing_chain_opcode": (9, "unbound chain worktype"),
    "wrong_dispatch": (10, "dispatch disagrees"),
    "wrong_bands": (10, "bands disagree"),
    "feed_pointer": (10, "inconsistent feed_offset"),
}
SCHEDULE = {
    "old": "unknown schema value",
    "unknown": "runtime.unsupported: unknown field",
    "migrate": "requires runtime.ablation migrate=false",
    "invalid_override": "runtime.ablation.strategy",
    "zero_packed": "missing or overflowing Up service",
    "missing_prime": "missing fragment service 64_3_2_128_1_1_0_1_0_1",
}
CONTRACTS = frozenset(
    [
        *SUFFIX,
        *SCHEDULE,
        *("update_" + name for name in SCHEDULE),
        "provider_compile",
        "provider_runtime",
    ]
)
INTERNAL = {
    "select_k",
    "omit_shared",
    "drop_router_units",
    "drop_shared_rows",
    "drop_valid_tokens",
    "missing_static",
    "extra_edge",
    "late_stride",
    "absent_down",
    "static_count",
    "late_bands",
}


def get(path: Path, revision: str, files: dict | None = None) -> dict:
    if files is None:
        require(path.is_file(), "missing protocol " + str(path))
        raw = gzip.decompress(path.read_bytes())
    else:
        require(path in files, "missing protocol " + str(path))
        raw = files[path]
    result = strict(raw)
    stamp = result["stamp"]
    require(not stamp["dirty"] and stamp["commit"] == revision, "stale protocol " + str(path))
    return result


STORAGE_DIAGNOSTICS = {
    "missing_static": "missing static placement",
    "extra_edge": "unsupported predecessors",
    "late_stride": "invalid grouped record stride",
    "absent_down": "incomplete projection lines",
    "static_count": "inconsistent static placement",
    "late_bands": "inconsistent routed band count",
    "launch_grid": "launch disagrees",
    "signal_extent": 'inconsistent region "h"',
    "group_extent": 'inconsistent region "pairs"',
    "panel_extent": 'inconsistent region "pages"',
    "wrong_target": "target disagrees with jq.target",
    "wrong_interval": "interval disagrees with schedule",
    "static_policy": "unsupported static placement",
}


def suffix_case(
    rows: dict, name: str, stage: int, diagnostic: str, *, storage: bool = False
) -> None:
    item = rows["storage" if storage else "cases"][name]
    entry = "W5-internal" if name in INTERNAL else "W1-external"
    hashes = rows["defaults"][entry]
    previous = [
        value
        for key, value in hashes.items()
        if key.startswith(f"{stage:02d}-") and key.endswith(".mlir")
    ]
    require(
        item["stage"] == stage
        and item["entry"] == entry
        and previous == [item["base"]]
        and digest(item["mutation"])
        and item["mutation"] != item["base"]
        and item["new"] != item["old"],
        "suffix source " + name,
    )
    require(
        item.get("exit") == 1 and item["expected"] == diagnostic and diagnostic in item["observed"],
        "probe diagnostic " + name,
    )


def layout_cases(rows: dict) -> None:
    require(set(rows["storage"]) == set(STORAGE_DIAGNOSTICS), "layout probe population")
    for name, diagnostic in STORAGE_DIAGNOSTICS.items():
        suffix_case(rows, name, 10, diagnostic, storage=True)


def schedule_cases(cases: dict) -> None:
    for name, diagnostic in SCHEDULE.items():
        a, b = cases[name], cases["update_" + name]
        require(
            a["incremental"] is False
            and b["incremental"] is True
            and a["update"]
            and a["update"] == b["update"]
            and not a["files"]
            and set(b["files"]) == {"runtime.bin", "schedule.json", "compile_report.json"}
            and all(digest(value) for value in b["files"].values()),
            "schedule path " + name,
        )
        for case in (a, b):
            require(
                case["expected"] == diagnostic
                and diagnostic in case["observed"]
                and case.get("exit") == 1,
                "schedule diagnostic " + name,
            )
    for key, incremental in (("provider_compile", False), ("provider_runtime", True)):
        case = cases[key]
        require(
            case["incremental"] is incremental
            and case["exit"] == 0
            and not case["observed"]
            and case["expected"] == "resolved",
            "provider resolution",
        )


def check_charges(view: dict, rows: np.ndarray, desc: dict, code: str) -> None:
    """Integrate the page price over every unit. Only the final part pays fixed cost."""
    limits = view["limits"]
    hidden, inner = limits["hidden"], limits["intermediate"]
    counts = Counter(e for token in view["ids"] for e in token if e != -1)
    require(
        counts
        and max(counts.values()) < len(rows)
        and all(0 <= e < limits["experts"] for e in counts),
        code + " price domain",
    )
    width, span = desc["width"], desc["token_rows"]
    require(
        width > 0 and span > 0 and not (2 * inner % span or hidden % span),
        code + " projection extent",
    )
    intervals = defaultdict(list)
    for phase, expert, begin, end, part, lo, hi, owner, cost, strategy, tokens, columns in view[
        "routed"
    ]:
        require(
            phase in (0, 1)
            and expert in counts
            and 0 <= owner < limits["workers"]
            and (strategy, tokens, columns) == (0 if phase else 3, width, span),
            code + " lease identity",
        )
        pages = (hidden, inner)[phase] // view["page_k"][phase]
        blocks = (counts[expert] + width - 1) // width
        require(
            0 <= begin < end <= blocks * ((2 * inner, hidden)[phase] // span)
            and 0 <= lo < hi <= pages
            and (end == begin + 1 or (lo, hi) == (0, pages)),
            code + " K interval",
        )
        row = rows[counts[expert]]
        expected = (hi - lo) * int(row[1 + phase])
        if hi == pages:
            expected += int(row[3 + phase])
        require(cost == (end - begin) * expected, code + " routed price")
        for unit in range(begin, end):
            intervals[phase, expert, unit].append((part, lo, hi))
    # Rebuild the unit domain from the actual assignments, including duplicate slots.
    for expert, count in counts.items():
        blocks = (count + width - 1) // width
        for phase, outputs in enumerate((2 * inner, hidden)):
            pages = (hidden, inner)[phase] // view["page_k"][phase]
            for unit in range(blocks * (outputs // span)):
                pieces = sorted(intervals.pop((phase, expert, unit), []))
                n = len(pieces)
                require(
                    n > 0
                    and pieces == [(i, i * pages // n, (i + 1) * pages // n) for i in range(n)],
                    code + " routed coverage",
                )
    require(not intervals, code + " extra price unit")


def check_image(view: dict, code: str) -> bytes:
    raw = zlib.decompress(base64.b64decode(view["words"], validate=True))
    words = np.frombuffer(raw, dtype="<u4")
    table = view["table"]
    limits = view["limits"]
    strategy = table["strategy"]
    require(len(strategy) == 1 and strategy[0]["kind"] == "packed", "service control domain")
    desc = strategy[0]
    # One compiled entry in these controls. The controller suffix includes
    # max_tokens + 1 hysteresis samples. Neither token count nor B is record_stride.
    end = len(words) - limits["max_tokens"] - 9
    # Four mode fields followed by two 256-entry tables for gains and providers.
    variants_end = end - 4 - 2 * 256
    start = variants_end - 6 * (limits["record_stride"] + 1)
    require(start > 12 and desc["end"] == limits["max_tokens"], code + " service extent")
    rows = words[start:variants_end].reshape(-1, 6)
    packed = [
        desc["width"] | (desc["S"] << 16) | (3 << 24),
        table["up_source_cost"][-2],
        table["page_cost"][-1],
        *[a + b for a, b in zip(table["chain_fixed"][-2:], table["merge_cost"][-2:], strict=True)],
        desc["token_rows"],
    ]
    require(np.all(rows[1:] == packed), code + " encoded token service")
    feed = words[end - 256 : end]
    providers = table["feed"]
    executable = 128 + desc["token_rows"] // 64
    require(
        providers
        and set(providers) <= {"delegate", "self"}
        and 128 < executable < 160
        and np.all(feed <= 1)
        and sum(s == "delegate" for s in providers) == int(feed.sum())
        and feed[executable] == int(providers[-1] == "delegate"),
        code + " encoded provider",
    )
    check_charges(view, rows, desc, code)
    if code == "C3":
        static = rows[0].tolist()
        width = static[0] & 65535
        shared = limits["shared_intermediate"]
        require(width and static[0] >> 16 == 1 and not static[5] and shared, "C3 shared variant")
        blocks = (len(view["ids"]) + width - 1) // width
        expected = Counter()
        for phase, outputs in enumerate((2 * shared, limits["hidden"])):
            pages = (shared if phase else limits["hidden"]) // view["page_k"][phase]
            price = pages * static[1 + phase] + static[3 + phase]
            expected[phase, price] = blocks * (outputs // 64)
        require(Counter((p, cost) for p, cost, _ in view["shared"]) == expected, "C3 static price")
    return raw


def controls(rows: dict, code: str, result: dict) -> None:
    a, b = result["before"], result["after"]
    w, batch, mode = {
        "C1": ("W1", 4, "external"),
        "C2": ("W2", 16, "internal"),
        "C3": ("W5", 128, "internal"),
    }[code]
    require(
        (result["workload"], result["b"]) == (w, batch)
        and tuple(
            a["limits"][k]
            for k in ("hidden", "intermediate", "experts", "top_k", "shared_intermediate")
        )
        == WORKLOADS[w]
        and all(len(ids) == a["limits"]["top_k"] for ids in a["ids"])
        and len(a["page_k"]) == 2
        and all(type(n) is int and n > 0 for n in a["page_k"])
        and len(a["ids"]) == batch
        and a["limits"] == b["limits"]
        and a["page_k"] == b["page_k"]
        and result["stamp"]["uuid"]
        and result["stamp"]["seed"] == 919
        and digest(result["cubin"]),
        code + " measurement identity",
    )
    before = check_image(a, code)
    after = check_image(b, code)
    require(
        hashlib.sha256(before).hexdigest() == rows["defaults"][w + "-" + mode]["runtime.bin"],
        code + " default device image",
    )
    if code == "C1":
        require(
            result["request"] == {"pool": {"preissue": {"depth": 2}}}
            and np.frombuffer(before, "<u4")[9] == 1
            and np.frombuffer(after, "<u4")[9] == 2,
            "C1 applied preissue",
        )
    if code == "C2":
        require(
            result["request"] == {"tables": {"feed": b["table"]["feed"]}}
            and all(
                rows["cases"][key]["update"] == {"runtime": result["request"]}
                for key in ("provider_compile", "provider_runtime")
            ),
            "C2 requested provider",
        )
        require(
            hashlib.sha256(after).hexdigest()
            == rows["cases"]["provider_compile"]["files"]["runtime.bin"],
            "C2 device image",
        )
    # These three controls preserve the output reduction order.
    require(digest(a["output"]) and a["output"] == b["output"], code + " output")


def contracts(path: Path, revision: str, *, layout: bool = False) -> None:
    rows = get(path / "contracts.json.gz", revision)
    expected = {f"W{i}-{m}" for i in range(1, 6) for m in ("internal", "external")}
    require(set(rows["defaults"]) == expected, "entry coverage")
    for hashes in rows["defaults"].values():
        require(
            len(hashes) == 14
            and {"kernel.cu", "runtime.bin", "manifest.json", "schedule.json"} <= hashes.keys()
            and all(digest(value) for value in hashes.values())
            and {int(s[:2]) for s in hashes if s.endswith(".mlir")} == set(range(1, 11)),
            "snapshot coverage",
        )
    if layout or "storage" in rows:
        layout_cases(rows)
    cases = rows["cases"]
    require(set(cases) == CONTRACTS, "43 probe set")
    for name, (stage, reason) in SUFFIX.items():
        suffix_case(rows, name, stage, reason)
    schedule_cases(cases)
    for key in ("runtime.bin", "schedule.json"):
        require(
            cases["provider_compile"]["files"][key] == cases["provider_runtime"]["files"][key],
            "provider roundtrip",
        )
    for code in ("C1", "C2", "C3"):
        result = get(path / (code + ".json.gz"), revision)
        a, b = result["before"], result["after"]
        require(a["inputs"] == b["inputs"] and a["ids"] == b["ids"], code + " changed input")
        owners = [{tuple(r[:7]): r[7] for r in section["routed"]} for section in (a, b)]
        common = owners[0].keys() & owners[1].keys()
        require(
            common
            and sum(owners[0][i] != owners[1][i] for i in common) == result["owner_changes"]
            and len(common) == result["owner_denominator"],
            code + " owners",
        )
        if code == "C1":
            require(
                "missing fragment service 64_3_2_128_1_1_0_1_0_1" in result["rejection"],
                "C1 missing prime",
            )
        if code == "C3":
            require(
                a["shared"]
                and a["shared"] != b["shared"]
                and [(p, owner) for p, _, owner in a["shared"]]
                == [(p, owner) for p, _, owner in b["shared"]]
                and a["table"]["up_source_cost"][-2] == b["table"]["up_source_cost"][-2],
                "C3 static isolation",
            )
        else:
            pricing = rows["services"][code]
            table = pricing["tables"]
            require(table == b["table"] and pricing["predictions"], code + " stale resolved table")
            n = len(table["feed"]) - 1
            prices = [
                v
                for v in pricing["services"]
                if v["variant"] == n and v["phase"] == 0 and v["key"].endswith("_1_0_1")
            ]
            require(
                prices
                and all(int(v["page"] + 0.5) == table["up_source_cost"][2 * n] for v in prices),
                code + " service quote",
            )
            if code == "C2":
                require(
                    "delegate" in a["table"]["feed"] and set(table["feed"]) == {"self"},
                    "C2 provider",
                )
        controls(rows, code, result)


def pair_executors(feeds: dict, chains: dict, delegated: bool) -> None:
    require(set(feeds) == (set(chains) if delegated else set()), "D3 handoff")
    for key, row in feeds.items():
        consumer = chains[key]
        require(
            row["sm"] == consumer["sm"]
            and row["warp"] // 4 != consumer["warp"] // 4
            and row["executors"] == 1
            and consumer["executors"] == 4,
            "D3 physical executor",
        )


def work_key(r: dict) -> tuple:
    return tuple(
        r[k] for k in ("lease", "phase", "expert", "block", "row", "variant", "page", "pages")
    )


def check_work(data: dict, feeds: list, chains: list, done: list, delegated: bool) -> None:
    """A chain implements one unit of a lease. A sum acknowledges one merged Down unit."""
    config = data["schedule"]
    permitted = config["compile"]["combine_groups"]
    requested = config["runtime"]["ablation"]["capability_masks"]
    warps = config["compile"]["kernel"]["threads"] // 32
    masks = data["masks"]
    require(
        len(requested) == warps == 4 * len(permitted)
        and masks
        == [mask if permitted[w // 4] else mask & ~64 for w, mask in enumerate(requested)],
        "D4 permission encoding",
    )
    leases = data["plan"]["leases"]
    expected = {}
    sums = set()
    for lease in leases:
        width = lease["token_rows"]
        code = 128 + width // 64 if width else lease["width"] // 8 + (lease["states"] - 1) * 64
        require(
            lease["blocks"] > 0
            and 0 <= lease["begin"] < lease["end"] <= lease["blocks"] * lease["rows"],
            "D3 lease bounds",
        )
        for unit in range(lease["begin"], lease["end"]):
            row, block = divmod(unit, lease["blocks"])
            key = (
                lease["id"],
                lease["projection"],
                lease["expert"],
                block,
                row,
                code,
                lease["page"],
                lease["stop"] - lease["page"],
            )
            require(key not in expected, "D3 duplicate unit")
            expected[key] = lease["executor"]
            if lease["projection"]:
                sums.add((lease["expert"], block, row))
    for job in (*feeds, *chains, *done):
        warp = job["warp"]
        require(
            0 <= warp < warps
            and masks[warp] & (1 << job["kind"])
            and job["executors"] == (4 if job["kind"] == 5 else 1)
            and 0 < job["t_begin"] <= job["t_end"],
            "D3 executor eligibility",
        )
        # Combine resets the projection in its own trace shard.
        k = work_key(job if job["kind"] != 6 else job | {"phase": 1})
        require(expected.get(k) == job["sm"], "D3 lease executor")
    supplied = {work_key(r): r for r in feeds}
    consumed = {work_key(r): r for r in chains}
    require(
        len(consumed) == len(chains)
        and expected.keys() == consumed.keys()
        and len(supplied) == len(feeds)
        and all(r["delegated"] == int(delegated) for r in chains),
        "D3 unit coverage",
    )
    pair_executors(supplied, consumed, delegated)
    require(
        len(done) == len(sums) and {(r["expert"], r["block"], r["row"]) for r in done} == sums,
        "D4 sum coverage",
    )


def workers(path: Path, revision: str) -> None:
    files = read(path)
    for w in ("W1", "W5"):
        groups = []
        baseline = None
        for arm in ("self", "delegate", "group0", "group1"):
            data = get(path / w / (arm + ".json.gz"), revision, files)
            require(
                data["w"] == w
                and data["arm"] == arm
                and "no capable executor" in data["rejection"],
                "D4 exclusion",
            )
            if baseline is None:
                baseline = data
            require(
                data["inputs"] == baseline["inputs"]
                and data["plan"]["ids"] == baseline["plan"]["ids"],
                "D3 input",
            )
            require(
                data["stamp"]["uuid"]
                and data["stamp"]["uuid"] == baseline["stamp"]["uuid"]
                and data["stamp"]["seed"] == baseline["stamp"]["seed"] == 919
                and (data["b"], data["route"]) == (baseline["b"], baseline["route"]),
                "D3 invocation identity",
            )
            require(digest(data["output"]) and data["output"] == baseline["output"], "D3 output")
            trace = [dict(zip(data["fields"], row, strict=True)) for row in data["trace"]]
            feeds, chains, claimed, done, joined = (
                [r for r in trace if r["kind"] == kind] for kind in (4, 5, 18, 6, 19)
            )
            require(
                chains
                and len(feeds) == sum(r["delegated"] for r in chains)
                and bool(feeds) == (arm == "delegate"),
                "D3 delegation",
            )
            require(
                data["counts"] == dict(chains=len(chains), feeds=len(feeds), combines=len(done)),
                "D3 counts",
            )
            provider = "delegate" if arm == "delegate" else "self"
            require(
                set(data["schedule"]["runtime"]["tables"]["feed"]) == {provider}
                and set(re.findall(r"#warp<supply (\w+)>", "".join(data["stage08"]))) == {provider},
                "D3 binding",
            )
            check_work(data, feeds, chains, done, arm == "delegate")
            require(len(done) == len(joined) == len(claimed) > 0, "D4 trace coverage")
            for a, b, c in zip(claimed, done, joined, strict=True):
                require(
                    all(
                        a[k] == b[k] == c[k]
                        for k in ("sm", "warp", "lease", "expert", "block", "row")
                    )
                    and a["t_end"] <= b["t_end"] <= c["t_begin"],
                    "D4 rejoin",
                )
                require(
                    a["variant"] == data["masks"][a["warp"]]
                    and a["variant"] & 64
                    and a["executors"] == c["executors"] == 4,
                    "D4 permission",
                )
            if arm.startswith("group"):
                group = {
                    i for i, v in enumerate(data["schedule"]["compile"]["combine_groups"]) if v
                }
                require(
                    group == {r["warp"] // 4 for r in done},
                    "D4 executor",
                )
                groups.append(group)
        require(not groups[0] & groups[1], "D4 identical executor")


def fixed(path: Path, revision: str) -> None:
    """Join both typed service tables to the one common frozen-price cubin."""
    files = read(path / "workers")
    controls = read(path / "fixed")
    for w in ("W1", "W5"):
        record = get(path / "fixed" / (w + ".json.gz"), revision, controls)
        artifacts = [
            get(path / "workers" / w / (m + ".json.gz"), revision, files)
            for m in ("self", "delegate")
        ]
        tables = [
            controls[path / "fixed" / (w + "-" + m + ".bin.gz")] for m in ("self", "delegate")
        ]
        require(
            record["images"]
            == [hashlib.sha256(t).hexdigest() for t in tables]
            == [r["files"]["runtime.bin"] for r in artifacts],
            "fixed image",
        )
        require(record["cubin"] == artifacts[0]["files"]["kernel.cubin"], "fixed cubin")
        start = record["start"] * 4
        end = start + 4 * 256
        require(0 < start < end <= len(tables[0]) == len(tables[1]), "feed offset")
        left, right = record["runs"]
        require(
            all(left[k] == right[k] for k in ("output", "inputs", "domain", "leases"))
            and left["output"] == artifacts[0]["output"]
            and left["inputs"] == artifacts[0]["inputs"],
            "frozen work",
        )
        for use, run in enumerate((left, right)):
            table = tables[0][:start] + tables[use][start:end] + tables[0][end:]
            require(
                run["sha"] == hashlib.sha256(table).hexdigest()
                and run["feed"] == np.frombuffer(table[start:end], dtype="<u4").tolist(),
                "fixed provider table",
            )
            jobs = [dict(zip(run["fields"], r, strict=True)) for r in run["events"]]

            def by_key(kind, jobs=jobs):
                selected = [r for r in jobs if r["kind"] == kind]
                indexed = {work_key(r): r for r in selected}
                require(len(selected) == len(indexed), "duplicate fixed task")
                return indexed

            feeds, chains = by_key(4), by_key(5)
            require(
                len(chains) == artifacts[0]["counts"]["chains"]
                and all(
                    r["delegated"] == use == run["feed"][r["variant"]] for r in chains.values()
                ),
                "fixed chain",
            )
            pair_executors(feeds, chains, bool(use))
