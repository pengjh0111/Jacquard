"""Check the exact compiler domain, encoded services and worker triplets."""

import base64
import gzip
import re
import zlib
from pathlib import Path

import numpy as np
from archive import strict
from bundle import read
from evidence import digest, require

CONTRACTS = frozenset(
    """
drop_hidden drop_slots drop_slot_domain wrong_map wrong_input slot_domain x_type hidden_type
wrong_ids wrong_reduction missing_line wrong_weight_layout bad_stride bad_after split_pointer
mode_eligibility bad_barrier bad_phase warp_dtype missing_feed_opcode missing_chain_opcode
wrong_dispatch wrong_bands feed_pointer old update_old unknown update_unknown migrate
update_migrate invalid_override update_invalid_override missing_prime update_missing_prime
zero_packed update_zero_packed provider_compile provider_runtime drop_shared_rows
drop_valid_tokens drop_router_units select_k omit_shared
""".split()
)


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


def layout_cases(rows: dict) -> None:
    require(set(rows["storage"]) == set(STORAGE_DIAGNOSTICS), "layout probe population")
    for name, diagnostic in STORAGE_DIAGNOSTICS.items():
        item = rows["storage"][name]
        stamps = rows["defaults"][item["entry"]]
        previous = [
            value
            for key, value in stamps.items()
            if key.startswith("10-") and key.endswith(".mlir")
        ]
        require(
            item["stage"] == 10
            and previous == [item["base"]]
            and digest(item["mutation"])
            and item["mutation"] != item["base"]
            and item["new"] != item["old"]
            and item["exit"] == 1
            and diagnostic in item["observed"],
            "layout probe " + name,
        )


def contracts(path: Path, revision: str, *, layout: bool = False) -> None:
    rows = get(path / "contracts.json.gz", revision)
    expected = {f"W{i}-{m}" for i in range(1, 6) for m in ("internal", "external")}
    require(set(rows["defaults"]) == expected, "entry coverage")
    for hashes in rows["defaults"].values():
        require(
            {int(s[:2]) for s in hashes if s.endswith(".mlir")} == set(range(1, 11)),
            "snapshot coverage",
        )
    if layout or "storage" in rows:
        layout_cases(rows)
    cases = rows["cases"]
    require(set(cases) == CONTRACTS, "43 probe set")
    for name, case in cases.items():
        if name.startswith("provider_"):
            require(case["exit"] == 0 and not case["observed"], "provider resolution")
        else:
            require(
                case["expected"]
                and case["expected"] in case["observed"]
                and case.get("exit", 1) == 1,
                "probe diagnostic " + name,
            )
            if "stage" in case:
                require(
                    case["old"] != case["new"] and case["base"] != case["mutation"], "empty edit"
                )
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
        for view in (a, b):
            words = np.frombuffer(
                zlib.decompress(base64.b64decode(view["words"], validate=True)), dtype="<u4"
            )
            # Every C control uses a single packed token-major rule. Bind
            # the observed word to the corresponding service in that rule.
            strategy = view["table"]["strategy"]
            require(
                len(strategy) == 1 and strategy[0]["kind"] == "packed", "service control domain"
            )
            desc = strategy[0]
            interval = len(words) - desc["end"] - 9 - 2 * 256 - 4
            require(
                interval > 6
                and words[interval - 1] == desc["token_rows"]
                and words[interval - 5] == view["table"]["up_source_cost"][-2]
                and words[interval - 4] == view["table"]["page_cost"][-1],
                "encoded token service",
            )
            if code == "C3":
                first = interval - (desc["end"] + 1) * 6
                for phase, price, _ in view["shared"]:
                    require(
                        price
                        == words[first + 1 + phase]
                        * (
                            view["limits"]["shared_intermediate" if phase else "hidden"]
                            // view["page_k"][phase]
                        )
                        + words[first + 3 + phase],
                        "C3 static price",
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
                    a["variant"] == data["masks"][a["warp"]] and a["variant"] & 64, "D4 permission"
                )
            if arm.startswith("group"):
                group = {
                    i for i, v in enumerate(data["schedule"]["compile"]["combine_groups"]) if v
                }
                require(
                    group == {r["warp"] // 4 for r in done}
                    and data["output"] == baseline["output"],
                    "D4 executor",
                )
                groups.append(group)
        require(not groups[0] & groups[1], "D4 identical executor")


def fixed(path: Path, revision: str) -> None:
    """Join both typed service tables to the one common frozen-price cubin."""
    import hashlib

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
                indexed = {
                    tuple(
                        r[k]
                        for k in (
                            "lease",
                            "phase",
                            "expert",
                            "block",
                            "row",
                            "variant",
                            "page",
                            "pages",
                        )
                    ): r
                    for r in selected
                }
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
            require(set(feeds) == (set(chains) if use else set()), "fixed handoff")
            for key, r in feeds.items():
                c = chains[key]
                require(
                    r["sm"] == c["sm"]
                    and r["warp"] // 4 != c["warp"] // 4
                    and r["executors"] == 1
                    and c["executors"] == 4,
                    "fixed executor",
                )
