"""Join compiler phase masks to physical hits, graph admission and bidirectional measurements."""

import base64
import hashlib
import lzma
import zlib
from pathlib import Path
from statistics import median

from archive import strict
from causality import analyze_arm
from evidence import digest, numeric, require

ARMS = ("jq-f1", "jq-f0", "jq-f2")


def prices(meta: dict, arm: str, n: int) -> tuple:
    normal, detailed = meta["artifacts"]
    artifact = normal["record"]
    require(
        artifact["runtime"] == detailed["record"]["runtime"]
        and artifact["resolved"] == detailed["record"]["resolved"],
        "diagnostic changed schedule",
    )
    plan = artifact["resolved"]
    raw = zlib.decompress(base64.b64decode(artifact["runtime"], validate=True))
    require(hashlib.sha256(raw).hexdigest() == artifact["files"]["runtime.bin"], "device words")
    dispatch = "queue" if arm == "jq-f2" else "direct"
    runtime = plan["runtime"]
    require(
        plan["schema"] == 9
        and plan["compile"]["dispatch"] == dispatch
        and runtime["phi"] == 0
        and runtime["fragments"]["scan_limit"] == 1
        and not runtime["ablation"]["migrate"]
        and not runtime["ablation"]["borrow"]
        and runtime["ablation"]["mode"] == "compute",
        "dispatch policy",
    )
    first, rest = runtime["tables"]["strategy"]
    require(
        first["end"] == 1
        and first["width"] == 8
        and first["S"] == 1
        and first["kind"] == "packed"
        and not first.get("token_rows")
        and rest["end"] == plan["limits"]["max_tokens"]
        and rest["token_rows"] == 128
        and rest["kind"] == "packed",
        "single-row policy",
    )
    if arm == "jq-f0":
        descriptor = meta["descriptor"]
        require(
            descriptor["layers"] == n
            and digest(descriptor["blob"])
            and len(meta["preparation"]["records"]) == 2 * n,
            "read-only descriptors",
        )
    else:
        require("descriptor" not in meta, "unexpected replay")
    (kernel,) = artifact["resources"]
    node = dict(
        type=0,
        name=kernel["name"],
        grid=[kernel["grid"], 1, 1],
        block=[kernel["threads"], 1, 1],
        dynamic=kernel["smem_bytes"],
    )
    require(meta["nodes"] == [[node]] * (2 * n), "ordinary kernel count or identity")
    require(
        all(
            a["physical"]["active"] > 0
            and digest(a["physical"]["sass"])
            and a["physical"]["registers"] == a["record"]["resources"][0]["resources"]["registers"]
            for a in (normal, detailed)
        ),
        "physical resources",
    )
    return plan, raw


def pairs(attempts: list, n: int, *, masks: int = 4) -> dict:
    require(1 <= len(attempts) <= 2, "paired attempts")
    retry = True
    for i, rows in enumerate(attempts):
        require(
            retry and [a["mask"] for a in rows] == [*range(masks), *reversed(range(masks))],
            "order or excess retry",
        )
        for row in rows:
            require(
                len(row["events_ms"]) == 50
                and row["calls"] == 2 * n
                and row["warmup"] == 5
                and row["before"]
                and row["after"],
                "replay calls",
            )
            for raw, us in zip(row["events_ms"], row["samples_us"], strict=True):
                require(raw > 0, "nonpositive event")
                numeric(us, raw * 1000 / (2 * n), "replay denominator")
        sums = {}
        for a, b in zip(rows[:masks], reversed(rows[masks:]), strict=True):
            x, y = a["samples_us"], b["samples_us"]
            sums[a["mask"]] = dict(us=median(x + y), drift=abs(median(y) / median(x) - 1) > 0.03)
        retry = any(row["drift"] for row in sums.values())
        require(not retry or i == 1 or len(attempts) == 2, "missing drift retry")
    return sums


def verify(root: Path, *, pilot_arm: str | None = None) -> dict:
    bundle = None
    if root.is_file():
        from single_row.index import check

        bundle = strict(lzma.decompress(root.read_bytes()))
        require(set(bundle) == set(ARMS) and not pilot_arm, "packet arm set")
        require(all(len(x["blocks"]) == 4 for x in bundle.values()), "packet phase coverage")
    baseline = inputs = stamp = None
    outputs = {}
    result = {}
    for arm in (pilot_arm,) if pilot_arm else ARMS:
        require(arm in ARMS, "single-row arm")
        data = (
            bundle[arm]["data"]
            if bundle is not None
            else strict((root / f"{arm}.json").read_bytes())
        )
        stamp = stamp or data["stamp"]
        w, route, b = stamp["key"]
        require(
            w in ("W1", "W4", "W5")
            and (route, b) in (("natural", 1), ("mixed", 2))
            and data["stamp"] == stamp
            and stamp["pilot"] == (pilot_arm is not None),
            "single-row origin",
        )
        frozen = None
        binaries = set()
        observations = []
        for mask in range(4):
            folder = root / str(mask) / arm
            if bundle is None:
                meta = strict((folder / "observation.json").read_bytes())
                checked = analyze_arm(folder, pilot=bool(pilot_arm))
            else:
                meta, checked = check(bundle[arm]["blocks"][mask], arm)
            require(checked["stamp"] == dict(stamp, probe=mask), "arm or mask mismatch")
            layers = checked["layers"]
            n = len(layers)
            policy = prices(meta, arm, n)
            frozen = frozen or policy
            require(policy == frozen, "pricing or schedule changed with projection")
            binaries.add(meta["artifacts"][0]["record"]["files"]["kernel.cubin"])
            work = [(x["domain"], x["order"]) for x in layers]
            baseline = baseline or work
            require(baseline == work, "single-row placement or local order")
            identity = meta["identity"]
            key = (
                identity["inputs"],
                identity["weights"],
                [(e["index"], e["ids"], e["weights"], e["reference"]) for e in meta["errors"]],
            )
            inputs = inputs or key
            require(inputs == key, "single-row input or routing changed")
            require(
                outputs.setdefault(mask, checked["identity"]) == checked["identity"],
                "dispatch changed outputs",
            )
            for layer in layers:
                require(
                    min(layer["single"]) > 0
                    and all((v > 0) == (route == "mixed") for v in layer["other"]),
                    "missing active expert classes",
                )
                require(
                    layer["dot"]
                    == [v if mask & (1 << p) else 0 for p, v in enumerate(layer["single"])],
                    "missing projection hits",
                )
            observations.append(
                dict(
                    executions=[sum(row["dot"][p] for row in layers) for p in range(2)],
                    ordinary=meta["artifacts"][0]["physical"]["registers"],
                    max_normalized=max(e["metrics"]["normalized"] for e in meta["errors"]),
                )
            )
        require(len(binaries) == 4, "unchanged projection code")
        timings = pairs(data["attempts"], n)
        result[arm] = [dict(r, **timings[i]) for i, r in enumerate(observations)]
    return dict(stamp=stamp, arms=result)
