"""Decode the device planner's published queues and check coverage."""

from collections import Counter, defaultdict
from typing import Any

import numpy as np

COMMAND = np.dtype(
    [(n, "u1") for n in ("opcode", "flags", "line", "variant")]
    + [(n, "<u2") for n in ("expert", "block", "row", "page", "pages", "len")]
    + [(n, "<u4") for n in ("offset", "wait", "target", "notify")]
)
FILL = np.dtype([("command", "<u4"), ("ring", "<u2"), ("policy", "<u2")])


def decode(images: np.ndarray, kernel: dict, schedule: dict, streams: dict) -> dict[str, Any]:
    layout = schedule["derived"]
    groups = kernel["groups"]
    rings = groups // kernel["act_group"]
    capacity = layout["capacity"]
    ctas = []
    for rank, image in enumerate(images):

        def region(name, dtype, image=image):
            start, size = layout["smem"][name]
            return image[start : start + size].view(dtype)

        tails = region("tails", "<u4")

        def queues(name, dtype, n, offset, tails=tails, rank=rank):
            data = streams[name].view(dtype).reshape(len(images), n, capacity)[rank]
            if (tails[offset : offset + n] > capacity).any():
                raise ValueError(f"queue overflow at CTA {rank}")
            return [
                [dict(zip(dtype.names, row, strict=True)) for row in entries[:tail].tolist()]
                for entries, tail in zip(data, tails[offset : offset + n], strict=True)
            ]

        prediction = []
        if schedule["runtime"]["partition"]["rule"] == "cost":
            data = region("prediction", "<u4")
            workers = data[4:].reshape(2, 2, -1)
            prediction = [
                {
                    "level": int(data[2 * i]),
                    "total": int(data[2 * i + 1]),
                    "base": base.tolist(),
                    "finish": end.tolist(),
                }
                for i, (base, end) in enumerate(workers)
            ]
        ctas.append(
            {
                "prediction": prediction,
                "commands": queues("commands", COMMAND, groups, 0),
                "weight_fills": queues("weight_fills", FILL, groups, groups),
                "act_fills": queues("act_fills", FILL, rings, 2 * groups),
                "boundaries": region("boundaries", "<i4").reshape(2, -1).tolist(),
                "offsets": region("plan_offsets", "<u4").tolist(),
            }
        )
    return {"ctas": ctas, "kernel": kernel, "schedule": schedule, "pool": []}


def check(plan: dict[str, Any]) -> None:
    """Check the work domain without predicting any worker's partition."""
    kernel = plan["kernel"]
    pair = kernel["act_group"]
    actions = {o["id"]: o["action"] for o in kernel["opcodes"]}
    lines = {entry["id"]: entry for entry in kernel["lines"] if entry["experts"] == "routed"}
    counts = Counter(e for row in plan["ids"] for e in row if e >= 0)
    descending = plan["schedule"]["runtime"]["expert_order"] == "count_desc"
    previous = {}
    width = max(kernel["variants"])
    coverage = defaultdict(list)
    bounds = plan["ctas"][0]["boundaries"]
    if any(b[0] != 0 or sorted(b) != b for b in bounds):
        raise ValueError("nonmonotonic worker boundaries")
    prediction = plan["ctas"][0]["prediction"]
    for line in prediction:
        level, total = line["level"], line["total"]

        def offered(t, base=line["base"]):
            return sum(max(0, t - b) for b in base)

        if offered(level) < total or (level and offered(level - 1) >= total):
            raise ValueError("nonminimal water level")
    offsets = plan["ctas"][0]["offsets"]
    if offsets[0] or any(
        b - a != counts[e] for e, (a, b) in enumerate(zip(offsets, offsets[1:], strict=False))
    ):
        raise ValueError("CSR counts disagree with routing")
    for rank, cta in enumerate(plan["ctas"]):
        if (
            cta["boundaries"] != bounds
            or cta["offsets"] != offsets
            or cta["prediction"] != prediction
        ):
            raise ValueError(f"inconsistent planner metadata at CTA {rank}")
        for wg, commands in enumerate(cta["commands"]):
            if not commands or actions[commands[-1]["opcode"]] != "end":
                raise ValueError(f"unterminated queue at CTA {rank} WG {wg}")
            for name, ring, skip in (
                ("weight_fills", wg, 4),
                ("act_fills", wg // pair, 32),
            ):
                if name == "act_fills" and wg % pair:
                    continue
                actual = [(f["command"], f["ring"]) for f in cta[name][ring]]
                expected = [
                    (i, ring)
                    for i, c in enumerate(commands)
                    if actions[c["opcode"]] in ("step", "end") and not c["flags"] & skip
                ]
                if actual != expected:
                    raise ValueError(f"inconsistent {name} at CTA {rank} WG {wg}")
            for c in commands:
                line = c["line"]
                if line not in lines or actions[c["opcode"]] != "step":
                    continue
                e = c["expert"]
                # Prefix fragments are placed independently of the main interval.
                if not c["flags"] & 4:
                    key = (-counts[e] if descending else 0, e)
                    # Partners traverse the same interval on different rows.
                    stream = line, wg % pair
                    if key < previous.get(stream, key):
                        raise ValueError(f"expert order at CTA {rank} WG {wg}")
                    previous[stream] = key
                start = c["block"] * width
                if (
                    c["offset"] != offsets[e] + start
                    or c["len"] != min(counts[e] - start, width)
                    or not c["pages"]
                ):
                    raise ValueError(f"invalid command {c}")
                coverage[line, e, c["block"], c["row"]].append((c["page"], c["page"] + c["pages"]))
    for line, shape in lines.items():
        for expert, n in counts.items():
            for block in range((n + width - 1) // width):
                for row in range(shape["rows"]):
                    key = line, expert, block, row
                    end = 0
                    for a, b in sorted(coverage.pop(key, ())):
                        if a != end:
                            raise ValueError(f"gap or overlap at {key} page {end}")
                        end = b
                    if end != shape["pages"]:
                        raise ValueError(f"incomplete work at {key} page {end}")
    if coverage:
        raise ValueError(f"extra work at {next(iter(coverage))}")
