"""Freeze routed work on the same SM. Each frame gets alternating units in issue order."""

import gzip
import json
import os
import subprocess
from pathlib import Path

import torch
from jqbench import env

root = Path(os.environ["JQ_DIAG"])


def freeze(plan, kernel):
    layer = plan["layer"]
    e, h, n = (layer[k] for k in ("experts", "hidden", "intermediate"))
    assert plan["page_k"] == [64, 64] and kernel["grid"] == plan["workers"] + 1
    counts = [0] * e
    for route in plan["ids"]:
        for index in route:
            counts[index] += 1
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    streams = [[] for _ in range(plan["workers"] * 2)]
    slots = {}
    partial = pages = total = payload = excluded = 0
    for lease in sorted(plan["leases"], key=lambda lease: (lease["issue_ns"], lease["id"])):
        expert = lease["expert"]
        if expert == e:
            excluded += lease["end"] - lease["begin"]
            continue
        assert lease["width"] == 64 and lease["token_rows"] == 128
        assert lease["first_parts"] == lease["last_parts"]
        p = lease["projection"]
        part = lease["part"]
        parts = lease["first_parts"]
        page = lease["page"]
        length = lease["stop"] - page
        assert page + length <= (n if p else h) // 64
        for unit in range(lease["begin"], lease["end"]):
            row, block = divmod(unit, lease["blocks"])
            start = offsets[expert] + 64 * block
            live = min(64, offsets[expert + 1] - start)
            if unit == lease["begin"]:
                assert (start, live) == (lease["offset"], lease["count"])
            key = (p, expert, unit)
            if key not in slots:
                slots[key] = (len(slots), partial, [])
                if parts > 1:
                    partial += 128 * live * parts
            event, pos, seen = slots[key]
            seen.append((page, lease["stop"]))
            wg = 2 * lease["executor"]
            wg += int(len(streams[wg]) > len(streams[wg + 1]))
            streams[wg].append(
                (
                    p,
                    (expert * lease["rows"] + row) * 128,
                    row,
                    page,
                    length,
                    live,
                    start,
                    part,
                    parts,
                    event,
                    pos,
                )
            )
            total += 1
            pages += length
            payload += length * (128 + live) * 64 * 2
    for (p, _, _), (_, _, ranges) in slots.items():
        end = 0
        for a, b in sorted(ranges):
            assert a == end and a < b
            end = b
        assert end * 64 == (n if p else h)
    bounds = [0]
    for s in streams:
        bounds.append(bounds[-1] + len(s))
    header = [
        plan["workers"],
        kernel["threads"],
        kernel["smem_bytes"],
        e,
        h,
        n,
        offsets[-1],
        total,
        partial,
    ]
    return dict(
        header=header,
        bounds=bounds,
        jobs=[v for s in streams for v in s],
        pages=pages,
        bytes=payload,
        excluded=excluded,
    )


def trial(w, route, b):
    with gzip.open(root / "data" / f"{w}-{route}-{b}.gz") as f:
        plan = json.load(f)
    mode = "internal" if route == "natural" else "external"
    kernel = json.loads((root / "art" / w / mode / "L0/prod/manifest.json").read_text())["kernels"][
        0
    ]
    work = freeze(plan, kernel)
    payload = "".join(
        " ".join(map(str, row)) + "\n" for row in (work["header"], work["bounds"], *work["jobs"])
    )
    raw = subprocess.check_output([root / "stages"], input=payload, timeout=120, text=True)
    samples = list(map(json.loads, raw.splitlines()))
    assert [v["stage"] for v in samples] == [0, 1, 2, 2, 1, 0]
    print(w, b, [sum(x["us"]) / 50 for x in samples])
    return dict(stamp=stamp, w=w, route=route, b=b, **work, samples=samples)


env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
with gzip.open(root / "stages.jsonl.gz", "wt") as f:
    for w, r in (("W1", "natural"), ("W5", "natural"), ("W4", "hot:8")):
        for b in (1, 64, 1024):
            print(json.dumps(trial(w, r, b), separators=(",", ":")), file=f, flush=True)
