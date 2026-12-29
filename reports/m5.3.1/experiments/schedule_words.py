"""Read the complete schema 9 runtime image at the measured invocation."""

import numpy as np
from evidence import require


def check(doc: dict, words: np.ndarray) -> None:
    limits = doc["limits"]
    comp = doc["compile"]
    runtime = doc["runtime"]
    table = runtime["tables"]
    opts = runtime["ablation"]
    n = limits["max_tokens"]
    stride = limits["record_stride"]
    workers = limits["workers"] - comp["controllers"]
    variants = comp["variants"]
    entries = comp["entries"]
    warps = comp["kernel"]["threads"] // 32
    require(
        0 < n <= stride and workers > 0 and warps > 0 and variants and entries, "runtime dimensions"
    )
    start = 12 + warps + 2 * workers
    first = start + n + 1
    stop = first + 6 * (stride + 1) * len(entries)
    control = stop + 4 + 2 * 256
    require(len(words) == control + 8 + n + 1, "runtime image size")

    def section(offset, expected, name):
        require(words[offset : offset + len(expected)].tolist() == expected, "encoded " + name)

    pre = runtime["pool"]["preissue"]
    section(
        0,
        [
            runtime["worker"]["spin"],
            runtime["fragments"]["scan_limit"],
            runtime["debug"]["timeout_ms"],
            table["sigma"],
            runtime["phi"],
            runtime["debug"]["delay_ns"],
            runtime["lease"]["min_per_worker"],
            runtime["worker"]["poll"],
            runtime["prefetch"]["w2_pages"],
            pre["depth"],
            pre["fragments"],
            int(opts["borrow"]),
        ],
        "runtime header",
    )
    masks = opts["capability_masks"]
    load = table["static_load"][: 2 * workers]
    require(len(masks) == warps and len(load) == 2 * workers, "runtime population")
    section(12, masks, "capability masks")
    section(12 + warps, load, "static load")

    def intervals(ranges, field):
        prev = 0
        for entry in ranges:
            end = entry["end"]
            require(prev < end <= n, "runtime range " + field)
            yield (prev + 1 if prev else 0), end + 1, entry
            prev = end
        require(prev == n, "runtime coverage " + field)

    def ranges(offset, rows, field):
        for i, j, r in intervals(rows, field):
            require(np.all(words[offset + i : offset + j] == r[field]), "encoded " + field)

    ranges(start, table["lease_target"], "cost")
    cfg = runtime["control"]
    fields = (
        "alpha",
        "move_limit",
        "horizon",
        "pool_threshold",
        "spin",
        "initial_rate",
        "min_time",
    )
    section(control, [int(opts["migrate"]), *[cfg[k] for k in fields]], "controller")
    ranges(control + 8, cfg["hysteresis"], "ns")

    # The mode and supplier lookups are sparse and use hardware variant codes.
    ids = {}
    gains = [0] * 256
    providers = [0] * 256
    codes = set()
    paired = False
    for i, (v, gain, feed) in enumerate(zip(variants, table["mode"], table["feed"], strict=True)):
        family, width, states = v["family"], v["N"], v["S"]
        ids[family, width, states] = i
        code = {
            "row": width // 8 + 64 * (states - 1),
            "token": 128 + width // 64,
            "share_weight": 160 + width // 8,
            "share_activation": 192 + width // 8,
        }[family]
        require(
            0 <= code < 256 and code not in codes and feed in ("self", "delegate"),
            "runtime variant code",
        )
        codes.add(code)
        paired |= family in ("share_weight", "share_activation")
        gains[code] = gain & 0xFFFFFFFF
        providers[code] = int(feed == "delegate")
    mode = {"auto": 0, "compute": 1, "stream": 2}[opts["mode"]]
    require(not paired or mode == 0, "runtime paired mode")
    section(
        stop,
        [
            1 if paired else mode,
            runtime["mode_lookahead"],
            table["reconf"],
            runtime["mode_hysteresis"],
        ],
        "mode",
    )
    section(stop + 4, gains, "mode gain")
    section(stop + 260, providers, "provider")

    page = table["page_cost"]
    extra = table["up_source_cost"]
    fixed = table["chain_fixed"]
    merge = table["merge_cost"]
    require(
        all(len(v) == 2 * len(variants) for v in (page, extra, fixed, merge)), "runtime price shape"
    )

    def price(r):
        kind = r["kind"]
        width = r["width"]
        states = r["S"]
        token = r.get("token_rows", 0)
        if opts["strategy"] != "auto":
            kind = opts["strategy"]
            states = 2 if kind == "outer" else 1
            if kind in ("resident", "outer"):
                width = r[kind + "_width"]
        code = {"stream": 0, "outer": 1, "resident": 2, "packed": 3}[kind]
        if "sharing" in r:
            code = {"weight": 4, "activation": 5}[r["sharing"]]
        family = "token" if token else "share_weight" if code == 4 else "row"
        size = token or (width // 2 if code == 4 else width)
        up = 2 * ids["share_activation" if code == 5 else family, size, 1 if code == 5 else states]
        down = 2 * ids[family, size, 1] + 1
        a = extra[up] if kind == "packed" else extra[up + 1] if kind == "resident" else page[up]
        return [
            width | (states << 16) | (code << 24),
            a,
            page[down],
            fixed[up] + merge[up],
            fixed[down] + merge[down],
            token,
        ]

    blocks = words[first:stop].reshape(len(entries), stride + 1, 6)
    remaining = iter(table["strategy"])
    for entry, block in zip(entries, blocks, strict=True):
        segment = []
        for spec in remaining:
            segment.append(spec)
            if spec["end"] == n:
                break
        for lo, hi, spec in intervals(segment, "strategy"):
            expected = price(spec)
            end = stride + 1 if hi == n + 1 else hi
            if not lo and limits["shared_intermediate"]:
                width = entry["widths"][-1]
                idx = 2 * ids["row", width, 1]
                require(
                    block[0].tolist()
                    == [width | (1 << 16), page[idx], page[idx + 1], fixed[idx], fixed[idx + 1], 0],
                    "encoded shared price",
                )
                lo = 1
            require(np.all(block[lo:end] == expected), "encoded routed price")
    require(next(remaining, None) is None, "runtime extra strategy range")
