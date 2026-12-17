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
    pool = {}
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

        claimed = [[] for _ in range(groups)]
        if "pool" in layout["smem"]:
            meta = region("pool", "<u4")
            e = len(region("plan_offsets", "<u4")) - 1
            active, u, v = map(int, meta[:3])
            description = {
                "up": u,
                "down": v,
                "experts": meta[3 : 3 + active].tolist(),
                "blocks": meta[3 + e : 3 + e + active].tolist(),
            }
            if rank and pool != description:
                raise ValueError("inconsistent claim pool")
            pool = description
            tickets = streams["tickets"].view("<u4").reshape(len(images), groups, capacity)[rank]
            rows = streams["commands"].view(COMMAND).reshape(len(images), groups, capacity)[rank]
            for wg in range(groups):
                stop = int(meta[3 + 2 * e + wg])
                for j in range(int(tails[wg]), stop):
                    entry = dict(zip(COMMAND.names, rows[wg, j].tolist(), strict=True))
                    claimed[wg].append({**entry, "ticket": int(tickets[wg, j])})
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
                if i == 0 or schedule["runtime"]["order"] == "phase"
            ]
        ctas.append(
            {
                "prediction": prediction,
                "claimed": claimed,
                "commands": queues("commands", COMMAND, groups, 0),
                "weight_fills": queues("weight_fills", FILL, groups, groups),
                "act_fills": queues("act_fills", FILL, rings, 2 * groups),
                "boundaries": region("boundaries", "<i4").reshape(2, -1).tolist(),
                "offsets": region("plan_offsets", "<u4").tolist(),
            }
        )
    return {"ctas": ctas, "kernel": kernel, "schedule": schedule, "pool": pool}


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
            if not commands or actions[commands[-1]["opcode"]] != (
                "claim" if plan["pool"] else "end"
            ):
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
            for c in commands + cta["claimed"][wg]:
                line = c["line"]
                if line not in lines or actions[c["opcode"]] != "step":
                    continue
                e = c["expert"]
                # Prefix fragments are placed independently of the main interval.
                if "ticket" in c:
                    if c["page"] or c["pages"] != lines[line]["pages"]:
                        raise ValueError("partial row in claim pool")
                elif not c["flags"] & 4:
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
    _progress(plan, counts)


def _progress(plan: dict[str, Any], counts: Counter) -> None:
    """Explore event and bounded FIFO dependencies of the exported streams."""
    import heapq
    import random

    kernel = plan["kernel"]
    runtime = plan["schedule"]["runtime"]
    merged = runtime["order"] == "merged"
    temporal = runtime["traversal"] == "temporal"
    pair = kernel["act_group"]
    actions = {o["id"]: o["action"] for o in kernel["opcodes"]}
    lines = {o["id"]: o for o in kernel["lines"]}
    keys, successors, indegree = [], [], []
    notifications = defaultdict(list)
    waits = []
    pieces = defaultdict(list)
    none = (1 << 32) - 1

    def node(key):
        keys.append(key)
        successors.append([])
        indegree.append(0)
        return len(keys) - 1

    def edge(a, b):
        successors[a].append(b)
        indegree[b] += 1

    def command_key(c):
        action = actions[c["opcode"]]
        if action == "select":
            return (0, 1, c["offset"])
        shape = lines[c["line"]]
        if shape["finish"] == "logits":
            return (0, 0, c["expert"], c["row"], c["block"], c["offset"])
        if shape["experts"] != "routed":
            return (1, c["line"], c["row"], c["block"], c["page"])
        e = c["expert"]
        rank = (-counts[e] if runtime["expert_order"] == "count_desc" else 0, e)
        line = int(shape["finish"] == "weighted_slot")
        order = (*rank, line) if merged else (line, *rank)
        traversal = (c["row"], c["block"]) if temporal else (c["block"], c["row"])
        return (2, *order, *traversal, c["page"])

    tickets = {}
    issues = {}
    ahead = runtime["claims"]["lookahead"]
    locations = {}
    for rank, cta in enumerate(plan["ctas"]):
        queues = []
        for group, stream in enumerate(cta["commands"]):
            previous = None
            active = []
            published = []
            static_end = None
            for c in stream + cta["claimed"][group]:
                action = actions[c["opcode"]]
                if action not in ("step", "router", "select"):
                    continue
                key = command_key(c)
                if key[0] == 2 and plan["pool"]:
                    pool = plan["pool"]
                    index = pool["experts"].index(c["expert"])
                    cutoff = pool["down" if lines[c["line"]]["finish"] == "weighted_slot" else "up"]
                    if (index >= cutoff) != ("ticket" in c):
                        raise ValueError("pool ownership mismatch")
                if "ticket" in c:
                    if c["ticket"] in tickets:
                        raise ValueError("duplicate claim ticket")
                    tickets[c["ticket"]] = key
                if previous is not None and "ticket" not in c and keys[previous] >= key:
                    raise ValueError(f"out-of-order command {key} after {keys[previous]}")
                start = node(key)
                if previous is not None:
                    edge(previous, start)
                done = node(key)
                edge(start, done)
                previous = done
                if "ticket" in c:
                    ticket = c["ticket"]
                    if published and ticket <= published[-1][0]:
                        raise ValueError("worker consumed tickets out of order")
                    issue = issues[ticket] = node(key)
                    # First issue follows static completion. With lookahead,
                    # the next row is published before starting its predecessor.
                    predecessor = static_end
                    if len(published) > ahead:
                        predecessor = published[-1 - ahead][2]
                    if predecessor is not None:
                        edge(predecessor, issue)
                    if ahead and published:
                        edge(issue, published[-1][1])
                    edge(issue, start)
                    published.append((ticket, start, done))
                else:
                    static_end = done
                if c["notify"] != none:
                    notifications[c["notify"]].append(done)
                if c["wait"] != none:
                    waits.append((c, start))
                active.append((c, start, done))
                if key[0] == 2:
                    locations[start] = (rank, group, c)
                    pieces[key[:-1]].append((c["page"], start, done))
            queues.append(active)
        # Chunk consecutive pages of a command. A producer can fill the next
        # page once the oldest consumer of that ring position has released.
        for activation in (False, True):
            depth = kernel["act_depth" if activation else "depth"]
            for wg, items in enumerate(queues):
                if activation and wg % pair:
                    continue
                pending = []
                prior = None
                paired = activation and pair > 1
                partner = (
                    iter(p for p in queues[wg + 1] if actions[p[0]["opcode"]] == "step")
                    if paired
                    else None
                )
                for c, start, _ in items:
                    if actions[c["opcode"]] != "step":
                        continue
                    peer = next(partner) if paired else None
                    if c["flags"] & (32 if activation else 4):
                        continue
                    fill = node(keys[start])
                    if "ticket" in c:
                        edge(issues[c["ticket"]], fill)
                    if prior is not None:
                        edge(prior, fill)
                    prior = fill
                    if activation and c["wait"] != none:
                        waits.append((c, fill))
                    users = [start]
                    if peer:
                        users.append(peer[1])
                    for user in users:
                        edge(fill, user)
                    occupied = min(depth, c["pages"])
                    for released in pending[: max(0, len(pending) + occupied - depth)]:
                        for user in released:
                            edge(user, fill)
                    pending = (pending + [users] * occupied)[-depth:]

    if plan["pool"]:
        if plan["pool"]["down"] > plan["pool"]["up"]:
            raise ValueError("static dependency on pooled work")
        if sorted(tickets) != list(range(len(tickets))) or [
            tickets[i] for i in range(len(tickets))
        ] != sorted(tickets.values()):
            raise ValueError("claim tickets out of key order")
        for i in range(1, len(issues)):
            edge(issues[i - 1], issues[i])
    for c, wait in waits:
        sources = notifications[c["wait"]]
        if len(sources) != c["target"]:
            raise ValueError(f"event count mismatch for {c}")
        for src in sources:
            if keys[src] >= keys[wait]:
                raise ValueError("event waits for a later command")
            edge(src, wait)
    occupied = set()
    for fragments in pieces.values():
        if len(fragments) < 2:
            continue
        fragments.sort()
        _, owner, finish = fragments[-1]
        # A sender owns a one-use slot. Consumption depends on publication
        # and follows page order, with no reverse edge to the sender.
        previous = owner
        dst, group, _ = locations[owner]
        remote = False
        for _, source, _done in reversed(fragments[:-1]):
            src, wg, cmd = locations[source]
            if not kernel["receive_slots"] or cmd["flags"] & 4:
                continue
            if src == dst:
                slot = wg
            elif not remote:
                remote = True
                if (
                    src // kernel["cluster"] != dst // kernel["cluster"]
                    or cmd["variant"] * 8 * kernel["states"] * 64 * 4
                    > runtime["cuts"]["push_max_bytes"]
                ):
                    continue
                slot = kernel["groups"] - pair + group % pair
            else:
                continue
            address = (dst, cmd["line"], slot)
            if address in occupied:
                raise ValueError("partial receive slot has two writers")
            occupied.add(address)
        for _, source, done in fragments[:-1]:
            if keys[source] >= keys[owner]:
                raise ValueError("partial source follows owner")
            receive = node(keys[owner])
            edge(previous, receive)
            edge(done, receive)
            previous = receive
        edge(previous, finish)

    for seed in (0, 1, None):
        rng = random.Random(seed)
        remaining = indegree.copy()
        ready = []

        def enqueue(i, seed=seed, rng=rng, ready=ready):
            priority = tuple(-v for v in keys[i]) if seed is None else rng.random()
            heapq.heappush(ready, (priority, i))

        for i, n in enumerate(remaining):
            if not n:
                enqueue(i)
        complete = 0
        while ready:
            _, i = heapq.heappop(ready)
            complete += 1
            for j in successors[i]:
                remaining[j] -= 1
                if not remaining[j]:
                    enqueue(j)
        if complete != len(keys):
            raise ValueError(f"blocked plan with seed {seed}")
