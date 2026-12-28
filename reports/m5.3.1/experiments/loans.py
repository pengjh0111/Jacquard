"""Decode the permission and return protocol independently from the worker."""

import numpy as np
from evidence import digest, require


def count(packets: str, limit: int, masks: list, enabled: bool) -> dict:
    records = np.frombuffer(bytes.fromhex(packets), dtype="<u4").reshape(-1, 3)
    require(len(records) > 0 and masks, "empty loan evidence")
    total = dict(
        opportunities=0, eligible=0, claims=0, combine=0, control=0, completed=0, rejoined=0
    )
    current = -1
    state = "idle"
    for warp, code, value in records.tolist():
        require(current <= warp < limit, "loan warp range")
        if current != warp:
            require(state == "idle", "loan crossed warp")
            current = warp
        if code == 120:
            require(state == "idle" and value >> 16 in (4, 6, 7), "loan opening")
            allowed = 1 << 6
            if value >> 16 != 7:
                allowed |= 1 << 7
            permission = value & 65535
            require(
                permission == (allowed & masks[warp % len(masks)] if enabled else 0),
                "loan eligibility",
            )
            state = "request"
            total["opportunities"] += 1
            total["eligible"] += bool(permission)
        elif code == 121:
            require(
                state == "request"
                and (value == 0 or (value in (6, 7) and permission & (1 << value))),
                "unauthorized loan",
            )
            kind = value
            if kind:
                state = "dispatch"
                total["claims"] += 1
                total["combine" if kind == 6 else "control"] += 1
            else:
                state = "return"
        elif code in (96, 97):
            if state == "idle":
                continue
            require(state == "dispatch" and code == 90 + kind, "loan dispatch")
            key = value
            state = "running"
        elif code == 122:
            require(state == "running" and value == key, "loan completion")
            state = "return"
            total["completed"] += 1
        elif code == 123:
            require(state == "return" and value == kind, "loan return")
            state = "idle"
            total["rejoined"] += 1
        else:
            require(False, "unknown loan record")
    require(
        state == "idle"
        and total["opportunities"] > 0
        and total["rejoined"] == total["opportunities"]
        and total["claims"] == total["completed"],
        "unreturned loan",
    )
    return total


def check(item: dict, n: int) -> list:
    run = item["run"]
    image = run["loans"]
    artifact = run["artifact"]
    (kernel,) = artifact["resources"]
    require(
        image["grid"] == kernel["grid"]
        and image["warps"] * 32 == kernel["threads"]
        and image["image"] != artifact["files"]["kernel.cubin"]
        and digest(image["image"]),
        "loan image",
    )
    require(
        len(artifact["resolved"]["runtime"]["ablation"]["capability_masks"]) == image["warps"],
        "loan mask extent",
    )
    require([x["layer"] for x in image["layers"]] == list(range(n)), "loan rotation")
    ablation = artifact["resolved"]["runtime"]["ablation"]
    result = []
    for obs, plan in zip(image["layers"], run["plans"], strict=True):
        require(
            0 < obs["maximum"] <= image["capacity"]
            and digest(obs["digest"])
            and obs["events"] >= len(obs["packets"]) // 24
            and (obs["ids"], obs["output"]) == (plan["ids"], plan["output"]),
            "loan observation",
        )
        if "standalone" in obs or "full_packets" in obs:
            records = np.frombuffer(bytes.fromhex(obs["packets"]), dtype="<u4").reshape(-1, 3)
            tags = records[:, 1]
            require(
                digest(obs["full_packets"])
                and 0 <= obs["standalone"] <= obs["events"] - len(tags)
                and len(tags) > 0
                and tags[0] == 120
                and np.all((tags[1:] >= 120) | (tags[:-1] == 121)),
                "loan dispatch extent",
            )
        result.append(
            count(
                obs["packets"],
                image["warps"] * image["grid"],
                ablation["capability_masks"],
                ablation["borrow"],
            )
        )
    return result


def faults() -> None:
    """Exercise a permitted combine, a refused control loan and a missing return."""
    from evidence import Reject

    def packet(items):
        return np.array([[0, k, v] for k, v in items], dtype="<u4").tobytes().hex()

    one = [(120, 7 << 16 | 64), (121, 6), (96, 13), (122, 13), (123, 6)]
    checked = count(packet(one), 1, [255], True)
    require(
        checked["combine"] == checked["completed"] == checked["rejoined"] == 1, "combine fixture"
    )
    for broken, why in (
        (one[:-1], "unreturned loan"),
        (one[:1] + [(121, 7)], "unauthorized loan"),
        (one[:3] + [(122, 14)], "loan completion"),
        (one[1:], "unauthorized loan"),
        ([], "empty loan evidence"),
    ):
        try:
            count(packet(broken), 1, [255], True)
        except Reject as exc:
            if str(exc) != why:
                raise
        else:
            raise Reject(f"accepted {why}")
