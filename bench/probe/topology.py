from itertools import combinations

from probe.driver import DEVICE, read


def topology(device: int = DEVICE) -> dict:
    return read(f"p1_topology_{device}")["device"]


def groups(device: int = DEVICE) -> list[list[int]]:
    # A component of two is evidence of pairing alone, not of a separate GPC.
    return [g for g in topology(device)["gpc"] if len(g) >= 4]


def pairs() -> dict[str, list[tuple[int, int]]]:
    device = topology()
    side = read("p7_l2_map")["device"]["side"]
    group = {s: i for i, g in enumerate(groups()) for s in g}
    classes = {}
    for a, b in combinations(sorted(group), 2):
        kind = "tpc" if device["partners"][a] == b else "gpc" if group[a] == group[b] else "cross"
        category = kind + ("_near" if side[a] == side[b] else "_far")
        classes.setdefault(category, []).append((a, b))
    return classes
