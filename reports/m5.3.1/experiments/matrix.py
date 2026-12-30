"""Frozen experiment keys. Never derive the expected populations from the results."""

import itertools

ROUTES = ("natural", "uniform", "zipf:1.2", "hot:8")
SIZES = (1, 2, 3, 4, 8, 16, 24, 32, 64, 128, 200, 256, 512, 700, 1024)
WORKLOADS = {
    "W1": (2048, 768, 128, 8, 0),
    "W2": (4096, 1536, 128, 8, 0),
    "W3": (2048, 1024, 64, 8, 0),
    "W4": (4096, 14336, 8, 2, 0),
    "W5": (2048, 1408, 64, 6, 2816),
}
RELEASE = tuple(itertools.product(WORKLOADS, ROUTES, SIZES))
SMOKE = (
    ("W1", "natural", 1),
    ("W1", "natural", 16),
    ("W1", "natural", 64),
    ("W4", "natural", 1024),
    ("W4", "hot:8", 1024),
    ("W5", "natural", 1024),
)
MECHANISMS = tuple(
    key
    for key in RELEASE
    if (key[0] in ("W1", "W5") and key[2] in (1, 4, 16, 64, 256, 1024))
    or (key[0] in ("W2", "W3", "W4") and key[1] in ("natural", "hot:8") and key[2] in (1, 64, 1024))
    or key == ("W1", "natural", 32)
) + tuple(("W1", "natural", b) for b in (30, 31, 46, 47))
BRIDGES = tuple((w, "captured", b) for w, r, b in MECHANISMS if r == "natural")
# Complete strata of the pre-lifetime-fix experiment only.
PARTIAL_REGRESSION = ("W1", "W2", "W3", "W5")
TAIL = tuple(key for key in RELEASE if key[2] >= 256)
SUITES = dict(smoke=SMOKE, mechanisms=MECHANISMS + BRIDGES, regression=RELEASE, holdout=RELEASE)
R53 = "4b6cd998b714e8811beabb1af2ebc9f89146fbad"
R52 = "7043f769e26fe49626d0b33e9bd4ccf0764aa5ac"
GROUPS = {
    "release": ("jq-r53", "jq-default", "sglang-triton"),
    "construction": ("jq-f0", "jq-f1"),
    "selection": ("jq-f1", "jq-f2"),
    "bounded-construction": ("jq-f0", "jq-f1"),
    "bounded-selection": ("jq-f1", "jq-f2"),
    "migration": ("jq-f2", "jq-migrate"),
}


EXPERIMENTS = {
    **GROUPS,
    "native": ("jq-r52", "jq-r53", "jq-default"),
    "borrowing": ("jq-f2", "jq-borrow"),
    "scanning": ("jq-f2", "jq-scan"),
    "modes": ("jq-f2", "jq-mode"),
    "direct-reserve": ("jq-protect-direct", "jq-f1"),
    "queue-reserve": ("jq-protect-queue", "jq-f2"),
    "joint": ("jq-f1", "jq-joint"),
}


def patch(method: str) -> dict | None:
    if method not in (
        "jq-f0",
        "jq-f1",
        "jq-f2",
        "jq-migrate",
        "jq-protect-direct",
        "jq-protect-queue",
        "jq-borrow",
        "jq-scan",
        "jq-mode",
        "jq-joint",
    ):
        return None
    dispatch = "direct" if method in ("jq-f1", "jq-f0", "jq-protect-direct") else "queue"
    return dict(
        compile=dict(dispatch=dispatch),
        runtime=dict(
            phi=0,
            fragments=dict(scan_limit=2 if method in ("jq-scan", "jq-joint") else 1),
            ablation=dict(
                migrate=method in ("jq-migrate", "jq-joint"),
                borrow=method in ("jq-borrow", "jq-joint"),
                mode="auto" if method in ("jq-mode", "jq-joint") else "compute",
            ),
        ),
    )


# Diagnostic ceilings cannot be used in release rows.
REGISTER_CAP = 200
# Additional interventions are separate from both the original six points
# and the release. Every ceiling applies to the complete starting set.
CEILINGS = {"ceiling160": 160, "ceiling192": 192}
SUITES.update({suite: SMOKE for suite in CEILINGS})
ATTRIBUTION = ("smoke", "mechanisms", *CEILINGS)


def groups_for(suite: str, key: tuple) -> tuple:
    if suite in CEILINGS:
        return ("construction", "selection")
    if suite == "smoke":
        return ("release", "construction", "selection", "bounded-construction", "bounded-selection")
    if suite == "mechanisms":
        return ("release", "construction", "selection")
    if suite == "regression" and key in TAIL:
        return ("release", "selection", "migration")
    return ("release",)
