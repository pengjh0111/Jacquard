"""Bind the two release populations to native repeats and independent interventions."""

import lzma
import tempfile
from pathlib import Path

from archive import check_suite, pack_suite, point_record, serial, write_once
from evidence import Reject, require
from matrix import EXPERIMENTS, RELEASE
from regressions import (
    changes,
    common,
    compare,
    describe,
    dispositions,
    fingerprint,
    join,
    materialize,
)
from release import point_row
from tail_check import read
from tail_matrix import populations

STUDIES = {
    "history-a": ("history", 7301),
    "history-b": ("history", 7301),
    "tails": ("tails", 7301),
    "actions-919": ("actions", 919),
    "actions-7301": ("actions", 7301),
}


def records(root: Path):
    for f in sorted(root.glob("points-*.jsonl.xz")):
        for line in lzma.decompress(f.read_bytes()).splitlines():
            yield point_record(line)


def release_rows(root: Path, name: str, seed: int, revision: str) -> dict:
    require(name in ("regression", "holdout"), "followup release")
    require(check_suite(root, name, RELEASE, seed) == {revision}, "followup revision")
    rows = {}
    for p in records(root):
        row = point_row(p)
        run = p["groups"]["release"]["admission"]["jq-default"]["run"]
        info = run["identity"]
        rows[tuple(p["key"])] = dict(
            key=p["key"],
            time=p["time"],
            uuid=p["uuid"],
            revision=p["commit"],
            seed=p["seed"],
            groups={
                "release": {
                    "jq-default": dict(
                        input=fingerprint([info["inputs"], info["weights"], info["valid"]]),
                        calls=run["calls"],
                    )
                }
            },
            loss=row["last"]["regression"],
            drift=not row["last"]["clean"]["R53/N"],
            ratio=row["last"]["ratios"]["R53/N"],
        )
    return rows


def extra(rows: dict, name: str) -> tuple:
    require(rows.keys() == set(RELEASE), "followup release keys")
    covered = set(populations()["tails"]) if name == "regression" else set()
    return tuple(k for k in RELEASE if rows[k]["loss"] and k not in covered)


def domain(lab: Path, seed: int, revision: str) -> tuple:
    """Only select controls after independent reduction of the entire raw release."""
    name = "regression" if seed == 7301 else "holdout"
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / name
        pack_suite(lab / name, root, name, seed)
        return extra(release_rows(root, name, seed, revision), name)


def native(root: Path, revision: str, drivers: dict, captures: set) -> dict:
    data = join(root, interventions=True, drivers=drivers, captures=captures)
    require(data["revision"] == revision, "stale tail data")
    outcomes = dispositions(data)
    actions = {}
    for path, (suite, seed) in STUDIES.items():
        if suite != "actions":
            continue
        table = read(root / path, suite, seed, drivers=drivers, captures=captures)
        require(table["revision"] == revision, "stale action data")
        actions[path] = describe(table)
    return dict(outcomes=outcomes, actions=actions)


def link(rows: dict, repeats: list, key: tuple) -> dict:
    common([rows[key], *repeats])
    entry = compare(*repeats[:2], None)
    controls = []
    for sample in repeats:
        if "migration" not in sample["groups"]:
            continue
        pairs = {}
        for group, pair in sample["groups"].items():
            if group == "native":
                continue
            a, b = (pair[m] for m in EXPERIMENTS[group])
            require(not any(changes(a, b).values()), "followup plan changed")
            require(
                group != "migration" or a["resources"] == b["resources"],
                "followup migration resources",
            )
            pairs[group] = dict(
                ratio=a["us"] / b["us"],
                drift=a["drift"] or b["drift"],
                matched=a["resources"] == b["resources"],
                transfers=b["counts"]["transfers"],
            )
        controls.append(pairs)
    require(controls, "no followup intervention")
    return dict(
        key=key, release=rows[key], status=entry["paired"]["jq-r53/jq-default"], controls=controls
    )


def reconcile(
    root: Path,
    revision: str,
    fresh: int,
    *,
    lab: Path | None = None,
    drivers: dict | None = None,
    captures: set | None = None,
) -> dict:
    if lab is not None:
        for folder, (suite, seed) in STUDIES.items():
            pack_suite(lab / folder, root / folder, suite, seed)
    if drivers is None:
        drivers = {}
    if captures is None:
        captures = set()
    result = native(root, revision, drivers, captures)

    def collect(folder):
        return {tuple(p["key"]): materialize(p) for p in records(root / folder)}

    for name, seed in (("regression", 7301), ("holdout", fresh)):
        rows = release_rows(root / name, name, seed, revision)
        new = extra(rows, name)
        checks = []
        if name == "regression":
            original = populations()["tails"]
            trials = [
                collect(folder) for folder, (suite, _) in STUDIES.items() if suite != "actions"
            ]
            for key in original:
                checks.append(link(rows, [s[key] for s in trials], key))
        runs = []
        for session in ("a", "b"):
            folder = f"followup-{name}-{session}"
            if not new:
                require(not ((lab or root) / folder).exists(), "unexpected followup")
                continue
            if lab is not None:
                pack_suite(lab / folder, root / folder, "followup", seed, keys=new)
            require(
                check_suite(
                    root / folder, "followup", new, seed, drivers=drivers, captures=captures
                )
                == {revision},
                "stale followup",
            )
            runs.append(collect(folder))
        checks.extend(link(rows, [s[key] for s in runs], key) for key in new)
        require(
            {tuple(r["key"]) for r in checks}.issuperset(k for k in RELEASE if rows[k]["loss"]),
            "unexplored release loss",
        )
        result[name] = dict(seed=seed, additional=new, checked=checks)
    path = root / "regressions.json.xz"
    data = serial(result)
    if lab is not None:
        write_once(path, lzma.compress(data))
    else:
        require(lzma.decompress(path.read_bytes()) == data, "stale regression report")
    return result


def faults() -> None:
    rows = {key: dict(loss=False) for key in RELEASE}
    historical = populations()["history"][0]
    new = next(k for k in RELEASE if k not in populations()["tails"])
    rows[historical]["loss"] = rows[new]["loss"] = True
    require(
        extra(rows, "regression") == (new,) and set(extra(rows, "holdout")) == {new, historical},
        "seed or old population leaked",
    )
    del rows[new]
    try:
        extra(rows, "regression")
    except Reject as exc:
        require(str(exc) == "followup release keys", "wrong domain diagnostic")
    else:
        raise Reject("missing release key admitted")
