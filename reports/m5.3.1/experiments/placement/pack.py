"""Retain exact paired events and a compact per-unit witness for each physical run."""

import argparse
import base64
import copy
import hashlib
import lzma
import zlib
from pathlib import Path

from archive import serial, strict, write_once
from evidence import Reject, require
from placement.check import SIZES, check_layers, historical, paired


def point(doc: dict, *, pilot: bool = False) -> dict:
    stamp = doc["partition"]["stamp"]
    require(doc["placement"]["stamp"] == stamp, "placement timing provenance")
    require(
        (pilot or stamp["dirty"] is False)
        and stamp["pilot"] is pilot
        and stamp["seed"] == 919
        and stamp["key"][:2] == ["W1", "natural"]
        and stamp["key"][2] > 0
        and stamp["uuid"]
        and not stamp["gpu"]["other_processes"],
        "placement identity",
    )
    require(len(doc["index"]) == len(doc["observations"]) == 3, "placement arms")
    index = check_layers(Path(), pilot=pilot, compact=doc)
    require(serial(index) == serial(doc["index"]), "placement derived index")
    for policy, row in enumerate(index, 1):
        require(row["stamp"] == stamp | dict(cyclic=policy), "placement timing link")
    n = len(index[0]["layers"])
    timings = {
        name: paired(doc[name], arms, 2 * n)
        for name, arms in (("partition", [1, 2]), ("placement", [2, 3]))
    }
    details = []
    for arm in index:
        layers = arm["layers"]
        fields = {k: sum(x["counts"][k] for x in layers) for k in layers[0]["counts"]}
        details.append(
            dict(
                **fields,
                written=sum(x["partial_payload_bytes"] for x in layers),
                read=sum(x["partial_payload_bytes"] for x in layers),
                peak_pages=[max(x["load_pages"]) for x in layers],
                perturbation=arm["perturbation"],
            )
        )
    return dict(key=stamp["key"], layers=n, arms=details, **timings)


def validate(doc: dict, revision: str) -> list:
    require(doc["history"] == historical(), "placement historical counts")
    runs = doc["runs"]
    sizes = list(SIZES)
    if "defaults" in doc:
        from placement.defaults import verify

        transitions = verify(doc["defaults"], revision)["transitions"]
        sizes = sorted({size for left, right, _ in transitions for size in (left, right)})
        require(sizes, "no edge interventions")
        inputs = {v["b"]: v for v in doc["defaults"]["runs"]}

    require(
        [entry["partition"]["stamp"]["key"][2] for entry in runs] == sizes,
        "placement population",
    )
    first = runs[0]["partition"]["stamp"]
    require(first["commit"] == revision, "stale placement")
    result = []
    for raw in runs:
        stamp = raw["partition"]["stamp"]
        require(stamp == first | dict(key=stamp["key"]), "placement session")
        require(
            [row["images"] for row in raw["index"]] == [x["images"] for x in runs[0]["index"]],
            "placement executable drift",
        )
        if "defaults" in doc:
            ref = inputs[stamp["key"][2]]
            entry = raw["observations"][0]
            require(
                stamp["uuid"] == doc["defaults"]["stamp"]["uuid"]
                and all(
                    entry["identity"][field] == ref["identity"][field]
                    for field in ("inputs", "weights")
                )
                and [r["ids"] for r in entry["errors"]] == [r["ids"] for r in ref["errors"]],
                "default edge identity",
            )
        result.append(point(raw))
    return result


def faults(doc: dict, *, pilot: bool = False) -> None:
    point(doc, pilot=pilot)
    for reason in (
        "placement words",
        "placement locality counts",
        "placement attempt",
        "placement timing provenance",
        "placement call count",
    ):
        bad = copy.deepcopy(doc)
        if reason == "placement words":
            for a in bad["observations"][2]["artifacts"]:
                r = a["record"]
                blob = zlib.decompress(base64.b64decode(r["runtime"]))[:-4] + bytes(4)
                r["runtime"] = base64.b64encode(zlib.compress(blob)).decode()
                r["files"]["runtime.bin"] = hashlib.sha256(blob).hexdigest()
        elif reason == "placement locality counts":
            bad["index"][1]["layers"][0]["counts"]["overlap"] += 1
        elif reason == "placement attempt":
            bad["partition"]["attempts"][0][0]["mask"] = 2
        elif reason == "placement timing provenance":
            bad["placement"]["stamp"]["seed"] += 1
        else:
            bad["partition"]["attempts"][0][0]["events_ms"].pop()
        try:
            point(bad, pilot=pilot)
        except Reject as error:
            require(str(error) == reason, f"placement diagnostic {error} expected {reason}")
        else:
            raise Reject("placement accepted " + reason)


def verify(path: Path, revision: str) -> list:
    doc = strict(lzma.decompress(path.read_bytes()))
    rows = validate(doc, revision)
    faults(doc["runs"][0])
    return rows


def read(folder: Path, *, pilot: bool = False) -> dict:
    doc = {
        name: strict((folder / (name + ".json")).read_bytes())
        for name in ("index", "partition", "placement")
    }
    full = check_layers(folder, pilot=pilot)
    require(serial(full) == serial(doc["index"]), "placement trace reconstruction")
    doc["observations"] = [
        strict((folder / str(k) / "jq-f1" / "observation.json").read_bytes()) for k in (1, 2, 3)
    ]
    point(doc, pilot=pilot)
    return doc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--edges", type=Path)
    args = parser.parse_args()
    sizes = SIZES
    if args.edges:
        from placement.defaults import boundaries

        sizes, default = boundaries(args.edges, args.revision)
    require(not args.out.exists(), "fresh placement archive")
    require(
        {p.parent.name for p in args.lab.glob("*/index.json")} == {str(s) for s in sizes},
        "placement folder population",
    )
    doc = dict(history=historical(), runs=[read(args.lab / str(s)) for s in sizes])
    if args.edges:
        doc["defaults"] = default
    rows = validate(doc, args.revision)
    faults(doc["runs"][0])
    data = lzma.compress(serial(doc))
    require(len(data) <= 5_000_000, "placement archive size")
    write_once(args.out, data)
    print(rows)


if __name__ == "__main__":
    main()
