"""Archive complete paired observations, including physical control and supply traces."""

import argparse
import copy
import itertools
import lzma
from pathlib import Path

from archive import serial, strict, write_once
from columns import decode, encode
from evidence import Reject, require
from pairing.check import KINDS, SIZES, point, sha


def population(pilot: bool) -> dict:
    return {
        f"{f}-{b}-{s}.json": (f, b, s)
        for f, b, s in itertools.product((1, 2), (7, 65) if pilot else SIZES, KINDS)
    }


def transform(record: dict, operation) -> None:
    for arm in record["arms"].values():
        for layer in arm["layers"]:
            for key in ("leases", "packets"):
                layer[key] = operation(layer[key])


def faults(doc: dict, revision: str, pilot: bool) -> None:
    for message in (
        "pair request",
        "pair physical executor",
        "pair lease price",
        "pair missing execution",
        "pair lease target",
        "placement call count",
    ):
        bad = copy.deepcopy(doc)
        arm = bad["arms"]["pair"]
        layer = arm["layers"][0]
        if message == "pair request":
            arm["resolved"]["tables"]["lease_target"][0]["cost"] += 1
        elif message == "pair physical executor":
            layer["packets"][0][-2] = 4
        elif message == "pair lease price":
            layer["leases"][0][-1] += 1
        elif message == "pair missing execution":
            layer["packets"].pop()
        elif message == "pair lease target":
            import base64
            import zlib

            words = bytearray(zlib.decompress(base64.b64decode(arm["words"])))
            words[12] ^= 1
            arm["words"] = base64.b64encode(zlib.compress(words)).decode()
            arm["digest"] = sha(words)
        else:
            bad["attempts"][0][0]["events_ms"].pop()
        try:
            point(bad, revision, pilot=pilot)
        except Reject as exc:
            require(str(exc) == message, "pair rejection site " + str(exc))
        else:
            raise Reject("accepted invalid " + message)


def verify(data: bytes, revision: str, *, pilot: bool = False) -> list:
    rows = strict(lzma.decompress(data))
    expected = population(pilot)
    require(rows.keys() == expected.keys(), "pair population")
    stamp = None
    templates = {}
    results = []
    cases = {}
    for name, (frames, b, share) in expected.items():
        item = rows[name]
        doc = item["record"]
        transform(doc, decode)
        require(sha(serial(doc)) == item["sha256"], "pair payload")
        require((doc["frames"], doc["key"][2], doc["share"]) == (frames, b, share), "pair key")
        if stamp is None:
            stamp = doc["stamp"]
        require(stamp == doc["stamp"], "mixed pair session")
        for key in ("artifact", "trace_artifact", "physical"):
            require(templates.setdefault((frames, key), doc[key]) == doc[key], "stale pair image")
        info = doc["arms"]["single"]["identity"]
        require(cases.setdefault(b, info) == info, "pair inputs across images")
        results.append(point(doc, revision, pilot=pilot))
        if len(results) == 1:
            faults(doc, revision, pilot)
    return results


def pack(lab: Path, revision: str, *, pilot: bool = False) -> bytes:
    rows = {}
    names = population(pilot)
    require({p.name for p in lab.glob("*.json")} == names.keys(), "missing or extra pair records")
    for name in names:
        raw = (lab / name).read_bytes()
        record = strict(raw)
        point(record, revision, pilot=pilot)
        transform(record, encode)
        rows[name] = dict(sha256=sha(raw), record=record)
    data = lzma.compress(serial(rows))
    require(len(data) <= 5_000_000, "pair archive size")
    verify(data, revision, pilot=pilot)
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    write_once(args.out, pack(args.lab, args.revision))


if __name__ == "__main__":
    main()
