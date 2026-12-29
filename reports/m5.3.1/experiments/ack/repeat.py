"""Join two complete X4 sweeps without counting the repeat as a new input."""

import argparse
import hashlib
import lzma
from pathlib import Path
from statistics import geometric_mean

from ack.pack import EXTENDED, verify
from archive import serial, strict, write_once
from attribution import estimate
from event_codec import decode, encode
from evidence import Reject, require
from matrix import WORKLOADS


def timings(point: dict):
    for kind in ("normal", "wide"):
        yield from point["arms"][kind]["meta"]["timing"]
    for attempt in point["comparisons"]["wide"]["attempts"]:
        yield from attempt


def compress(raw: bytes) -> bytes:
    points = strict(raw)
    records = [dict(timing=t) for p in points for t in timings(p)]
    data = strict(encode(serial(dict(records=records))))
    for item in records:
        item["timing"].clear()
    return serial(dict(points=points, events=data, sha256=hashlib.sha256(raw).hexdigest()))


def expand(line: bytes) -> list:
    doc = strict(line)
    points = doc["points"]
    events = decode(serial(doc["events"]))["records"]
    targets = (t for p in points for t in timings(p))
    for dst, src in zip(targets, events, strict=True):
        require(dst == {}, "ambiguous acknowledgement events")
        dst.update(src["timing"])
    require(hashlib.sha256(serial(points)).hexdigest() == doc["sha256"], "changed sweep")
    return points


def link(a: dict, b: dict) -> None:
    x, y = (p["comparisons"]["wide"]["stamp"] for p in (a, b))
    require(
        x["time"] != y["time"]
        and x["command"] != y["command"]
        and all(x[k] == y[k] for k in ("key", "commit", "seed", "uuid", "torch", "cuda")),
        "repeated or unrelated sweep",
    )
    for name in ("normal", "wide"):
        first, second = (p["arms"][name] for p in (a, b))
        require(first["meta"]["identity"] == second["meta"]["identity"], "repeat input")
        require(first["summary"]["identity"] == second["summary"]["identity"], "repeat output")
        for left, right in zip(
            first["summary"]["layers"], second["summary"]["layers"], strict=True
        ):
            require(
                all(left[k] == right[k] for k in ("layer", "domain", "order", "chains")),
                "repeat placement",
            )
        for left, right in zip(
            first["meta"]["artifacts"], second["meta"]["artifacts"], strict=True
        ):
            require(
                left["physical"]["sass"] == right["physical"]["sass"]
                and left["record"]["resolved"] == right["record"]["resolved"]
                and all(
                    left["record"]["files"][k] == right["record"]["files"][k]
                    for k in ("runtime.bin", "schedule.json", "kernel.cu")
                ),
                "repeat executable",
            )
    for doc in (a, b):
        left, right = (doc["arms"][m]["meta"]["artifacts"][0] for m in ("normal", "wide"))
        require(left["physical"]["sass"] != right["physical"]["sass"], "unchanged executable")
        require(
            left["record"]["resources"] == right["record"]["resources"]
            and all(
                left["physical"][k] == right["physical"][k]
                for k in ("static", "dynamic", "active", "local", "registers", "barriers")
            ),
            "unmatched acknowledgement resources",
        )


def faults(a: dict, b: dict) -> None:
    import copy

    for tag in ("repeated or unrelated sweep", "repeat executable", "repeat placement"):
        candidate = copy.deepcopy(b)
        if tag == "repeat executable":
            candidate["arms"]["wide"]["meta"]["artifacts"][0]["physical"]["sass"] = "0" * 64
        elif tag == "repeat placement":
            candidate["arms"]["normal"]["summary"]["layers"][0]["order"] = "1" * 64
        else:
            candidate = a
        try:
            link(a, candidate)
        except Reject as exc:
            require(str(exc) == tag, "wrong X4 repeat diagnostic")
        else:
            raise Reject("accepted damaged X4 repeat")


def read(path: Path, revision: str) -> dict:
    with lzma.open(path) as f:
        left, right = (expand(line) for line in f)
    first, second = (verify(s, revision, broad=True) for s in (left, right))
    faults(left[0], right[0])
    rows = []
    for a, b, x, y in zip(left, right, first, second, strict=True):
        link(a, b)
        comparisons = [r["comparisons"]["wide"] for r in (x, y)]
        rows.append(
            dict(
                key=x["key"],
                device=a["comparisons"]["wide"]["stamp"]["uuid"],
                layers=len(a["arms"]["normal"]["summary"]["layers"]),
                ratios=[v["us"][0] / v["us"][1] for v in comparisons],
                drift=any(v["drift"] for v in comparisons),
                timings=[v["us"] for v in comparisons],
                arrivals=[x["arms"][name]["counts"]["rmw"] for name in ("normal", "wide")],
                tiles=[x["arms"][name]["counts"]["sum_tiles"] for name in ("normal", "wide")],
            )
        )
    groups = {}
    for key in ("all", *WORKLOADS, *EXTENDED):
        subset = [r for r in rows if key == "all" or key in r["key"]]
        groups[str(key)] = dict(
            keys=len(subset),
            layers=sum(r["layers"] for r in subset),
            sessions=[geometric_mean(r["ratios"][j] for r in subset) for j in range(2)],
            paired=estimate([geometric_mean(r["ratios"]) for r in subset if not r["drift"]]),
            wins=sum(min(r["ratios"]) > 1.03 for r in subset),
            losses=sum(max(r["ratios"]) < 1 / 1.03 for r in subset),
            drift=sum(r["drift"] for r in subset),
        )
    return dict(revision=revision, groups=groups, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=Path, nargs=2, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lines = []
    for session in args.sessions:
        body = lzma.decompress(session.read_bytes())
        line = compress(body)
        require(serial(expand(line)) == body, "X4 event round trip")
        lines.append(line)
    packed = lzma.compress(b"\n".join(lines) + b"\n")
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        candidate = Path(tmp) / "repeat.xz"
        write_once(candidate, packed)
        print(read(candidate, args.revision)["groups"])
    write_once(args.out, packed)
