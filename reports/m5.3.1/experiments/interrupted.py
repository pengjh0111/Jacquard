"""Keep the original incomplete release separate from any publishable stratum."""

import argparse
import gzip
import lzma
import tempfile
from pathlib import Path

from archive import check_suite, pack, point_record, serial, strict, write_once
from compact import encode
from driver_stamp import bind
from evidence import check_admission, require
from matrix import PARTIAL_REGRESSION, RELEASE, WORKLOADS
from monitors import validate
from peers.catalog import classify, methods, verify_run


def collect(lab: Path, out: Path) -> None:
    (w,) = WORKLOADS.keys() - set(PARTIAL_REGRESSION)
    directory = lab / "regression" / ("shard-" + w)
    (failure,) = directory.glob("failed-*.json")
    item = strict(failure.read_bytes())
    require(tuple(item["key"]) in RELEASE, "interruption key")
    index = RELEASE.index(tuple(item["key"]))
    require(failure.name == f"failed-{index:04d}.json", "interruption index")
    members = sorted(directory.glob("point-*.json"))
    require(
        [f.name for f in members]
        == [f"point-{i:04d}.json" for i, k in enumerate(RELEASE[:index]) if k[0] == w],
        "interrupted run prefix",
    )
    doc = dict(
        summary=(directory / "summary.csv").read_text(),
        points=[encode(strict(p.read_bytes())) for p in members],
        monitor=[
            strict(line)
            for line in gzip.decompress(
                (lab / "guards" / f"regression-{w}.gz").read_bytes()
            ).splitlines()
        ],
    )
    payload = lzma.compress(serial(doc))
    verify(payload, item, (directory / "qualification.json.xz").read_bytes())
    write_once(out, payload)


def verify(payload: bytes, item: dict, raw: bytes) -> dict:
    catalog = classify(raw)
    revision = catalog["commit"]
    w, route, b = item["key"]
    require(
        {w} == WORKLOADS.keys() - set(PARTIAL_REGRESSION)
        and item["commit"] == revision
        and item["dirty"] is False
        and item["suite"] == "regression"
        and item["seed"] == 7301
        and item["kind"] == "measurement"
        and item["qualification"] == catalog["digest"]
        and item["failure"]["group"] == "release",
        "partial regression failure",
    )
    drivers = {}
    bind(item, drivers)
    group = item["groups"]["release"]
    (attempt,) = group["attempts"]
    results = attempt["results"]
    names = methods(catalog, w)
    require(
        set(results) == set(names) == set(group["admission"])
        and all("CUDA out of memory" in r["error"] for r in results.values())
        and [name for name, _ in attempt["sequence"]] == [*names, *reversed(names)],
        "interruption population",
    )
    captures = set()
    inputs = []
    for method in names:
        record = group["admission"][method]
        verify_run(catalog, item, record["run"])
        inputs.append(check_admission(record, method, item, captures))
    require(all(x == inputs[0] for x in inputs), "interruption inputs")
    doc = strict(lzma.decompress(payload))
    keys = tuple(k for k in RELEASE[: RELEASE.index((w, route, b))] if k[0] == w)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "prefix"
        pack(path, doc["points"], doc["summary"].encode(), raw)
        require(
            check_suite(path, "regression", keys, 7301, drivers=drivers, captures=captures)
            == {revision},
            "prefix revision",
        )
    prefix = [point_record(serial(r)) for r in doc["points"]]
    require([tuple(p["key"]) for p in prefix] == list(keys), "prefix order")
    window = validate(doc["monitor"], [*prefix, item], slack_mib=80, exit_status=1)
    return dict(prefix=len(keys), key=item["key"], methods=len(names), window=window)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    collect(args.lab, args.out)
