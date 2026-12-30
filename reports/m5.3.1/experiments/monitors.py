"""Bind diagnostic and ordinary captures to their native NVML observation interval."""

import argparse
import gzip
import hashlib
import lzma
from datetime import datetime
from pathlib import Path

import event_codec
from archive import point_record, serial, strict, write_once
from distribution.check import CASES
from evidence import Reject, require
from matrix import CEILINGS, PARTIAL_REGRESSION, SMOKE, WORKLOADS

SCRIPT = Path(__file__).resolve().parents[3] / "bench/jqbench/guard.py"


# These acquisition revisions used the same source before session cleanup.
# Pin both sides so a new capture cannot claim the old supervisor digest.
GROUP_ONLY = {
    "8f612105c3f524a80a986fad75c886b8a7162c4c",
    "951b7f1f522e2fac388a6ac9040f56092b2a0388",
    "c269e11cea11b5254473531e53e5694fe954c48d",
    "f2db639fe0b3f71fbfc21719a2fd371de46b8725",
}
GROUP_DIGEST = "646d5b9d412373a686810803d4e4b6e4371793c073070afa22a2795262af35a4"


def validate(
    rows: list, stamps: list, *, slack_mib: int, rejected: bool = False, exit_status: int = 0
) -> dict:
    header, *events, end = rows
    command = header["command"]
    slack = slack_mib * 2**20
    expected = (
        GROUP_DIGEST
        if header["commit"] in GROUP_ONLY
        else hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    )
    require(
        header["dirty"] is False
        and header["script"] == expected
        and header["slack"] == slack
        and command[command.index("--slack-mib") + 1] == str(slack_mib)
        and "--" in command,
        "monitor source or budget",
    )
    previous = streak = start = confirmed = samples = 0
    pending = False
    failure = None
    for row in events:
        stage = row["stage"]
        require(row["time_ns"] > previous and failure is None, "monitor sequence")
        previous = row["time_ns"]
        if stage == "start":
            require(not start and streak == 5 and row["pid"] > 0, "monitor idle boundary")
            start = previous
            continue
        require(
            stage == ("before" if not start else "confirm" if pending else "run"), "monitor stage"
        )
        reason = None
        if row["foreign"]:
            reason = "foreign GPU process"
        elif min(row["before"], row["after"]) - row["visible"] > slack:
            reason = "unattributed GPU memory"
        elif not start and (row["clients"] or row["utilization"] > 5):
            reason = "device busy"
        require(reason == row["reason"], "monitor sample classification")
        if not start:
            streak = 0 if reason else streak + 1
            continue
        samples += 1
        confirmed += int(pending)
        pending = stage == "run" and reason == "unattributed GPU memory"
        if not pending:
            failure = reason
    finish = end["time_ns"]
    require(samples and not pending and finish > previous, "monitor extent")
    if rejected:
        require(
            failure
            and end["stage"] == "rejected"
            and end["reason"] == f"{header['uuid']} {failure} during measurement"
            and not stamps,
            "monitor rejection",
        )
    else:
        require(
            stamps and failure is None and end["stage"] == "exit" and end["status"] == exit_status,
            "monitor completion",
        )
        for stamp in stamps:
            if "first" in stamp and "last" in stamp:
                require(start <= stamp["first"] < stamp["last"] <= finish, "monitor time bounds")
            t = datetime.fromisoformat(stamp["time"])
            require(
                t.utcoffset() is not None
                and start <= t.timestamp() * 1e9 <= finish
                and header["uuid"] == "GPU-" + stamp["uuid"]
                and header["commit"] == stamp["commit"]
                and stamp["dirty"] is False,
                "monitor capture origin",
            )
    return dict(
        uuid=header["uuid"], start=start, finish=finish, samples=samples, confirmations=confirmed
    )


def bindings(root: Path, ref: str) -> dict:
    stamps = {}
    for suite, folder in (
        ("smoke", "smoke"),
        *((name, name) for name in CEILINGS),
        ("mechanisms", "mechanisms"),
        *(("regression", f"regression-{w}") for w in PARTIAL_REGRESSION),
    ):
        for file in (root / f"{folder}-{ref}").glob("points-*.jsonl.xz"):
            with lzma.open(file, "rb") as records:
                for row in records:
                    point = point_record(row)
                    require(point["suite"] == suite, "monitor study")
                    stamps.setdefault(suite + "-" + point["key"][0], []).append(point)
    from clock_index import CASES as clocks_for

    entries = strict(lzma.decompress((root / f"streams-{ref}.json.xz").read_bytes()))
    for w in WORKLOADS:
        stamps[f"order-{w}"] = [
            r["stamp"]
            for r in entries
            if r["stamp"]["key"][0] == w and tuple(r["stamp"]["key"]) not in clocks_for
        ]
    clocks = strict(lzma.decompress((root / f"physical-{ref}.json.xz").read_bytes()))
    for index, (case, doc) in enumerate(zip(SMOKE, clocks, strict=True)):
        require(tuple(doc["arms"][0]["stamp"]["key"]) == case, "monitored clock key")
        stamps[f"clocks-{index}"] = [arm["stamp"] for arm in doc["arms"]]
    with lzma.open(root / f"distribution-{ref}.jsonl.xz", "rb") as records:
        for case, line in zip((k for k in CASES if k in SMOKE), records, strict=True):
            stamp = event_codec.decode(line)["stamp"]
            require(tuple(stamp["key"]) == case, "monitored population key")
            stamps[f"dist-{CASES.index(case)}"] = [stamp]
    with lzma.open(root / f"extra-populations-{ref}.jsonl.xz", "rb") as records:
        for case, line in zip((k for k in CASES if k not in SMOKE), records, strict=True):
            stamp = event_codec.decode(line)["stamp"]
            require(tuple(stamp["key"]) == case, "monitored bridge key")
            stamps[f"dist-{CASES.index(case)}"] = [stamp]
    docs = strict(lzma.decompress((root / f"extra-physical-{ref}.json.xz").read_bytes()))
    for case, doc in zip((k for k in clocks_for if k not in SMOKE), docs, strict=True):
        require(tuple(doc["arms"][0]["stamp"]["key"]) == case, "monitored additional clock key")
        stamps[f"clocks-{clocks_for.index(case)}"] = [arm["stamp"] for arm in doc["arms"]]
    with lzma.open(root / f"W1-projections-{ref}.jsonl.xz", "rb") as stream:
        stamps["dense-W1"] = [event_codec.decode(line)["stamp"] for line in stream]
    for w in WORKLOADS:
        with lzma.open(root / f"{w}-strict-{ref}.jsonl.xz", "rb") as stream:
            stamps[f"strict-{w}"] = []
            for line in stream:
                point = event_codec.decode(line)
                stamp = point["stamp"]
                records = point["records"]
                stamps[f"strict-{w}"].append(
                    stamp
                    | dict(
                        first=min(r["started"] for r in records),
                        last=max(r["finished"] for r in records),
                    )
                )
    peers = strict(lzma.decompress((root / f"qualification-{ref}.json.xz").read_bytes()))
    stamps["peers"] = [case["stamp"] for rows in peers.values() for case in rows]
    return stamps


def budget(name: str) -> int:
    return 80 if name == "peers" or name.startswith("regression-") else 64


def check(root: Path, ref: str, path: Path, *, lab: Path | None = None) -> dict:
    stamps = bindings(root, ref)
    if lab is not None:

        def load(file):
            with gzip.open(file) as rows:
                return [strict(row) for row in rows]

        data = dict(
            jobs={k: load(lab / "guards" / (k + ".gz")) for k in stamps},
            rejected=[
                [job, load(f)]
                for job in sorted(stamps)
                for f in sorted(lab.glob(f"quarantined/{job}-*/{job}.gz"))
            ],
        )
    else:
        data = strict(lzma.decompress(path.read_bytes()))
    require(stamps.keys() == data["jobs"].keys(), "monitor population")
    windows = {}
    for name, items in stamps.items():
        log = data["jobs"][name]
        require(all(stamp["commit"].startswith(ref) for stamp in items), "monitor revision")
        windows[name] = validate(log, items, slack_mib=budget(name))
    for i, (name, log) in enumerate(data["rejected"]):
        require(name in stamps and log[0]["commit"].startswith(ref), "monitor rejection revision")
        # A rejected interval may have been on a different device. Match the
        # actual child argv and keep both UUIDs in the window inventory.
        old = log[0]["command"]
        live = data["jobs"][name][0]["command"]
        require(old[old.index("--") :] == live[live.index("--") :], "monitor rejection job")
        windows[f"excluded-{i}"] = validate(log, [], slack_mib=budget(name), rejected=True)
    last = {}
    for row in sorted(windows.values(), key=lambda v: v["start"]):
        require(last.get(row["uuid"], 0) < row["start"], "overlapping device windows")
        last[row["uuid"]] = row["finish"]
    if lab is not None:
        write_once(path, lzma.compress(serial(data)))
    return windows


def faults(path: Path) -> None:
    from copy import deepcopy

    job = strict(lzma.decompress(path.read_bytes()))["jobs"]["smoke-W1"]
    start = next(r["time_ns"] for r in job[1:] if r["stage"] == "start")
    stamp = dict(
        commit=job[0]["commit"],
        dirty=False,
        uuid=job[0]["uuid"][4:],
        time=datetime.fromtimestamp(start / 1e9 + 1).astimezone().isoformat(),
    )
    validate(job, [stamp], slack_mib=64)
    for name in (
        "monitor source or budget",
        "monitor idle boundary",
        "monitor capture origin",
        "monitor sample classification",
        "monitor completion",
    ):
        rows = deepcopy(job)
        item = stamp.copy()
        if name == "monitor source or budget":
            rows[0]["commit"] = item["commit"] = "a" * 40
            rows[0]["script"] = GROUP_DIGEST
        elif name == "monitor idle boundary":
            del rows[next(i for i, r in enumerate(rows) if r.get("stage") == "start") - 1]
        elif name == "monitor capture origin":
            item["uuid"] = "another device"
        elif name == "monitor completion":
            rows[-1]["status"] = 1
        else:
            next(row for row in rows if row.get("stage") == "run")["foreign"] = [1]
        try:
            validate(rows, [item], slack_mib=64)
        except Reject as exc:
            require(str(exc) == name, "wrong monitor diagnostic")
        else:
            raise Reject("accepted " + name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lab", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(check(args.results, args.ref, args.out, lab=args.lab))
