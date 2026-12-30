"""Pack immutable point records without regenerating the reported statistics."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import lzma
import math
import tempfile
from pathlib import Path

from evidence import Reject, check_point, require
from matrix import ATTRIBUTION, BRIDGES, SUITES, WORKLOADS, groups_for

FIELDS = (
    "workload route batch seed group attempt method p10 median p90 forward reverse drift".split()
)


def strict(record: bytes) -> dict:
    def unique(pairs):
        row = {}
        for k, v in pairs:
            require(k not in row, "duplicate JSON field " + k)
            row[k] = v
        return row

    def finite(s):
        f = float(s)
        require(math.isfinite(f), "nonfinite value")
        return f

    return json.loads(record, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


def serial(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def write_once(path: Path, data: bytes) -> None:
    with path.open("xb") as f:
        f.write(data)


def pack(
    out: Path,
    documents,
    summary: bytes,
    qualification: bytes | None = None,
    freeze: bytes | None = None,
) -> None:
    out.mkdir()
    files = {}

    def save(name, data):
        require(len(data) <= 5_000_000, "oversized file " + name)
        write_once(out / name, data)
        files[name] = hashlib.sha256(data).hexdigest()

    # Use a shared dictionary across adjacent points. No rounding or removal
    # of observations, including the failed first direction of a retry.
    chunk = bytearray()
    index = 0
    for doc in documents:
        chunk.extend(serial(doc) + b"\n")
        if len(chunk) >= 16 * 1024**2:
            save(f"points-{index:04d}.jsonl.xz", lzma.compress(chunk, preset=5))
            index += 1
            chunk.clear()
    if chunk:
        save(f"points-{index:04d}.jsonl.xz", lzma.compress(chunk, preset=5))
    if qualification is not None:
        save("qualification.json.xz", qualification)
    if freeze is not None:
        save("freeze.json", freeze)
    save("summary.csv", summary)
    write_once(out / "sha256.json", serial(files))
    require(sum(f.stat().st_size for f in out.iterdir()) <= 20_000_000, "archive size")


def point_record(line: bytes) -> dict:
    row = strict(line)
    if "dictionary" in row:
        from compact import decode

        return decode(row)
    return row


def mechanism_keys(workload: str) -> tuple:
    require(workload in WORKLOADS, "mechanism shard workload")
    return tuple(k for k in SUITES["mechanisms"] if k[0] == workload)


def check_bridges(bridges: dict, expected: set) -> None:
    for w, r, b in BRIDGES:
        if (w, r, b) not in expected:
            continue
        parent = w, "natural", b
        require(parent in expected and parent in bridges, "missing natural parent")
        require(bridges[w, r, b] == bridges[parent], "captured route mismatch")


def check_suite(
    path: Path,
    suite: str,
    keys: tuple,
    seed: int,
    groups: tuple | None = None,
    *,
    drivers: dict | None = None,
    captures: set | None = None,
) -> set:
    require(path.is_dir() and not path.is_symlink(), "missing suite " + suite)
    require((path / "sha256.json").is_file(), "missing inventory")
    files = strict((path / "sha256.json").read_bytes())
    require("summary.csv" in files, "missing summary")
    require(set(files) | {"sha256.json"} == {f.name for f in path.iterdir()}, "file inventory")
    catalog = None
    if suite in ("regression", "holdout"):
        from peers.catalog import classify

        require("qualification.json.xz" in files, "missing qualification")
        catalog = classify((path / "qualification.json.xz").read_bytes())
    if suite == "holdout":
        from freeze import validate

        require("freeze.json" in files, "missing registration")
        freeze = strict((path / "freeze.json").read_bytes())
        registration = validate(freeze, seed, catalog)
    seen = set()
    if captures is None:
        captures = set()
    if catalog is not None and drivers is None:
        drivers = {}
    expected = set(keys)
    commits = set()
    rows = []
    bridges = {}
    for name in sorted(files):
        f = path / name
        require(f.name == name and f.is_file() and not f.is_symlink(), "invalid file")
        raw = f.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == files[name], "file digest")
        if (
            name == "summary.csv"
            or (catalog is not None and name == "qualification.json.xz")
            or (suite == "holdout" and name == "freeze.json")
        ):
            continue
        require(name.endswith(".jsonl.xz") and len(raw) <= 5_000_000, "point shard")
        try:
            records = lzma.decompress(raw).splitlines()
        except lzma.LZMAError as exc:
            raise Reject("compressed shard") from exc
        require(records, "empty shard")
        for line in records:
            point = point_record(line)
            key = tuple(point["key"])
            require(key in expected and key not in seen, "point domain")
            seen.add(key)
            require(point["seed"] == seed and point["suite"] == suite, "suite identity")
            require(point["kind"] == ("fixture" if groups else "measurement"), "evidence kind")
            commits.add(point["commit"])
            if groups or suite in SUITES:
                required = groups or groups_for(suite, key)
            else:
                from tail_matrix import study_groups

                required = study_groups(suite)
            rows.extend(check_point(point, required, captures, catalog=catalog, drivers=drivers))
            if suite == "holdout":
                from datetime import datetime

                require(
                    point["driver_sha256"]
                    == freeze["files"]["reports/m5.3.1/experiments/measure.py"]
                    and point["registration"] == registration
                    and datetime.fromisoformat(point["time"])
                    > datetime.fromisoformat(freeze["time"]),
                    "unregistered holdout",
                )
            if catalog is not None:
                from release import point_row

                point_row(point)
            if suite == "mechanisms" and key[1] in ("natural", "captured"):
                src = point["groups"]["release"]["admission"]["jq-default"]
                info = src["run"]["identity"]
                first = next(e for e in src["errors"] if e["index"] == [0, 0, 0])
                require(key[1] != "captured" or point["layers"] == 1, "bridge layer count")
                bridges[key] = (
                    point["uuid"],
                    info["weights"][0],
                    first["x"],
                    first["ids"],
                    first["weights"],
                )
    require(seen == expected and seen, "point coverage")
    if suite == "mechanisms":
        check_bridges(bridges, expected)
    require(len(commits) == 1, "mixed revisions")
    reader = csv.reader(io.StringIO((path / "summary.csv").read_text()))
    require(next(reader, None) == FIELDS, "summary fields")
    actual = list(reader)
    require(sorted(actual) == sorted([list(map(str, r)) for r in rows]), "summary mismatch")
    return commits


def shard(source: Path, w: str) -> Path:
    split = source / ("shard-" + w)
    require(split.is_dir() != (source / "summary.csv").is_file(), "ambiguous or missing shard")
    return split if split.is_dir() else source


def pack_suite(
    source: Path,
    target: Path,
    name: str,
    seed: int,
    *,
    keys: tuple | None = None,
    workload: str | None = None,
) -> set:
    require(
        workload is None or (workload in WORKLOADS and name in ("mechanisms", "regression")),
        "unexpected workload filter",
    )
    require((keys is not None) == (name == "followup"), "unexpected study domain")
    parts = sorted(source.glob("shard-*"))
    if parts:
        require(
            not (source / "summary.csv").exists() and not list(source.glob("point-*.json")),
            "mixed sharding",
        )
    else:
        parts = [source]
    paths = []
    summary = bytearray()
    for i, part in enumerate(parts):
        require((part / "summary.csv").is_file(), "missing summary " + name)
        require(not list(part.glob("failed-*.json")), "unresolved failure " + name)
        paths.extend(sorted(part.glob("point-*.json")))
        header, rest = (part / "summary.csv").read_bytes().split(b"\n", 1)
        require(header.rstrip() == ",".join(FIELDS).encode(), "summary shard header")
        if not i:
            summary.extend(header + b"\n")
        summary.extend(rest)
    documents = (strict(p.read_bytes()) for p in paths)
    from compact import encode, loans_only

    qualification = None
    if name in ("regression", "holdout"):
        catalogs = {(part / "qualification.json.xz").read_bytes() for part in parts}
        require(len(catalogs) == 1, "mixed qualification shards")
        qualification = catalogs.pop()
    freeze = None
    if name == "holdout":
        freezes = {(part / "freeze.json").read_bytes() for part in parts}
        require(
            freezes == {(source.parent / "freeze.json").read_bytes()}, "different registrations"
        )
        freeze = freezes.pop()
    documents = (encode(loans_only(doc)) for doc in documents)
    pack(target, documents, bytes(summary), qualification, freeze)
    if name == "followup":
        domain = keys
    elif workload is not None:
        domain = tuple(key for key in SUITES[name] if key[0] == workload)
    elif name in SUITES:
        domain = SUITES[name]
    else:
        from tail_matrix import populations

        domain = populations()[name]
    return check_suite(target, name, domain, seed)


def pack_views(source: Path, target: Path, revision: str) -> None:
    from bundle import pack as bundle
    from relations import verify_views

    require(source.is_dir() and not target.exists(), "expected fresh typed destination")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        base = Path(tmp) / "typed"
        for path in sorted(source.glob("*/*/*.json.gz")):
            dest = base / path.relative_to(source)
            dest.parent.mkdir(parents=True, exist_ok=True)
            write_once(dest, path.read_bytes())
            for file in ("input.mlir", "plan.mlir", "kernel.cu"):
                member = dest.parent / (file + ".gz")
                if not member.exists():
                    write_once(member, gzip.compress((path.parent / file).read_bytes(), mtime=0))
        require(verify_views(base, segmented=True)[-1] == revision, "typed revision")
        bundle(base, Path(tmp) / "bundle")
        (Path(tmp) / "bundle").rename(target)


def protocols(lab: Path, root: Path, sha: str) -> None:
    from bundle import pack as bundle
    from protocols import contracts, fixed, workers
    from shared_check import shared

    pack_views(lab / "views", root / "typed", sha)
    for name, folder, pattern in (
        ("workers", "claims", "*/*.json.gz"),
        ("contracts", "contracts", "*.json.gz"),
        ("shared", "shared", "*.json.gz"),
        ("fixed", "fixed", "*.json.gz"),
    ):
        base = lab / folder
        for p in sorted(base.glob(pattern)):
            dest = root / name / p.relative_to(base)
            dest.parent.mkdir(parents=True, exist_ok=True)
            write_once(dest, p.read_bytes())
    for w in ("W1", "W5"):
        for m in ("self", "delegate"):
            write_once(
                root / "fixed" / f"{w}-{m}.bin.gz",
                gzip.compress((lab / "claims" / w / m / "runtime.bin").read_bytes(), mtime=0),
            )
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        for name in ("workers", "fixed", "shared"):
            loose = Path(tmp) / name
            (root / name).rename(loose)
            bundle(loose, root / name)
    workers(root / "workers", sha)
    fixed(root, sha)
    contracts(root / "contracts", sha, layout=True)
    shared(root / "shared", sha)


def archive(lab: Path, out: Path, gate: str = "G1") -> None:
    require(lab.is_absolute() and lab.is_dir(), "expected absolute lab directory")
    require(not out.exists() and not out.is_symlink(), "output already exists")
    require(gate in ("G0", "G1"), "unknown archive gate")
    suites = ATTRIBUTION if gate == "G0" else tuple(SUITES)
    absent = [name for name in suites if not (lab / name).is_dir()]
    require(not absent, "missing suites " + ", ".join(absent))
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "results"
        root.mkdir()
        commits = set()
        for name in suites:
            seed = {"holdout": None, "regression": 7301}.get(name, 919)
            if seed is None:
                seed = strict((lab / "freeze.json").read_bytes())["seed"]
                require(seed not in (919, 7301, 15913), "used seed")
                write_once(root / "freeze.json", (lab / "freeze.json").read_bytes())
            commits.update(pack_suite(lab / name, root / name, name, seed))
        require(len(commits) == 1, "mixed archive revisions")
        revision = next(iter(commits))
        import gates
        from inventory import check, document, fault_log, native_rows

        if gate == "G1":
            require(
                commits == {strict((root / "freeze.json").read_bytes())["commit"]}, "frozen source"
            )
            require(
                (root / "regression/qualification.json.xz").read_bytes()
                == (root / "holdout/qualification.json.xz").read_bytes(),
                "qualification changed",
            )
            from release import summarize

            for name, seed in (
                ("regression", 7301),
                ("holdout", strict((root / "freeze.json").read_bytes())["seed"]),
            ):
                write_once(
                    root / (name + ".json.xz"),
                    lzma.compress(serial(summarize(root / name, name, seed))),
                )
            from followup import reconcile
            from withdrawals import check as check_withdrawals

            reconcile(root, revision, strict((root / "freeze.json").read_bytes())["seed"], lab=lab)

            check_withdrawals(root, revision, lab=lab)
        protocols(lab, root, revision)
        gates.pack(lab, root, revision)
        (root / "history").mkdir()
        preflight = Path(__file__).resolve().parent.parent / "results/history/preflight.json"
        write_once(root / "history/preflight.json", preflight.read_bytes())
        write_once(root / "detectors.json.xz", (lab / "detectors.json.xz").read_bytes())
        raw = fault_log()
        write_once(root / "self-test.log", raw)
        stamp = strict(raw.splitlines()[0])
        rows = native_rows(root, revision, gate, stamp)
        write_once(root / "ledger.json", document(root, stamp, rows))
        check(root, revision=revision, gate=gate)
        require(
            all(p.stat().st_size <= 5_000_000 for p in root.rglob("*") if p.is_file()),
            "oversized file",
        )
        require(
            sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) <= 20_000_000,
            "archive size",
        )
        root.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gate", choices=("G0", "G1"), default="G1")
    mode.add_argument("--mechanism-shard", choices=WORKLOADS)
    mode.add_argument("--regression-shard", choices=WORKLOADS)
    mode.add_argument("--views-only", metavar="REVISION")
    mode.add_argument("--study", choices=("history", "priority", "actions", "tails"))
    parser.add_argument("--seed", type=int, default=7301)
    args = parser.parse_args()
    try:
        if args.mechanism_shard or args.regression_shard:
            w = args.mechanism_shard or args.regression_shard
            name, seed = ("mechanisms", 919) if args.mechanism_shard else ("regression", 7301)
            require(args.lab.is_absolute() and not args.out.exists(), "new shard destination")
            with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
                work = Path(tmp) / name
                (revision,) = pack_suite(args.lab, work, name, seed, workload=w)
                work.rename(args.out)
                print(revision, w, sum(key[0] == w for key in SUITES[name]))
        elif args.study:
            from tail_check import read

            require(
                args.lab.is_absolute() and args.lab.is_dir() and not args.out.exists(),
                "study needs an absolute source and a new output",
            )
            with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
                work = Path(tmp) / args.study
                pack_suite(args.lab, work, args.study, args.seed)
                result = read(work, args.study, args.seed)
                work.rename(args.out)
                print(result["revision"], len(result["rows"]), args.study)
        elif args.views_only:
            pack_views(args.lab / "views", args.out, args.views_only)
        else:
            archive(args.lab, args.out, args.gate)
    except (OSError, Reject, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"archive rejected: {exc}") from exc
