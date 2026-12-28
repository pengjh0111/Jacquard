"""Losslessly pack projection observations and check the retained physical trace."""

import argparse
import gzip
import lzma
import tempfile
from pathlib import Path

from archive import strict, write_once
from causality import compare, fault_checks
from evidence import require
from matrix import WORKLOADS
from projection_check import ROWS, verify


def projections(lab: Path, target: Path, revision: str) -> None:
    target.mkdir()
    for workload in WORKLOADS:
        root = lab / f"levels-{workload}"
        expected = verify(root, workload)
        data = b"".join(gzip.decompress((root / f"rows-{m}.jsonl.gz").read_bytes()) for m in ROWS)
        require(
            all(strict(line)["stamp"]["commit"] == revision for line in data.splitlines()),
            "projection revision",
        )
        archive = target / f"{workload}.jsonl.xz"
        write_once(archive, lzma.compress(data, preset=5))
        require(verify(archive, workload) == expected, "compressed projection differs")


def timeline(lab: Path, target: Path, index: int, revision: str) -> None:
    root = lab / f"clocks-{index}"
    expected = compare(root)
    require(all(a["stamp"]["commit"] == revision for a in expected), "timeline revision")
    require(
        strict((lab / f"timeline-{index}.json").read_bytes()) == expected,
        "timeline reduction differs",
    )
    for arm in expected:
        folder = target / arm["method"]
        folder.mkdir(parents=True)
        for name in ["observation.json", *(f"layer-{i}.npz" for i in range(len(arm["layers"])))]:
            write_once(folder / name, (root / arm["method"] / name).read_bytes())
    require(compare(target) == expected, "timeline copy differs")
    fault_checks(target / "jq-f1")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--timeline", type=int)
    args = parser.parse_args()
    require(
        not args.out.exists() and args.lab.is_absolute(), "use fresh destination and absolute lab"
    )
    with tempfile.TemporaryDirectory(dir=args.out.parent) as scratch:
        root = Path(scratch) / "archive"
        if args.timeline is None:
            projections(args.lab, root, args.revision)
        else:
            timeline(args.lab, root, args.timeline, args.revision)
        sizes = [p.stat().st_size for p in root.rglob("*") if p.is_file()]
        require(max(sizes) <= 5_000_000 and sum(sizes) <= 20_000_000, "diagnostic size")
        root.rename(args.out)


if __name__ == "__main__":
    main()
