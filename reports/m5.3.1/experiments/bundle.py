"""Pack related diagnostic text files with a common compression dictionary."""

import argparse
import gzip
import hashlib
import lzma
from pathlib import Path

from archive import serial, strict, write_once
from evidence import require

NAME = "records.json.xz"


def read(root: Path) -> dict:
    archive = root / NAME
    loose = sorted(p for p in root.rglob("*.gz") if p.relative_to(root).as_posix() != "device.gz")
    if not archive.exists():
        return {p: gzip.decompress(p.read_bytes()) for p in loose}
    require(not loose and archive.is_file() and not archive.is_symlink(), "mixed diagnostic bundle")
    rows = strict(lzma.decompress(archive.read_bytes()))
    require(rows, "empty diagnostic bundle")
    records = {}
    for name, value in rows.items():
        leaf = Path(name)
        require(
            not leaf.is_absolute()
            and ".." not in leaf.parts
            and leaf.as_posix() == name
            and leaf.suffix == ".gz",
            "diagnostic member",
        )
        data = value["text"].encode()
        require(hashlib.sha256(data).hexdigest() == value["sha256"], "diagnostic payload")
        records[root / leaf] = data
    return records


def copy_monitor(root: Path, out: Path) -> None:
    monitor = root / "device.gz"
    if monitor.is_file():
        write_once(out / monitor.name, monitor.read_bytes())


def pack(root: Path, out: Path) -> None:
    require(
        root.is_dir() and not out.exists() and not (root / NAME).exists(), "expected fresh bundle"
    )
    original = read(root)
    rows = {
        p.relative_to(root).as_posix(): dict(
            text=value.decode(), sha256=hashlib.sha256(value).hexdigest()
        )
        for p, value in original.items()
    }
    payload = lzma.compress(serial(rows), preset=6)
    require(rows and len(payload) <= 5_000_000, "diagnostic bundle size")
    out.mkdir()
    write_once(out / NAME, payload)
    copy_monitor(root, out)
    require(
        {root / p.relative_to(out): value for p, value in read(out).items()} == original,
        "lossy diagnostic bundle",
    )


def unpack(root: Path, out: Path) -> None:
    out.mkdir()
    copy_monitor(root, out)
    for p, raw in read(root).items():
        file = out / p.relative_to(root)
        file.parent.mkdir(parents=True, exist_ok=True)
        write_once(file, gzip.compress(raw, mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("pack", "unpack"))
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    (pack if args.action == "pack" else unpack)(args.source, args.target)
