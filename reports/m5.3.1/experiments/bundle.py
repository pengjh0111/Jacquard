"""Pack related diagnostic text files with a common compression dictionary."""

import argparse
import gzip
import hashlib
import json
import lzma
from pathlib import Path

from archive import serial, strict, write_once
from columns import decode, encode
from evidence import require

NAME = "records.json.xz"


def member(data: bytes, *, binary: bool = False) -> dict:
    info = dict(sha256=hashlib.sha256(data).hexdigest())
    if binary:
        return dict(info, binary=data.hex())
    raw = data.decode()
    if not raw.startswith("{"):
        return dict(info, text=raw)
    obj = strict(data)
    if "runs" in obj and "images" in obj and json.dumps(obj) == raw:
        groups = [encode(run["events"]) for run in obj["runs"]]
        for run in obj["runs"]:
            run["events"] = []
        return dict(info, text=json.dumps(obj), columns=dict(events=groups))
    if "plan" not in obj or json.dumps(obj) != raw:
        return dict(info, text=raw)
    parts = {}
    for field in ("leases", "progress", "forecasts"):
        rows = obj["plan"][field]
        if not rows:
            continue
        names = []
        for i, key in enumerate(rows[0]):
            if not all(
                len(r) > i and list(r)[i] == key and type(r[key]) is int and r[key] >= 0
                for r in rows
            ):
                break
            names.append(key)
        if names:
            parts[field] = [names, encode([[row[k] for k in names] for row in rows])]
            obj["plan"][field] = [dict(list(row.items())[len(names) :]) for row in rows]
    if "trace" in obj:
        parts["trace"] = encode(obj["trace"])
        obj["trace"] = []
    return dict(info, text=json.dumps(obj), columns=parts)


def expand(value: dict) -> bytes:
    if "binary" in value:
        require(value.keys() == {"binary", "sha256"}, "ambiguous binary bundle")
        return bytes.fromhex(value["binary"])
    if "columns" not in value:
        return value["text"].encode()
    obj = strict(value["text"].encode())
    for name, part in value["columns"].items():
        if name == "events":
            for run, group in zip(obj["runs"], part, strict=True):
                require(run["events"] == [], "fixed events placeholder")
                run["events"] = decode(group)
        elif name == "trace":
            require(obj["trace"] == [], "trace placeholder")
            obj["trace"] = decode(part)
        else:
            fields, payload = part
            original = []
            for row, tail in zip(decode(payload), obj["plan"][name], strict=True):
                require(not set(fields).intersection(tail), "duplicate plan column")
                original.append(dict(zip(fields, row, strict=True)) | tail)
            obj["plan"][name] = original
    return json.dumps(obj).encode()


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
        data = expand(value)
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
        p.relative_to(root).as_posix(): member(value, binary=p.name.endswith(".bin.gz"))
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
