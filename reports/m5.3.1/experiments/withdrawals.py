"""Re-evaluate each linked WP6 and WP7 intervention on the release revision."""

import hashlib
import itertools
import lzma
from pathlib import Path

from ack.cross import read as cross
from ack.pack import verify as retirement
from ack.repeat import read as repeated
from archive import serial, strict, write_once
from evidence import require
from pairing.pack import verify as reuse
from placement.pack import verify as split
from retries.index import read as retry
from rotation.read import verify as windows
from single_row.check import verify as singles
from sources.pack import verify as supply
from storage.pack import verify as storage

ROWS = tuple(itertools.product(("W1", "W4", "W5"), ("natural", "mixed")))
STUDIES = (
    "sources",
    "pairing",
    "placement",
    "edges",
    "ack",
    "wide",
    "wide-cross",
    "storage",
    "clocks",
    "rotation",
    "retry-a",
    "retry-b",
    *(w + "-" + r for w, r in ROWS),
)


def leaf(root: Path, key: str) -> Path:
    return root / (key + ".json.xz")


def subset(root: Path, revision: str, name: str) -> int:
    path = leaf(root, name)
    if name in ("placement", "edges"):
        doc = strict(lzma.decompress(path.read_bytes()))
        require(("defaults" in doc) == (name == "edges"), "placement study identity")
        return len(split(path, revision))
    if name == "wide":
        return len(repeated(path, revision)["rows"])
    if name == "wide-cross":
        return len(cross(path, revision)["rows"])
    if name == "rotation":
        return len(windows(path, leaf(root, "clocks"), revision))
    if name.startswith("retry-"):
        return len(retry(path, revision))
    if name == "pairing":
        return len(reuse(path.read_bytes(), revision))
    if name in {w + "-" + r for w, r in ROWS}:
        result = singles(path)
        stamp = result["stamp"]
        w, r, b = stamp["key"]
        require(
            stamp["commit"] == revision
            and stamp["dirty"] is False
            and name == w + "-" + r
            and b == (1 if r == "natural" else 2),
            "single-row release identity",
        )
        return len(result["arms"])
    reader = {"sources": supply, "ack": retirement, "storage": storage}[name]
    return len(reader(strict(lzma.decompress(path.read_bytes())), revision))


def verify(root: Path, revision: str) -> dict:
    require(root.is_dir() and not root.is_symlink(), "missing intervention directory")
    expected = {leaf(root, name) for name in STUDIES}
    require(set(root.iterdir()) == expected, "intervention files")
    require(all(p.is_file() and not p.is_symlink() for p in expected), "intervention file type")
    counts = {name: subset(root, revision, name) for name in STUDIES if name != "clocks"}
    require(all(counts.values()), "empty intervention study")
    a, b = [retry(leaf(root, "retry-" + i), revision) for i in ("a", "b")]
    for first, second in zip(a, b, strict=True):
        x, y = first["stamp"], second["stamp"]
        require(
            x["time"] != y["time"] and all(x[k] == y[k] for k in ("uuid", "key", "seed")),
            "unrelated retry sessions",
        )
    return dict(
        revision=revision,
        counts=counts,
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in expected},
    )


def check(results: Path, revision: str, *, lab: Path | None = None) -> None:
    folder = results / "withdrawals"
    if lab is not None:
        source = lab / "withdrawals"
        require(
            source.is_dir() and set(source.iterdir()) == {leaf(source, k) for k in STUDIES},
            "intervention input files",
        )
        folder.mkdir()
        for name in STUDIES:
            file = leaf(source, name)
            require(file.is_file() and not file.is_symlink(), "invalid intervention input")
            write_once(folder / file.name, file.read_bytes())
    raw = serial(verify(folder, revision))
    path = results / "withdrawals.json"
    if lab is not None:
        write_once(path, raw)
    else:
        require(raw == path.read_bytes(), "intervention inventory changed")
