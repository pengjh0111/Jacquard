"""Reassemble the exact staged inputs from shared, immutable archive members."""

import argparse
import hashlib
import tempfile
from pathlib import Path

from archive import strict, write_once
from evidence import digest, require


def relative(root: Path, key: str) -> Path:
    path = Path(key)
    require(
        not path.is_absolute() and path.parts and ".." not in path.parts and str(path) == key,
        "packet member path",
    )
    result = root / path
    require(result.resolve().is_relative_to(root.resolve()), "outside packet root")
    return result


def restore(index: Path, out: Path) -> None:
    root = index.parent.parent
    require(out.is_absolute() and not out.exists(), "new packet destination")
    require(not out.resolve().is_relative_to(root.resolve()), "packet input overlap")
    doc = strict(index.read_bytes())
    require(doc["dirty"] is False and doc["files"], "unversioned packet")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "packet"
        for name, entry in doc["files"].items():
            target = relative(dest, name)
            source = relative(root, entry["source"])
            data = source.read_bytes()
            require(
                digest(entry["sha256"]) and hashlib.sha256(data).hexdigest() == entry["sha256"],
                "packet member " + name,
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            write_once(target, data)
        stamp = strict((dest / "self-test.log").read_bytes().splitlines()[0])
        require(all(doc[key] == stamp[key] for key in stamp), "packet reader identity")
        records = strict((dest / "ledger.json").read_bytes())
        require(records["run"] == stamp, "packet ledger reader")
        require(
            {item["revision"] for item in records["contracts"]} == {doc["native"]},
            "packet native source",
        )
        dest.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    restore(args.index, args.out)
