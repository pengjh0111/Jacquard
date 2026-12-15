"""Compare all default entries against the clean pre-schedule revision."""

import argparse
import hashlib
import json
from pathlib import Path

import jacquard as jq
from jqbench import env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    stamp = env.stamp()
    if stamp["dirty"]:
        parser.error("migration comparison requires a clean tree")
    rows = {}
    for path in sorted(Path("specs").glob("*.json")):
        artifact = jq.compile(jq.MoESpec.from_json(path))
        rows[path.stem] = {
            "buckets": artifact.manifest["buckets"],
            **{
                name: hashlib.sha256((artifact.dir / name).read_bytes()).hexdigest()
                for name in ("kernel.cu", "manifest.json")
            },
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(stamp=stamp, rows=rows), indent=2) + "\n")
    if args.before:
        baseline = json.loads(args.before.read_text())
        if baseline["stamp"]["dirty"] or baseline["rows"] != rows:
            parser.error("dirty baseline or mismatched artifacts")


if __name__ == "__main__":
    main()
