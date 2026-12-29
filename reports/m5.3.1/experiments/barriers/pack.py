"""Retain detector failures and the matching ordinary execution logs."""

import argparse
import hashlib
import lzma
import shlex
import sys
from pathlib import Path

from archive import serial, strict, write_once
from evidence import require


def pack(root: Path, out: Path) -> None:
    status = (root / "status").read_text()
    supplement = root / "status-diagnostic"
    if supplement.is_file():
        status += supplement.read_text()
    logs = {}
    for line in status.splitlines():
        name, code = line.split()
        log = (root / (name + ".log")).read_text()
        require(name not in logs and code in ("0", "1"), "incomplete detector observation")
        require(
            ("SUMMARY:" in log if not name.startswith(("plain-", "queue-")) else "verified" in log),
            "missing detector summary or payload",
        )
        logs[name] = dict(exit=int(code), output=log)
    require(len(logs) == 39, "detector population")
    files = {}
    for name in ("env.txt", "line-env.txt", "tool.txt", "diagnostic.diff", "revision"):
        if (root / name).is_file():
            files[name] = (root / name).read_text()
    for name, source in (("source.sha256", "barrier.cu"), ("queue.sha256", "queue.cu")):
        text = (root / name).read_text()
        require(
            text.split()[0]
            == hashlib.sha256(Path(__file__).with_name(source).read_bytes()).hexdigest(),
            "detector source mismatch",
        )
        files[name] = text
    revision = files["revision"].strip()
    require(
        all(
            revision in v and "Uncommitted changes: 0" in v
            for k, v in files.items()
            if k.endswith("env.txt")
        ),
        "detector revision",
    )
    record = dict(
        commit=revision,
        dirty=False,
        command="bash reports/m5.3.1/experiments/barriers/run.sh",
        packaging=shlex.join(sys.orig_argv),
        files=files,
        logs=logs,
        diagnostics=[k for k in logs if k.startswith(("native-", "serial-", "queue-"))],
    )
    packed = lzma.compress(serial(record))
    require(strict(lzma.decompress(packed)) == record, "sanitizer archive")
    write_once(out, packed)
    print(len(logs), sum(v["exit"] for v in logs.values()), len(packed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pack(args.lab, args.out)
