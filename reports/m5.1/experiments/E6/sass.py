"""List backward branch intervals containing a committed MMA and a nonzero wait."""

import argparse
import hashlib
import re
import subprocess
from pathlib import Path

from jqbench import env


def loops(text):
    labels = {}
    ops = []
    site = ""
    for line in text.splitlines():
        location = re.search(r'File ".*/([^/"]+)", line (\d+)', line)
        if location:
            site = ":".join(location.groups())
        label = re.match(r"^(\.L_x_\d+):", line)
        if label:
            labels[label[1]] = len(ops)
        op = re.match(r"\s*/\*([0-9a-f]+)\*/\s+(.*;)", line)
        if op:
            ops.append((op[1], op[2], site))
    starts = [
        i for i, (_, op, _) in enumerate(ops) if re.search(r"WARPGROUP\.DEPBAR\.LE .*0x[12] ;", op)
    ]
    intervals = {}
    for i, (_, op, _) in enumerate(ops):
        branch = re.search(r"BRA.*\((\.L_x_\d+)\)", op)
        if not branch or branch[1] not in labels:
            continue
        first = labels[branch[1]]
        if first >= i:
            continue
        for wait in starts:
            if first <= wait <= i and (
                wait not in intervals or i - first < intervals[wait][1] - intervals[wait][0]
            ):
                intervals[wait] = (first, i)
    if not starts or len(starts) != len(intervals):
        raise ValueError(f"found backward intervals for {len(intervals)} of {len(starts)} waits")
    for wait in starts:
        a, b = intervals[wait]
        yield ops[a : b + 1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cubin", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    stamp = env.stamp()
    if stamp["dirty"]:
        raise ValueError("expected a clean tree")
    cmd = ["nvdisasm", "-g", "-c", str(args.cubin)]
    text = subprocess.check_output(cmd, text=True)
    with args.output.open("w") as out:
        print(
            stamp,
            " ".join(cmd),
            hashlib.sha256(args.cubin.read_bytes()).hexdigest(),
            sep="\n",
            file=out,
        )
        for n, section in enumerate(loops(text)):
            print(f"\nInterval {n}, {len(section)} instructions", file=out)
            for pc, op, site in section:
                print(pc, site, op, file=out)


if __name__ == "__main__":
    main()
