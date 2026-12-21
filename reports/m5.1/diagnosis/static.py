"""Read code sizes and line tables. Compare instructions without persisting digests."""

import csv
import json
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from jqbench import env

root = Path(os.environ["JQ_DIAG"])


def disasm(*args):
    return subprocess.check_output(args, text=True)


def sizes(job):
    w, m, n, p = job
    elf = disasm("cuobjdump", "-elf", p)
    funcs = [
        (int(row[2], 16), row[-1])
        for line in elf.splitlines()
        if len(row := line.split()) == 7 and row[3] in ("0x2", "0x12") and row[2].startswith("0x")
    ]
    result = [(w, m, n, "function", k, v) for v, k in funcs]
    for line in elf.splitlines():
        a = line.split()
        if "PROGBITS" in a and a[-1].startswith(".text."):
            result.append((w, m, n, "text", a[-1], int(a[2], 16)))
    if w == "p13":
        return result
    src = "unknown"
    lut = Counter()
    # Topmost line is the point of attribution. Inlined callees with
    # their own files remain distinct from their caller.
    for line in disasm("nvdisasm", "-g", p).split(".section\t.text.jq_moe,")[-1].splitlines():
        if hit := re.search(r'//## File "(.*?)", line (\d+)', line):
            src = Path(hit[1]).name
            if src == "expert.cuh":
                ln = int(hit[2])
                if 303 <= ln <= 336:
                    src = "expert/feed"
                if 338 <= ln <= 464:
                    src = "expert/chain"
        if re.match(r"\s*/\*[0-9a-f]+\*/", line):
            lut[src] += 16
    result.extend((w, m, n, "line", k, v) for k, v in lut.items())
    visitor = {}
    for number, line in enumerate(p.with_suffix(".cu").read_text().splitlines(), 1):
        if match := re.search(r"case (\d+):fn.template operator\(\)<(.*?)>", line):
            visitor[number] = match[2]
    # Attribute only instructions whose inline stacks resolve to an exact
    # generated visitor. Keep folded or unmapped code in its own bucket.
    current = []
    totals = Counter()
    for line in disasm("nvdisasm", "-gi", p).split(".section\t.text.jq_moe,")[-1].splitlines():
        if "//## File" in line:
            current.extend(
                (Path(src).name, int(n)) for src, n in re.findall(r'"([^"]+)", line (\d+)', line)
            )
        if re.match(r"\s*/\*[0-9a-f]+\*/", line):
            owners = {n for f, n in current if f == "expert.cuh"}
            variant = next(
                (visitor[n] for f, n in current if f == "kernel.cu" and n in visitor), "unresolved"
            )
            label = "other"
            if 543 in owners or any(338 <= n <= 464 for n in owners):
                label = "chain"
            elif 323 in owners or 559 in owners:
                label = "feed"
            elif any(170 <= n <= 195 for n in owners):
                label = "prime"
            totals[label + " " + variant] += 16
            current = []
    result.extend((w, m, n, "stack", k, v) for k, v in totals.items())
    return result


def main():
    records = []
    for w in ["W1", "W2", "W3", "W4", "W5"]:
        for mode in ["internal", "external"]:
            a = root / "art" / w / mode / "L0"
            for n in ["prod"] + (["P5"] if w == "W1" else []):
                records.append((w, mode, n, a / n / "kernel.cubin"))
            if (a / "compare" / "OK").exists():
                same = disasm("cuobjdump", "-sass", a / "prod" / "kernel.cubin") == disasm(
                    "cuobjdump", "-sass", a / "compare" / "kernel.cubin"
                )
                print(w, mode, "SASS identical", same, flush=True)
                assert same
    records.append(("p13", "isolated", "prod", Path(sys.argv[1])))
    with (root / "data/sizes.csv").open("w") as f, ThreadPoolExecutor(5) as pool:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["w", "routing", "build", "type", "symbol", "bytes"])
        for rows in pool.map(sizes, records):
            out.writerows(rows)
    print(json.dumps(env.git_state()))


if __name__ == "__main__":
    main()
