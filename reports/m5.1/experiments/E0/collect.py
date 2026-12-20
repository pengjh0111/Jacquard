"""Run isolated fragment and service probes on the selected CUDA device."""

import json
import re
import subprocess
import sys
from itertools import product
from pathlib import Path

import yaml

from jacquard.driver import probe_menu
from jacquard.spec import query_device


def collect(out: Path) -> None:
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    meta = dict(
        commit=git("rev-parse", "HEAD"),
        dirty=bool(git("status", "--porcelain")),
        command="bash reports/m5.1/experiments/E0/run.sh " + str(out),
    )
    if meta["dirty"]:
        raise RuntimeError("E0 requires a clean checkout")
    out.mkdir(parents=True, exist_ok=True)
    info = query_device(0)
    target = yaml.safe_load(Path("targets/sm90a.yaml").read_text())
    menu = probe_menu(target, info, [])
    (out / "menu.json").write_text(json.dumps(dict(**meta, rows=menu), indent=1) + "\n")
    sms = info["num_sms"]

    def probe(name, rows):
        cmd = ["build/bench/probe/" + name, "batch=1", "reps=11", "warmup=3"]
        requests = "".join(" ".join(f"{k}={v}" for k, v in r.items()) + "\n" for r in rows)
        result = subprocess.run(
            cmd, input=requests, text=True, capture_output=True, check=True, timeout=600
        )
        device, *values = map(json.loads, result.stdout.splitlines())
        output = []
        for row, value in zip(rows, values, strict=True):
            if value["status"] not in ("ok", "infeasible", "register_budget"):
                raise RuntimeError((row, value))
            output.append(row | value)
        (out / (name + ".json")).write_text(
            json.dumps(dict(**meta, device=device, probe=cmd, rows=output), separators=(",", ":"))
            + "\n"
        )
        print(name, len(rows), flush=True)

    grid = []
    for k in (64, 128, 256):
        maximum = info["smem_per_block_optin"] // (k * 128 + 8)
        for active, depth in product(
            sorted({1, sms // 8, sms // 4, sms // 2, 3 * sms // 4, sms}), range(1, maximum + 1)
        ):
            grid.append(dict(k=k, active=active, depth=depth))
    grid.extend(dict(n=n, active=sms) for n in (8, 16, 32, 64, 128, 256))
    grid.extend(dict(stride=s) for s in (1, 2, 4, 8))
    probe("p15_service", grid)
    grid = []
    for line in Path("bench/probe/fragment_grid.inc").read_text().splitlines():
        n, s, k, depth, token, pair = map(int, re.findall(r"\d+", line))
        for active, delegate, source, pre in product(
            (1, sms), (0, 1), range(3), sorted({0, 1, depth // 2, depth})
        ):
            if source == 2 and pre:
                continue
            grid.append(
                dict(
                    n=n,
                    s=s,
                    k=k,
                    depth=depth,
                    token=token,
                    pair=pair,
                    active=active,
                    delegate=delegate,
                    source=source,
                    pre=pre,
                )
            )
    probe("p14_fragments", grid)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
