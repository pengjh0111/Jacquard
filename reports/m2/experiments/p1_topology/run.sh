#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=bench python - <<'PY'
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from probe.driver import grid, run, torch


def group(device, rows):
    parent = {sm:sm for sm in device["sm_ids"]}
    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x
    pairs = set()
    extra=[]
    for row in rows:
        if "sm" not in row:
            continue
        for key in ("over_coop","over_normal"):
            trial=row.pop(key)
            trial.update(trial.pop("failure",{}))
            extra.append(dict(trial,test=key,kb=row["kb"],cs=row["cs"],policy=row["policy"],
                              blocks=(row["max_active"]+1)*row["cs"]))
        row["idle"] = sorted(set(parent)-set(row["sm"]))
        row["used"] = len(set(row["sm"]))
        if row["cs"] == 2:
            pairs.update(tuple(x) for x in row["partner_maps"])
        if row["cs"] >= 4:
            leaders = {}
            for i, sm in zip(row["cluster"],row["sm"],strict=True):
                parent[root(sm)] = root(leaders.setdefault(i,sm))
    rows.extend(extra)
    groups = defaultdict(list)
    for sm in parent:
        groups[root(sm)].append(sm)
    device["gpc"] = list(groups.values())
    device["tpc_stable"] = len(pairs)==1
    device["partners"] = [next(iter(pairs))[sm] if len({p[sm] for p in pairs})==1
                          else None for sm in range(device["nsmid"])]

cases = [{"test":"info"}]
cases += grid(test=["coverage"],kb=[96,160,200,0],cs=[1,2,4,8,16],policy=[0,1,2])
cases += grid(test=["capture"],coop=[1],cs=[2,4])
for coop,cs in [(0,0),(1,0),(1,2),(1,4),(1,8)]:
    cases += grid(test=["launch"],coop=[coop],cs=[cs],graph=[0,1])
    if cs <= 2:
        cases += grid(test=["pdl"],coop=[coop],cs=[cs],graph=[0,1],us=[20,50],pct=[0,50,90],
                      prior_kb=[16,160],mib=[8,32],prefetch=[0,1])

def measure(device):
    run("p1_topology", cases, device=device, suffix=f"_{device}", post=group,
        pdl_cache="cold", policy=["default","spread","load_balancing"],kb_zero="opt-in maximum",
        default_kb=200, timeout_us=1000000, block=384)

with ThreadPoolExecutor() as pool:
    list(pool.map(measure, range(torch.cuda.device_count())))
PY
