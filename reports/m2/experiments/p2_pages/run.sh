#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=bench python - <<'PY'
from probe.driver import grid,run,DEVICE,torch
from probe.topology import groups

def order(k):
    remaining = groups()
    items = []
    while sum(bool(g) for g in remaining)>=k:
        remaining.sort(key=len,reverse=True)
        items.extend(g.pop(0) for g in remaining[:k])
    return ",".join(map(str,items))

def trials(variant,k):
    axes = dict(kb=[16,32],depth=[2,4,6,8],percent=[100,25])
    modes = [{"n":8},{"n":64}]+[{"delay":t} for t in (0,500,1000,2000)]
    cases = [dict(c,variant=variant,k=k,**mode) for c in grid(**axes) for mode in modes]
    if variant=="V1g":
        ids = order(k)
        for c in cases:
            c["order"]=ids
    if variant in ("V2","V3") and k==4:
        cases += [c|stop for c in cases for stop in grid(every=[8,32],stall=[1000,5000])]
    return cases

def layout(device,rows):
    for r in rows:
        if "order" in r:
            device[f"order_{r['k']}"]=r.pop("order")

private = trials("V0",1)
all_cases = private + trials("V4",2)
for k in (2,4,8):
    for variant in ("V1","V1g","V2","V3"):
        all_cases.extend(trials(variant,k))
for dev in [DEVICE]+[i for i in range(torch.cuda.device_count()) if i!=DEVICE][:2]:
    run("p2_pages",all_cases if dev==DEVICE else private,device=dev,suffix=f"_{dev}",
        profile=True,post=layout,cache="cold",pages=64,delay_unit="ns",stall_unit="ns",
        samples=50,telemetry="last timed launch")
PY
