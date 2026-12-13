#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=bench python - <<'PY'
from probe.driver import run,grid,DEVICE,read
from probe.topology import pairs
paths = ["direct","S1a","S1b","S2a","S2b","S3a","S3b"]
axes = grid(n=[8,16,32,64,128],full=[0,1],bg=[0,1])
cases = [dict(a,path=0,chain=1) for a in axes]
classes=pairs()
for path in range(1,len(paths)):
    for c in axes:
        if path>=5 and not c["full"]:
            locations=[dict(a=a,b=b) for a,b in (ps[0] for ps in classes.values())]
        else:
            locations=[{}]
        cases.extend(dict(c,path=path,chain=chain,**loc) for loc in locations for chain in [0,1])

def derive(device,rows):
    labels={ps[0]:name for name,ps in pairs().items()}
    p2=read(f"p2_pages_{DEVICE}")
    base=next(r["unique_TBs"] for r in p2["rows"] if r.get("variant")=="V0" and r["percent"]==100
              and r["depth"]==4 and r["kb"]==16 and r.get("delay")==0)
    device["reference_GBs"]=base*1000/device["sms"]
    direct={}
    for r in rows:
        if "a" in r:
            r["pair_class"]=labels[r["a"],r["b"]]
        if r["status"]!="ok":
            continue
        key=r["n"],r["full"],r["bg"]
        if not r["path"]:
            direct[key]=r["chain_ns"]["median"]
        else:
            r["equivalent_bytes"]=device["reference_GBs"]*r["latency_ns"]["median"]
            if r["chain"]:
                r["extra_ns"]=r["chain_ns"]["median"]-direct[key]
run("p4_state_move",cases,post=derive,paths=paths,cache="reused slots",steps=8)
PY
