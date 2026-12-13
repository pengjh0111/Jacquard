#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=bench python - <<'PY'
import numpy as np
from probe.driver import run, grid, DEVICE, torch
from probe.topology import groups

name = "p7_l2"
sides = {}

def classify(device,rows):
    samples = np.asarray(rows[0]["cycles"])
    clipped = np.minimum(samples,np.quantile(samples,.99,axis=1,keepdims=True))
    centers = np.quantile(clipped,[.2,.8],axis=1)
    for _ in range(20):
        near = clipped < centers.mean(axis=0)[:,None]
        centers = np.stack([np.sum(clipped*m,axis=1)/m.sum(axis=1) for m in (near,~near)])
    corr = np.corrcoef(clipped)[0]
    mapping = [-1]*device["nsmid"]
    for i,sm in enumerate(device["sm_ids"]):
        mapping[sm] = int(corr[i]<0)
    sides.update(enumerate(mapping))
    device.update(side=mapping, correlation=corr.round(4).tolist(),
                  near_fraction=near.mean(axis=1).round(5).tolist(),
                  centers_cycles=centers.T.round(2).tolist())

run(name,[{"test":"L3"}],suffix="_map",post=classify,cache="warm",lines=4096,seed=7)

def hits(device,rows):
    refs = {}
    for r in rows:
        if r["status"]!="ok":
            continue
        data = np.asarray(r.pop("samples"))
        k = r["kb"],r["bg"],r["b"]
        if r["mode"]!=2:
            refs[k,r["mode"]]=float(np.median(data))
        else:
            threshold = (refs[k,0]+refs[k,1])/2
            r["threshold_ns"] = threshold
            r["hit"] = float(np.mean(data<threshold))
            r["page_hit"] = (data.reshape(-1,r["kb"]//16)<threshold).mean(0).round(3).tolist()


def series(test,a,b,bg):
    sizes = [4096,512] if bg else [4096]
    args = dict(test=[test],a=[a],b=[b],bg=[bg],kb=sizes)
    return (grid(**args,mode=[0,1])+
            grid(**args,mode=[2],policy=range(5) if bg else [0],
                 us=[0,2,5,10,20,50,100] if bg else [0]))

for dev in [DEVICE]+[i for i in range(torch.cuda.device_count()) if i!=DEVICE][:2]:
    g = groups(dev)
    a,b = g[0][0],g[1][0]
    cases = series("L1",a,b,1)
    if dev==DEVICE:
        for same in [True,False]:
            other = next(s for group in g[1:] for s in group if (sides[a]==sides[s])==same)
            cases += series("L4",a,other,0)
    run(name,cases,device=dev,suffix=f"_{dev}",profile=True,post=hits,
        cache="cold before A",mode=["cold","hot","window"],
        policy=["default","last","first","last+first","prefetch"])
PY
