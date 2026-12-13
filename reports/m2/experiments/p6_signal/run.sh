#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=bench python - <<'PY'
import random
from probe.driver import grid,run
from probe.topology import pairs,topology
sms = topology()["sms"]
sleep=[0,32,256,1024]
cases=[]
labels={}
rng=random.Random(4)
for label,targets in pairs().items():
    for a,b in rng.sample(targets,16):
        labels[a,b]=label
        cases+=grid(q=[1],a=[a],b=[b],sleep=sleep+[-1])
cases+=grid(q=[2],mode=[0],cs=[2,4,8])+grid(q=[2],mode=[1,2],cs=[2])
cases+=grid(q=[3],m=[1,8,32,sms],layout=[0,1,2],acquire=[0,1],claim=[0,1])
cases+=grid(q=[4],k=[8,32,sms//2],sleep=[-1]+sleep)
def annotate(device,rows):
    control={r["k"]:r["bg_GBs"] for r in rows if r["q"]==4 and r["sleep"]==-1 and r["status"]=="ok"}
    for row in rows:
        if row["q"]==4 and row["sleep"]>=0 and row["status"]=="ok" and row["k"] in control:
            row["bg_loss"]=1-row["bg_GBs"]/control[row["k"]]
        if row["q"]==1:
            row["pair_class"]=labels[row["a"],row["b"]]
run("p6_signal",cases,post=annotate,cache="warm",rounds=1000,events_sleep=-1,
    mode=["barrier","remote_arrive","red_async"],layout=["one","random","cluster"])
PY
