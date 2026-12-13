#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=bench python - <<'PY'
from probe.driver import run,grid
cases=[]
for cs in (2,4):
    cases += grid(cs=[cs],readers=range(1,cs),host=[0,1],path=[0])
    cases += grid(cs=[cs],readers=[0],host=[1],path=[0])
    cases += grid(cs=[cs],readers=range(1,cs),host=[0],path=[1,2,3],n=[8,16,32,64])
run("p3_remote_read",cases,cache="resident shared",pages=8,loops=32,
    paths=["read","SS","local RS","remote RS"])
PY
