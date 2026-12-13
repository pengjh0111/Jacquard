#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=bench python - <<'PY'
from probe.driver import grid,run
cases=[]
for r in range(1,7):
    cases += grid(r=[r],p=[2,4,8] if r<=3 else [2,4,8,16,32],n=[1,8,16,64],
                  bg=[0,1],epi=[0] if r==2 else [0,1])
run("p5_reduce",cases,profile=True,cache="warm",reps=100)
PY
