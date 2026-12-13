#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=bench python - <<'PY'
from probe.driver import SPEC,run,grid
cases=grid(h=[SPEC["hidden"]],i=[SPEC["intermediate"]],k=[SPEC["routing"]["top_k"]],
           e=[64,SPEC["num_experts"],256],b=[1,4,16,64,256],dist=["uniform","zipf","hot"],
           threads=[32,128,384])
run("p9_plan",cases,cache="hot",seed=17,page_bytes=16384,zipf=1.2,
    hot="half of all pairs, repeated IDs allowed")
PY
