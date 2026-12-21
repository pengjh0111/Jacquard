#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?results directory}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}"
test -z "$(git status --porcelain)"
export PYTHONPATH="$PWD/bench"
mkdir -p "$OUT"
python - <<'PY'
import gzip,json,os,subprocess
import torch
from jqbench import env
env.require_idle(0)
s=env.stamp()
s.update(uuid=str(torch.cuda.get_device_properties(0).uuid),
         command="bash reports/m5.2/experiments/sources/run.sh")
with gzip.open(os.environ["OUT"]+"/sources.jsonl.gz","wt") as f:
    for mode in ["reuse","grid"]:
        cmd=["build/bench/probe/p16_sources", mode, "0","30"]
        raw=subprocess.check_output(cmd,text=True)
        print(json.dumps(dict(stamp=s, command=cmd, data=list(map(json.loads,raw.splitlines())))), file=f)
PY
