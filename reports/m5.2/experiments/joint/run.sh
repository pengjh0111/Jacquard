#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?scratch}" "${CUDA_VISIBLE_DEVICES:?one GPU}"
driver=$(cd "$(dirname "$0")" && pwd)
test -z "$(git status --porcelain)"
mkdir -p "$OUT"
patch -s -o "$OUT/service.cu" bench/probe/p16_sources.cu "$driver/k64.patch"
nvcc -O3 -std=c++20 --generate-code=arch=compute_90a,code=sm_90a -Ilib -Ithird_party/cutlass/include -Ibench/probe \
    --expt-relaxed-constexpr --expt-extended-lambda -Xptxas=-v "$OUT/service.cu" -lcuda -o "$OUT/service"
PYTHONPATH="$PWD/bench" python - <<'PY'
import gzip,json,os,subprocess
from pathlib import Path
import torch
from jqbench import env
root=Path(os.environ["OUT"])
env.require_idle(0)
stamp=env.stamp()
stamp.update(command="bash reports/m5.2/experiments/joint/run.sh",uuid=str(torch.cuda.get_device_properties(0).uuid))
text=subprocess.check_output([root/"service","grid","0","30"],text=True)
with gzip.open(root/"joint.jsonl.gz","wt") as out:
    for row in map(json.loads,text.splitlines()):
        print(json.dumps(dict(stamp=stamp,**row)),file=out)
PY
