#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$0")
bin=$(mktemp)
trap 'rm -f "$bin"' EXIT
nvcc -std=c++20 -O3 -arch=sm_90a --expt-relaxed-constexpr -Itests/lib -Ilib -Ithird_party/cutlass/include "$here/compare.cu" -o "$bin"
PYTHONPATH="bench:${PYTHONPATH:-}" python - "$bin" "$0" <<'PY'
import json,os,subprocess,sys,torch
from pathlib import Path
from jqbench.env import require_idle,stamp
device=int(os.environ.get('JQ_BENCH_DEVICE','0'))
require_idle(device)
torch.cuda.set_device(device)
meta=stamp()
meta.update(command=sys.argv[2])
assert not meta['dirty']
data=subprocess.check_output([sys.argv[1]],env=os.environ|dict(JQ_TEST_DEVICE=str(device)),text=True)
keys="bucket experts distribution commands fills mismatched_workers".split()
rows=[dict(zip(keys,map(int,line.split()),strict=True)) for line in data.splitlines()]
out=Path(os.environ.get('JQ_RESULTS','reports/m4.5/results'))/'plan_migration.json'
out.parent.mkdir(exist_ok=True,parents=True)
out.write_text(json.dumps(dict(stamp=meta,baseline="27c3cf2",rows=rows),indent=2)+"\n")
assert all(not r['mismatched_workers'] for r in rows)
PY
