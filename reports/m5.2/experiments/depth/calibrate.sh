#!/usr/bin/env bash
set -euo pipefail
: "${PATCHED:?absolute directory from prepare.sh}" "${JQ_DIAG:?scratch}" "${CUDA_VISIBLE_DEVICES:?one GPU}"
test -z "$(git status --porcelain)"
driver=$(cd "$(dirname "$0")" && pwd)
(cd "$PATCHED"; git apply "$driver/steps.patch"; cmake --build build --target p10_step --parallel 4)
cp calibration/*.json "$JQ_DIAG/step.json"
PYTHONPATH="$PATCHED/bench" python - "$PATCHED" <<'PY'
import os,sys
from pathlib import Path
from calibrate import jqcalibrate as cal
cal.BIN=Path(sys.argv[1])/"build/bench/probe"
sys.argv=["jq-calibrate","--device","0","--groups","step","--out",os.environ["JQ_DIAG"]+"/step.json"]
cal.main()
PY
python - <<'PY'
import os,json,gzip
from pathlib import Path
root=Path(os.environ["JQ_DIAG"])
record=json.loads((root/"raw/calibration_step.json").read_text())
record["stamp"]["patch"]="experiments/depth/steps.patch"
with gzip.open(root/"steps.json.gz","wt") as f:
    json.dump(record,f)
PY
