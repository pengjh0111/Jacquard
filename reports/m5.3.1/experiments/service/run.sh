#!/usr/bin/env bash
# Keep the original uninstrumented runs independent of the copy diagnostics.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."
: "${OUT:?new absolute directory outside the repository}" "${CUDA_VISIBLE_DEVICES:?one idle GPU}"
test -z "$(git status --porcelain)"
test -z "${PYTHONOPTIMIZE:-}"
command -v nsys >/dev/null
PYTHONPATH=bench python - "$OUT" <<'PY'
import sys
from pathlib import Path
from jqbench.env import require_idle
p=Path(sys.argv[1])
if not p.is_absolute() or p.exists() or p.resolve().is_relative_to(Path.cwd()):
    raise ValueError("service OUT must be new, absolute and outside the source tree")
require_idle(0)
PY
d="$PWD/reports/m5.3.1/experiments/service"
mkdir -p "$OUT"
timeout --kill-after=30s 1200 bash reports/m5.3/experiments/service/run.sh
timeout --kill-after=30s 600 bash reports/m5.3/experiments/service/prefix.sh
(
    export VLLM_PLUGINS=jacquard HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
    export XDG_CACHE_HOME="$OUT/cache" VLLM_ENABLE_V1_MULTIPROCESSING=0 JQ_READ_ONLY=1
    unset PYTHONPATH
    cd "$OUT"
    for step in pref dec; do
        args=()
        if [[ "$step" == dec ]]; then args+=(--decode); fi
        for mode in graph eager; do
            for JQ_VLLM in 1 0; do
                export JQ_VLLM
                name="$step-$mode-$JQ_VLLM"
                timeout --kill-after=30s 300 "$OUT/service/bin/python" "$d/prefix_layers.py" \
                  --root "$OUT" --mode "$mode" "${args[@]}" --out "$OUT/$name.pt" > "$name.log" 2>&1
            done
        done
    done
)
PYTHONPATH=bench python "$d/audit.py" "$OUT" "$OUT/service.json.xz"
bash "$d/../verify.sh" --service "$(git rev-parse HEAD)" --results "$OUT/service.json.xz"
