#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?service/run.sh output}" "${CUDA_VISIBLE_DEVICES:?same GPU}"
test -z "$(git status --porcelain)"
test "$(cat "$OUT/commit")" = "$(git rev-parse HEAD)"
export VLLM_PLUGINS=jacquard HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
export XDG_CACHE_HOME="$OUT/cache" VLLM_ENABLE_V1_MULTIPROCESSING=0 JQ_READ_ONLY=1
unset PYTHONPATH
d=$(cd "$(dirname "$0")" && pwd)
cd "$OUT"
for JQ_VLLM in 1 0; do
    export JQ_VLLM
    "$OUT/service/bin/python" "$d/prefix.py" "$OUT" > "prefix-$JQ_VLLM.log" 2>&1
done
