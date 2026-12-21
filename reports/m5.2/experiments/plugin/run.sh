#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?completed vLLM smoke}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}"
driver=$(cd "$(dirname "$0")" && pwd)
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "$(cat "$OUT/commit")"
cd "$OUT"
export VLLM_PLUGINS=jacquard JQ_VLLM=1 JQ_READ_ONLY=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
export XDG_CACHE_HOME="$OUT/cache" VLLM_ENABLE_V1_MULTIPROCESSING=0
timeout 300 python "$driver/reject.py"
