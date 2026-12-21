#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?completed vLLM smoke}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}"
driver=$(cd "$(dirname "$0")" && pwd)
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "$(cat "$OUT/commit")"
cd "$OUT"
export JQ_VLLM=1 JQ_READ_ONLY=1 VLLM_PLUGINS=jacquard
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME="$OUT/cache"
export OMP_NUM_THREADS=2 VLLM_ENABLE_V1_MULTIPROCESSING=1
python "$driver/client.py"
