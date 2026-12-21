#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?completed installed vLLM smoke}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}"
driver=$(cd "$(dirname "$0")" && pwd)
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "$(cat "$OUT/commit")"
cd "$OUT"
export VLLM_PLUGINS=jacquard HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
export XDG_CACHE_HOME="$OUT/cache" VLLM_ENABLE_V1_MULTIPROCESSING=0 JQ_READ_ONLY=1
for arm in A0 B0 B1 A1;do
    export JQ_VLLM=0
    if [[ "$arm" == B* ]];then export JQ_VLLM=1;fi
    python "$driver/compare.py" "$arm" > "block$arm.log" 2>&1
done
cat block-{A0,B0,B1,A1}.json | gzip -c >block.jsonl.gz
