#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?completed vLLM smoke}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}"
driver=$(cd "$(dirname "$0")" && pwd)
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "$(cat "$OUT/commit")"
cd "$OUT"
export JQ_READ_ONLY=1 VLLM_PLUGINS=jacquard
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME="$OUT/cache"
export OMP_NUM_THREADS=2 VLLM_ENABLE_V1_MULTIPROCESSING=1
for arm in A0 B0 B1 A1;do
    export JQ_STREAM_ARM="$arm" JQ_VLLM=0
    if [[ "$arm" == B* ]];then export JQ_VLLM=1;fi
    python "$driver/../serve/client.py"
    sleep 5
done
cat stream-{A0,B0,B1,A1}.json | gzip -c >stream.jsonl.gz
