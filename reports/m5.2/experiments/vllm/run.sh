#!/usr/bin/env bash
# Run in the separate vLLM 0.11.0 environment with a local Jacquard wheel.
set -euo pipefail
: "${OUT:?fresh absolute scratch directory}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}"
driver=$(cd "$(dirname "$0")" && pwd)
test -z "$(git status --porcelain)"
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/commit"
cd "$OUT"
export VLLM_PLUGINS=jacquard HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
export XDG_CACHE_HOME="$OUT/cache" VLLM_ENABLE_V1_MULTIPROCESSING=0 JQ_VLLM=1
python "$driver/smoke.py" "$OUT/model" create
python "$driver/smoke.py" "$OUT/model" eager > eager.log 2>&1
export JQ_READ_ONLY=1
VLLM_ENABLE_V1_MULTIPROCESSING=1 python "$driver/smoke.py" "$OUT/model" eager > worker.log 2>&1
for JQ_VLLM in 1 0; do
    nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
        --export=sqlite -o "run$JQ_VLLM" python "$driver/smoke.py" "$OUT/model" graph \
        > "run$JQ_VLLM.log" 2>&1
done
python "$driver/extract.py"
JQ_VLLM=1 python "$driver/verify.py" > verify.log 2>&1
