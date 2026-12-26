#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?one idle device}" "${OUT:?fresh scratch directory}" "${JQ_CACHE:?919 canonical data}"
test -z "$(git status --porcelain)"
unset JQ_VLLM VLLM_PLUGINS
export PYTHONPATH="$PWD/bench"
mkdir -p "$OUT"
d=$(cd "$(dirname "$0")" && pwd)
nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --export=sqlite \
    -o "$OUT/regions" "${SGLANG_PYTHON:-/workspace/llm-stack/envs/sglang/bin/python}" "$d/profile_peer.py"
python "$d/decode.py" "$OUT"
