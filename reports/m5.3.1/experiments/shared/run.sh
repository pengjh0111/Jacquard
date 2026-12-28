#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?fresh absolute scratch path}" "${CUDA_VISIBLE_DEVICES:?one idle GPU}"
runner=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
test -f bench/compare/admission.py
export PYTHONPATH="$PWD/bench:$PWD/tests" XDG_CACHE_HOME="$OUT/cache"
exec timeout --kill-after=30s 90m python -u "$runner/sweep.py" "$OUT"
