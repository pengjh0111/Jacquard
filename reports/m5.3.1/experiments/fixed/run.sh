#!/usr/bin/env bash
set -euo pipefail
: "${CLAIMS:?fresh completed worker run}" "${OUT:?new scratch path}" "${CUDA_VISIBLE_DEVICES:?one idle GPU}"
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/tests/e2e"
exec timeout --kill-after=10s 6m python -u "$(dirname "$0")/control.py" "$CLAIMS" "$OUT"
