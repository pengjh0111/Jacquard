#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "${JQ_NATIVE_ROOT:-$here/../../../..}"
: "${CUDA_VISIBLE_DEVICES:?one idle GPU}" "${OUT:?fresh absolute path}"
export PYTHONPATH="$PWD/bench:$PWD/tests:$here/.."
exec timeout 20m python -u "$here/observe.py" --out "$OUT"
