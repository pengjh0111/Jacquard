#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?fresh output directory}" "${CUDA_VISIBLE_DEVICES:?idle device}"
mkdir "$OUT"
PYTHONPATH=bench:tests python -u "$(dirname "$0")/record.py" "$OUT"
