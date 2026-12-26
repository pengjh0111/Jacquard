#!/usr/bin/env bash
set -euo pipefail
: "${JQ_CACHE:?seed 919 data}" "${JQ_DIAG:?isolated scratch}" "${CUDA_VISIBLE_DEVICES:?one idle device}"
export PYTHONPATH="$PWD/reports/m5.2/experiments/main:$PWD/reports/m5.2/experiments/core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
d=$(cd "$(dirname "$0")" && pwd)
case "$1" in
  slice)
    python "$d/../coverage/compile_views.py"
    timeout 1600 python "$d/trials.py" slice F1,F2 ;;
  variants)
    python "$d/variants.py"
    timeout 3600 python "$d/trials.py" window,increment,hint F1,F2
    timeout 1800 python "$d/trials.py" nosplit,gather,depth0,depth2,oneprime F1 ;;
  shape)
    timeout 1800 python "$d/shape.py" ;;
  *) exit 2 ;;
esac
