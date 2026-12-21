#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?completed sweep}" "${JQ_CACHE:?seed 919 inputs}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}"
driver=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$driver/../core:$PWD/reports/m5.1/diagnosis:$PWD/bench:$PWD/tests:$PWD/reports/m5.1/experiments/E2"
export OMP_NUM_THREADS=2
test -z "$(git status --porcelain)"
mkdir -p "$JQ_DIAG/caps"
patch -s -o "$JQ_DIAG/caps/experiment.py" python/jacquard/driver.py "$driver/probes.patch"
python "$driver/regions.py"
if [[ "${JQ_BUILD_ONLY:-0}" == 0 ]]; then
    timeout 600 python -u "$driver/times.py"
fi
