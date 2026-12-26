#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?one GPU}" "${OUT:?fresh scratch path}"
test -z "$(git status --porcelain)"
mkdir -p "$OUT"
exec > "$OUT/sanitizer.log" 2>&1
echo "command=bash reports/m5.3/experiments/safety/run.sh commit=$(git rev-parse HEAD) dirty=false"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,name,driver_version --format=csv
compute-sanitizer --version
for test in page_pool issue combine_unit last_arrival; do
   echo "compute-sanitizer --tool memcheck --error-exitcode 32 build/tests/lib/test_$test"
   timeout 300 compute-sanitizer --tool memcheck --error-exitcode 32 "build/tests/lib/test_$test"
done
