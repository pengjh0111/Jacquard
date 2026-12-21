#!/bin/bash
set -euo pipefail
test -z "$(git status --porcelain)"
out="${JQ_RESULTS:?Out-of-tree output}/E4"
mkdir -p "$out"
# Check counter access before requesting a full application replay.
cmd=(ncu --launch-count 1 --metrics dram__bytes_read.sum,lts__t_bytes.sum build/tests/lib/test_combine_unit)
{
    git rev-parse HEAD
    echo "dirty=false"
    printf '%q ' "${cmd[@]}"
    echo
    "${cmd[@]}"
} >"$out/counters.log" 2>&1
