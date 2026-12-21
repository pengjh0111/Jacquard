#!/bin/bash
set -euo pipefail
test -z "$(git status --porcelain)"
dir=$(dirname "$0")
out=${JQ_RESULTS:?Out-of-tree output}
mkdir -p "$out/E6"
test ! -d build
{ git rev-parse HEAD; scripts/check.sh; } >"$out/check.log" 2>&1
cp build/schedule-coverage.json "$out/coverage.json"
{
  git rev-parse HEAD
  git status --porcelain
  echo 'ctest --test-dir build/tests/lib -V -R test_combine_unit'
  ctest --test-dir build/tests/lib -V -R test_combine_unit
} >"$out/E6/combine.log" 2>&1
PYTHONPATH=bench python "$dir/sass.py" "$out/artifacts/W1/external/default/production/kernel.cubin" "$out/E6/loops.sass"
