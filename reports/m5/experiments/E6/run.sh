#!/usr/bin/env bash
# Use a clean worktree with no build directory at the production revision.
set -euo pipefail
test -z "$(git status --porcelain)"
test ! -e build
out=${JQ_RESULTS:?Out-of-tree results directory}
mkdir -p "$out"
git rev-parse HEAD >"$out/check.log"
scripts/check.sh 2>&1 | sed -E 's/\x1B\[[0-9;]*[mK]//g' >>"$out/check.log"
cp build/schedule-coverage.json "$out/coverage.json"
python "$(dirname "$0")/audit.py" >"$out/audit.md"
