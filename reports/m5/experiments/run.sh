#!/usr/bin/env bash
# Invoke this script by absolute path while at the dc7dd69 worktree root.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
test "$(git rev-parse HEAD)" = "$(git rev-parse dc7dd69)"
bash "$here/E6/run.sh"
bash "$here/E1/run.sh"
bash "$here/E2/run.sh" --workloads W1 W5
bash "$here/E2/run.sh" --workloads W2 W3 W4
bash "$here/E2/packing.sh"
python "$here/E2/packing_results.py" "$JQ_RESULTS"
bash "$here/E3/selection.sh"
bash "$here/E5/run.sh"
