#!/bin/bash
# Use the final code revision as cwd. Keep this script in the report checkout.
set -euo pipefail
folder=$(cd "$(dirname "$0")" && pwd)
test -z "$(git status --porcelain)"
: "${JQ_RESULTS:?Use an empty directory outside the checkout}"
bash "$folder/E1/run.sh"
bash "$folder/E2/run.sh"
# E6 uses a separate clean build of exactly the same commit.
(
  cd "${JQ_VERIFY:?Clean worktree for the final verification}"
  export PATH="${JQ_VERIFY_ENV:?Separate virtual environment}/bin:$PATH"
  bash "$folder/E6/run.sh"
  bash "$folder/E3/service.sh"
  bash "$folder/E4/counters.sh" || grep -q ERR_NVGPUCTRPERM "$JQ_RESULTS/E4/counters.log"
)
python "$folder/registers.py" "$JQ_RESULTS"
python "$folder/results.py" "$JQ_RESULTS"
