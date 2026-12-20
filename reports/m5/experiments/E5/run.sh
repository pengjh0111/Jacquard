#!/usr/bin/env bash
# Reuse the matched diagnostic calls for worker and layer errors.
set -euo pipefail
python "$(dirname "$0")/fits.py"
bash "$(dirname "$0")/../E4/run.sh"
