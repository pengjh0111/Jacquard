#!/usr/bin/env bash
set -euo pipefail
# Run from each release tree with its own installed package.
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$here/../../../../bench:tests:${PYTHONPATH:-}"
python "$here/measure.py" "$@"
