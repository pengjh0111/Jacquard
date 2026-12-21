#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?completed admission builds}"
driver=$(cd "$(dirname "$0")" && pwd)
test -z "$(git status --porcelain)"
export PYTHONPATH="$PWD/bench"
python "$driver/extract.py"
