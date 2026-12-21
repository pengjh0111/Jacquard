#!/usr/bin/env bash
set -euo pipefail
: "${JQ_DIAG:?completed sweep}"
driver=$(cd "$(dirname "$0")" && pwd)
test -z "$(git status --porcelain)"
python "$driver/extract.py"
