#!/bin/bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
test -z "$(git status --porcelain)"
cmake --build build --target p14_fragments p15_service
python reports/m5.1/experiments/E0/collect.py "${1:?output directory}"
python reports/m5.1/experiments/E0/analyze.py "$1"
