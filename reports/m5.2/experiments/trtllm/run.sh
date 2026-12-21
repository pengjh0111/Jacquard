#!/usr/bin/env bash
set -euo pipefail
test -z "$(git status --porcelain)"
python "$(dirname "$0")/probe.py"
