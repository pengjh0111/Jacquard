#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH="$PWD/bench" python "$(dirname "$0")/rebuild.py"
