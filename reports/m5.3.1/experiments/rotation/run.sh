#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."
export PYTHONPATH=reports/m5.3.1/experiments
python -O -m rotation.read "$@"
