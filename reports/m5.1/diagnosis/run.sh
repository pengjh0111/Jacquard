#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
for i in {1..11}; do "D$i/run.sh"; done
python report.py
