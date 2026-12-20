#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=bench python "$(dirname "$0")/packing.py"
