#!/usr/bin/env bash
# vLLM 0.11 parses CUDA_VISIBLE_DEVICES as a comma-separated list of integers.
# An isolated child verifies that its ordinal selects the supervised UUID.
set -euo pipefail
expected=${CUDA_VISIBLE_DEVICES:?expected the monitored UUID}
[[ "$expected" == GPU-* && "$expected" != *,* && $# -gt 0 ]]
ordinal=$(nvidia-smi -i "$expected" --query-gpu=index --format=csv,noheader,nounits)
[[ "$ordinal" =~ ^[0-9]+$ ]]
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$ordinal"
python - "$expected" <<'PY'
import sys
import torch
if torch.cuda.device_count() != 1:
    raise SystemExit("device selector must expose exactly one device")
observed = "GPU-" + str(torch.cuda.get_device_properties(0).uuid)
if observed != sys.argv[1]:
    raise SystemExit(f"device selector expected {sys.argv[1]}, resolved {observed}")
print(f"Verified ordinal for {observed}", flush=True)
PY
exec "$@"
