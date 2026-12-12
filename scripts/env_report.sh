#!/usr/bin/env bash
set -euo pipefail
echo '== Git =='
git rev-parse HEAD
printf 'Uncommitted changes: '
git status --porcelain | wc -l
echo '== GPUs =='
nvidia-smi --query-gpu=index,name,driver_version,memory.total,clocks.max.sm,clocks.max.memory,power.limit --format=csv
echo '== Compute processes =='
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
echo '== CUDA Toolkit =='
nvcc --version | tail -2
echo '== Python =='
python - <<'PY'
import platform
import numpy
import torch
import transformers

print("Python:", platform.python_version())
print("torch:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("numpy:", numpy.__version__)
print("transformers:", transformers.__version__)
try:
    import vllm
except ImportError:
    print("vllm: not installed")
else:
    print("vllm:", vllm.__version__)
PY
echo '== Host =='
uname -r
LC_ALL=C lscpu | grep '^Model name'
