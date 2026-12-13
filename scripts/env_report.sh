#!/usr/bin/env bash
set -euo pipefail
echo '== Git =='
git rev-parse HEAD
printf 'Uncommitted changes: '
git status --porcelain | wc -l
echo '== GPUs =='
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.memory,power.limit,persistence_mode,mig.mode.current,ecc.mode.current --format=csv
echo '== Compute processes =='
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
echo '== CUDA Toolkit =='
nvcc --version | tail -2
echo '== Python =='
python - <<'PY'
import ctypes
import platform
import numpy
import torch
import transformers

print("Python:", platform.python_version())
print("torch:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
version = ctypes.c_int()
if ctypes.CDLL("libcudart.so").cudaRuntimeGetVersion(ctypes.byref(version)):
    raise RuntimeError("cudaRuntimeGetVersion failed")
print("CUDA runtime:", version.value)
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
echo '== Profiling =='
ncu --version
grep RmProfilingAdminOnly /proc/driver/nvidia/params
ncu --query-metrics --devices "${JQ_BENCH_DEVICE:-0}" 2>&1 | head -c 900 || true
