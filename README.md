<p align="center">
  <img src="docs/assets/jacquard.svg" alt="A woven J" width="104" height="104">
</p>
<h1 align="center">Jacquard</h1>

Jacquard compiles one expert-parallel MoE layer into a single persistent CUDA kernel.

## Build and check
Use Python 3.10+, PyTorch 2.6+ with the same CUDA major version as nvcc,
CUDA 12.9+, a supported GCC 13+, CMake 3.28+, Ninja and clang-format.
Install scikit-build-core in the active Python environment.

```bash
git submodule update --init --recursive
scripts/build_llvm.sh
scripts/build.sh
export JQ_QWEN3_30B_A3B_PATH=/models/Qwen3-30B-A3B-FP8
export JQ_GLM_4_5_AIR_PATH=/models/GLM-4.5-Air-FP8
export TORCH_SYMM_MEM_DISABLE_MULTICAST=1
python scripts/check_env.py
scripts/check.sh
```

Select idle NVLink peers with `CUDA_VISIBLE_DEVICES`. The tests need at least
two GPUs, checkpoint configs and indices, Qwen layer 0 and GLM layer 1 weights.
The environment check also reads the GLM safetensors headers.

## FP8 on one GPU
```python
import os
import jacquard as jq

path = os.environ["JQ_QWEN3_30B_A3B_PATH"]
spec, load = jq.from_checkpoint(path, layer=0, ranks=1)
engine = jq.Engine(jq.compile(spec, gpu="sm90"))
engine.set_layer(0, load(rank=0))
y = engine.forward(0, x, topk_ids, topk_weights)
```

## FP8 on multiple GPUs
Use one process per GPU. Set the current CUDA device and initialize
`torch.distributed` first. Use the same imports and checkpoint path as above.

```python
import torch.distributed as dist

group = dist.group.WORLD
spec, load = jq.from_checkpoint(path, layer=0, ranks=group.size())
artifact = jq.compile(spec, gpu="sm90", link="nvlink", tile="64x256")
engine = jq.Engine(artifact, group=group)
engine.set_layer(0, load(rank=group.rank()))
y = engine.forward(0, x, topk_ids, topk_weights)
```

Every rank calls forward in order, even with zero tokens. On the engine stream,
pass contiguous CUDA tensors of shape [tokens, hidden] (BF16) and [tokens, top_k]
(int32 IDs and float32 weights). Output matches the input shape and dtype.
sm90 runs single-GPU BF16 and single- or multi-GPU FP8 (64x256 or 128x256).
sm100 supports IR checks only. See [the design](docs/design.md).
