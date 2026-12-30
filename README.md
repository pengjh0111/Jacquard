<p align="center">
  <img src="docs/assets/jacquard.svg" alt="A woven J" width="104" height="104">
</p>
<h1 align="center">Jacquard</h1>

Jacquard compiles one Mixture-of-Experts layer for expert-parallel inference.
The caller supplies BF16 activations, expert IDs and routing weights. The compiler
schedules warps inside a single persistent CUDA kernel.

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
python scripts/check_env.py
scripts/check.sh
```

The environment check needs at least two idle NVLink peers. On a shared host,
select idle GPUs using CUDA_VISIBLE_DEVICES. Keep the Qwen configuration,
index and layer-zero shards, plus the GLM configuration and safetensors headers.

## Run a BF16 checkpoint

```python
import jacquard as jq

spec, load = jq.from_checkpoint(path, layer=0, ranks=1)
artifact = jq.compile(spec, gpu="sm90")
engine = jq.Engine(artifact, device=0)
engine.set_layer(0, load(rank=0))
y = engine.forward(0, x, topk_ids, topk_weights)
```

Use contiguous CUDA tensors on the engine stream. Inputs have shapes
`[tokens, hidden]` (BF16) and `[tokens, top_k]` (int32 IDs and float32 weights).
IDs must be valid expert indices. The output has the shape and dtype of `x`.
Pass `schedule=path` to compile a custom warp schedule.

Single-rank BF16 routed layers run on sm90. For a Qwen FP8 checkpoint,
[the layer test](tests/e2e/test_layer.py) explicitly restores BF16 weights.
Qwen3-MoE and GLM-4.5-Air FP8 layers support multi-rank lowering and schedule
checks with `link="nvlink"`. Emission reports missing leaf operations.
The sm100 description supports IR checks. See [the design](docs/design.md).
