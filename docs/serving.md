# Serving Qwen3 MoE on one GPU

The worker plugin targets **vLLM 0.11.0** and BF16 Qwen3 MoE with
SiLU gating, softmax top-k, one local rank and one homogeneous MoE
block per layer. The framework computes the gate and selects experts.
Jacquard performs both projections, applies each weight once and
returns the final combined tensor. The plugin uses the vLLM general
plugin entry point and the out-of-tree unquantized method hook.

## Install and start

Use a separate environment with the matching Python, Torch and CUDA ABI.
The tested stack uses Python 3.10, Torch 2.8.0+cu128, Transformers 4.57.1
and a Hopper GPU with a local calibration. Install the matching local
wheel without changing dependencies. Set MODEL to a local checkpoint
with a tokenizer. This example bounds prefill, mixed batches, profiling
and decode to the same capacity.

```sh
python -m pip install --no-index --no-deps /path/to/jacquard-0.1.0-*.whl
export CUDA_VISIBLE_DEVICES=0 JQ_VLLM=1 HF_HUB_OFFLINE=1
vllm serve "$MODEL" --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 1024 --max-num-seqs 4 --max-num-batched-tokens 1024
```

Use a fresh worker with `unset JQ_VLLM` to disable the plugin. If
`VLLM_PLUGINS` restricts discovery, include `jacquard` in its list.
Never load the plugin in a baseline process. General plugin discovery
leaves CUDA uninitialized. The first layer prepares the executable
during weight loading. All subsequent layers share it. To require an
existing cache entry, set `JQ_READ_ONLY=1` before starting the worker.

An offline example with the same capacity follows.

```python
import os
from vllm import LLM, SamplingParams

llm = LLM(model=os.environ["MODEL"], dtype="bfloat16", tensor_parallel_size=1,
          max_model_len=1024, max_num_seqs=4, max_num_batched_tokens=1024)
for output in llm.generate(["The capital of Canada is"], SamplingParams(temperature=0, max_tokens=8)):
    print(output.outputs[0].text)
```

These commands require compatible local weights. The measured smoke
uses a locally generated two-layer model and token IDs. To repeat it
from a clean installation with Nsight Systems on PATH, run

```sh
export CUDA_VISIBLE_DEVICES=0 OUT=$(mktemp -d)
bash reports/m5.2/experiments/vllm/run.sh
```

The driver builds a deterministic checkpoint, runs the real loader in
eager and worker processes, captures graph nodes with the plugin on and
off and checks the two loaded layers. See the [measurement report](../reports/m5.2/REPORT.md)
for accuracy and generation differences. A service with real checkpoint
weights has yet to be measured.

## Build and prepare

For a local build, follow [the build instructions](../README.md) with
the pinned LLVM, MLIR and CUTLASS submodules, a CUDA toolkit with
sm_90a support, an ABI-compatible C++ toolchain and Torch installed.

```sh
scripts/build_llvm.sh
scripts/build.sh
python -m pip wheel --no-deps --no-build-isolation . -w /tmp/jq-wheels
```

The package includes jq-compile, registry, headers, runtime extension and
installed profiles. On a new device, [collect a local profile](calibration.md)
before rebuilding the wheel. A cache miss requires nvcc and CUDA tools
during preparation. A cache hit loads the cubin and tables without running
nvcc or building LLVM. Keep the same installed wheel and environment.
Use a trusted local cache at `$XDG_CACHE_HOME/jacquard/layers` or
`~/.cache/jacquard/layers`. Spec, device resources, target, calibration,
compiler inputs, native ABI, Torch, CUDA and schedule changes select a
different directory. A mismatched or corrupt entry fails explicitly in
read-only mode. Prepare in a writable worker before starting replicas.

The same API works outside vLLM. Build one spec per routing contract
with the maximum padded capacity required by the caller.

```python
import jacquard as jq

def bind(spec, weights, device=0):
    artifact = jq.prepare(spec, device)
    engine = jq.Engine(artifact, device, num_layers=len(weights))
    for layer, tensors in enumerate(weights):
        engine.set_layer(layer, tensors)
    return engine

def internal(engine, layer, x, valid):
    return engine.forward(layer, x, valid_tokens=valid)

def external(engine, layer, x, ids, weights, valid):
    return engine.forward_routed(layer, x, topk_ids=ids, topk_weights=weights,
                                 valid_tokens=valid)
```

Pass contiguous aligned BF16 hidden states of shape [Bpad,H], int32
IDs and FP32 weights of shape [Bpad,k], and a one-element int32 prefix
length in [0,Bpad] on the same CUDA device. A dropped choice uses -1.
IDs of live choices must be distinct and in range. Invalid inputs
trigger a device trap before appending to token lists and can require
worker restart. External supplies the final routing weights. Internal
owns gate weights and returns IDs and weights alongside the output.
For a nonempty vLLM invocation the adapter processes every physical row,
including graph padding. It has no request mask input. Only independent
rows whose padding outputs can be discarded are supported.

Bind logical [E,2I,H] gate then up and contiguous [E,H,I] down.
The packer interleaves gate/up once. The worker drops the old gate/up
reference and keeps the down allocation alive. Hold engines, graph
arguments and weights until all replays complete. Use one Engine per
concurrent stream or graph domain and serialize schedule updates with
outstanding work. The host mutex alone does not order asynchronous GPU
execution. Recreate the worker and recapture graphs after weight changes.

Use only the single-domain local path. Quantization, CPU offload, shared
experts in the plugin, sleep, reload, custom scoring, preweighted inputs,
non-prefix masks, unreduced per-expert results and distributed execution
are unsupported. Configurations bypassing the unquantized method hook
are outside this plugin's registration boundary. Check the bound layer
count and GPU trace on a new deployment.

## M5.3 fixed execution

Rebuild the local wheel and regenerate prepared artifacts after the
Heddle migration. A read-only deployment needs an exact match for
the current compiler, installed registry, headers, calibration, target
device and schedule. The Python entry points and plugin name are
unchanged. The default v7 plan uses direct ownership. To exercise
migration, borrowing or automatic mode changes, request
`{"compile": {"dispatch": "queue"}}` at compile time. A runtime update
cannot change the compiled dispatch kind.

The M5.3 installed-wheel check uses vLLM 0.11.0, EP1 and a local
synthetic two-layer BF16 Qwen3 MoE. The framework performs the gate
and passes the selected weights and IDs to the routed op. It receives
a single weighted output per token. This interface cannot substitute
for an unreduced per-expert result. The check includes eager, spawned
worker, captured graph, plugin-off and fixed-prefix runs. A tied
next-token score in the synthetic test changes a greedy continuation.
See `reports/m5.3/REPORT.md` for the exact boundary and measurement.
