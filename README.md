<p align="center">
  <img src="docs/assets/jacquard.svg" alt="A woven J" width="104" height="104">
</p>
<h1 align="center">Jacquard</h1>
<p align="center"><strong>One mixture-of-experts layer in one persistent CUDA kernel.</strong></p>
<p align="center">
  <a href="docs/plan/technical_plan_v4.md">Technical plan</a> ·
  <a href="docs/plan/todo_v4.md">Roadmap</a> ·
  <a href="reports/m5/REPORT.md">M5 report</a> ·
  <a href="reports/m5/experiments/E1/results.md">Benchmarks</a>
</p>

Jacquard is a research compiler for **MoE decoding on NVIDIA Hopper**.
It fuses routing, top-k selection, routed and optional shared experts,
and the weighted sum in a single GPU launch. You can also supply expert
IDs and weights directly to measure the expert computation in isolation.

## Why schedule after routing?

Take eight tokens that each choose two of four experts. One decode step
might send **4, 4, 4, 4** tokens to the experts. The next might send
**8, 8, 0, 0**. Both steps have 16 assignments. The second reads only
two sets of expert weights and reuses each set twice as much.

The **v4 scheduler** uses those counts to decide
how to load activations and divide work. A *lease* is a contiguous range
of matrix work for one expert, projection and token block. It can change
owners until its first weight page is issued.

![Eight tokens visit four experts six, five, three and two times. A controller moves an unstarted lease from SM A to SM B. Local workers can run a matrix chain once both inputs are loaded.](docs/assets/scheduling.svg)

| When | Who decides | Decision |
|---|---|---|
| After top-k | Each streaming multiprocessor (SM) | Derive the same initial ownership map from expert counts and expand local leases. |
| As SMs report progress | A dedicated thread block (CTA) | Move unstarted leases if the predicted completion time improves. |
| When an executor is free | A local warp or group of four warps | Pick ready work that fits its register budget and available page slots. |

A single thread can issue a weight transfer. Four warps cooperate on a
matrix multiply chain. The compiler supplies the legal variants and cost
tables. The device can then choose between streaming activation rows,
reusing them across row blocks, keeping them in shared memory or packing
them for contiguous transfers. Split results are combined in a fixed
order so that moving work preserves the arithmetic.

## From a layer to a kernel

1. **Describe the layer.** Start from a [layer specification](specs),
   a `JqMoEBlock` or a PyTorch export.
2. **Compile.** Four [MLIR dialects](compiler/include/jq/Dialect) describe
   the graph, tiles, warp operations and scheduled memory layout.
   The compiler emits CUDA C++ that instantiates [jq-lib](lib/jq).
3. **Run and inspect.** The [Python engine](python/jacquard/runtime.py)
   binds packed weights, reuses workspace and supports CUDA graph replay.
   Inspect the resolved schedule, export a device plan or record a trace.

## What the measurements show

The [M5 evaluation](reports/m5/REPORT.md) covers five BF16 workloads,
four routing distributions and 15 input lengths on a single H800.
The worker implementation passes the controller, replay and width
invariance tests. **It misses the latency targets.** At 1,024 tokens
on W1, the [controlled experiment](reports/m5/experiments/E2/packing.md)
shows that packing activation rows can cost more than it saves.
The [timelines](reports/m5/experiments/E4/results.md) show where workers
wait for other work to finish.

See [the comparison table](reports/m5/experiments/E1/results.md)
for per-case timings and the [M4.6 report](reports/m4.6/REPORT.md)
for the earlier execution model. Expert parallelism, low-bit formats
and framework integration remain outside this release.

## Build and test

Use Linux x86-64, CUDA 12.4+, GCC 11–13, CMake 3.28+, Ninja and Python
3.10+. Activate an environment with CUDA-enabled PyTorch 2.6+, NumPy
1.26+, PyYAML 6.0+, scikit-build-core 0.10+ and clang-format. The check
script installs the pinned development dependencies without build isolation.

```sh
git submodule update --init --recursive
scripts/build_llvm.sh
scripts/check.sh
```

Use `scripts/build_llvm.sh --force` after changing the pinned LLVM revision.
GPU tests default to `cuda:0`. Set `JQ_TEST_DEVICE` to change devices or
`JQ_QWEN3_30B_A3B_PATH` to include the optional local checkpoint test.
Compilation requires a matching [device calibration](docs/calibration.md).
Pass a custom profile with `jacquard.compile(spec, calibration=path)`.

## Run one layer

From the repository root, run a small BF16 layer with random weights.
The example needs a calibrated GPU and no checkpoint.

```python
import torch
import jacquard as jq
from jacquard.runtime import weights_from_block

spec = jq.MoESpec.from_json("specs/synthetic.json")
block = jq.JqMoEBlock.random(spec, device="cuda:0", seed=7)
artifact = jq.compile(spec)
engine = jq.Engine(artifact)
engine.set_layer(0, weights_from_block(block, artifact.manifest))

x = torch.randn(17, spec.hidden, device="cuda:0", dtype=torch.bfloat16)
valid = torch.tensor([len(x)], device=x.device, dtype=torch.int32)
y, ids, weights = engine.forward(0, x, valid)
print(y.shape, ids.shape, weights.shape)
```

See the [implementation notes](docs/design.md), [schedule reference](docs/schedule.md)
and [benchmark protocol](docs/benchmarking.md) for details.
