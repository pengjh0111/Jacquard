<p align="center">
  <img src="docs/assets/jacquard.svg" alt="A woven J" width="104" height="104">
</p>
<h1 align="center">Jacquard</h1>
<p align="center"><strong>One mixture-of-experts layer in one persistent CUDA kernel.</strong></p>
<p align="center">
  <a href="docs/plan/technical_plan_v4.md">Technical plan</a> ·
  <a href="docs/plan/todo_v4.md">Roadmap</a> ·
  <a href="docs/serving.md">Serving</a> ·
  <a href="reports/m5.1/REPORT.md">M5.1 report</a> ·
  <a href="reports/m5.1/experiments/E1/results.md">Benchmarks</a>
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

Jacquard makes three scheduling decisions on the GPU. Each SM uses
the expert counts to divide the gate/up and down projections separately.
A *lease* covers consecutive matrix tiles of one expert and projection,
or a run of pages within a single tile. Its owner can change until
a worker reserves the input buffers and wins the right to issue it.

![Eight tokens visit four experts six, five, three and two times. The controller transfers a lease before issue. A worker checks dependencies and reserves the full window before starting a fragment.](docs/assets/scheduling.svg)

| When | Who decides | Decision |
|---|---|---|
| After top-k | Every streaming multiprocessor (SM) | Derive the same two ownership maps from the counts and measured service costs. |
| As workers report progress | An optional control thread block (CTA) | Move unissued leases to a worker predicted to finish earlier. |
| Between fragments | A warp or a group of cooperating warps | Choose the earliest ready work that fits the current register and buffer limits. |

Once a fragment starts, it reuses a window in shared memory. An executor
or a helper warp loads the next weight and activation pages while earlier
matrix operations finish. The scheduler stays out of the page loop.
For a down projection, the worker checks that every required hidden row
is ready before issue. The final contributor sums the BF16 choice slots
in top-k order using FP32.

## From a layer to a kernel

1. **Describe the layer.** Start from a [layer specification](specs),
   a `JqMoEBlock` or a PyTorch export.
2. **Compile.** Four [MLIR dialects](compiler/include/jq/Dialect) describe
   the graph, tiles, warp operations and scheduled memory layout.
   The driver probes register use with ptxas. A cost model ranks legal
   layouts using [device measurements](docs/calibration.md). The compiler
   emits CUDA C++ that instantiates [jq-lib](lib/jq).
3. **Run and inspect.** The [Python engine](python/jacquard/runtime.py)
   binds packed weights, reuses workspace and supports CUDA graph replay.
   Inspect the resolved schedule, export a device plan or record a trace.

## What the measurements show

The [M5.1 evaluation](reports/m5.1/REPORT.md) covers five BF16 workloads,
four routing distributions and 15 input lengths on one NVIDIA H800.
Each point uses the fastest admitted CUDA Graph baseline for that input.
The [per-point table](reports/m5.1/experiments/E1/results.md) also compares
against [M5](reports/m5/REPORT.md) measured in the same campaign.
M5.1 ran **7.07× faster than M5** by geometric mean. The fastest
external graph still won all 300 comparisons. The [gap analysis](reports/m5.1/REPORT.md#gap-analysis)
covers worker imbalance, scheduling overhead and the remaining unexplained time.

[Worker timelines](reports/m5.1/experiments/E4/results.md) show how
the two projections overlap. [Ablations](reports/m5.1/experiments/E2/results.md)
isolate changes to the schedule. See [correctness and instrumentation](reports/m5.1/experiments/E6/results.md)
for the numerical tests, replay checks and diagnostic costs.

Expert parallelism, low-bit formats and framework integration remain
outside this release.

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
