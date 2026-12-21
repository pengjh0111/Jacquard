# Reproducing M5.2

## Offline tables

From the repository root, with Python 3.10 and NumPy, run

```sh
python reports/m5.2/rebuild.py
```

This reads the [raw archives](../results/), the original E1 table and
the M5.1 D6 simulator in this repository. It validates the key sets and
provenance, regenerates the CSVs, checks the recorded outcomes and
prints additional reductions. Start with [acceptance.csv](../results/acceptance.csv),
[release.csv](../results/release.csv) and [revisions.csv](../results/revisions.csv).
Times in these three tables are in microseconds. `ratio` in release is
best external divided by JQ on GPU 1. `pair_speedup` is old default
divided by new default on GPU 0. The historical E1 column is unpaired.
No installation, GPU, models, network or local compiler is needed for
the offline command. The performance CSVs are derived files. The
revision and command of the run that produced each input live in
the corresponding archive.

## Common measurement setup

Set E once to the absolute path of this directory in the reporting
checkout. Keep it when changing directories. Use a clean detached
checkout and a separate development environment for each measured
revision. Follow the [build instructions](../../../README.md) in each,
including the pinned LLVM and CUTLASS sources. Build with `scripts/build.sh`.
Run each driver from the root of the source under test with its own
interpreter active. All paths below are examples outside the source tree.

```sh
export E="$PWD/reports/m5.2/experiments"
export S=/tmp/jq52-repeat
mkdir -p "$S"
export JQ_CACHE="$S/inputs" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
unset JQ_VLLM VLLM_PLUGINS JQ_LAYOUT JQ_TILES_ONLY
```

Use one idle GPU per command, with identical inputs and placement within
each paired comparison. GPU numbers refer to the UUIDs in the report.
Within an isolated process device ordinal zero is the selected GPU.
Inputs are generated lazily by `bench/compare/run.py::Dataset` with
seed 919, using layer index for independent weights. Use a new input
cache for each main comparison so that `admission.pt` cannot be inherited.
The original run reused the 919 tensor files and omitted each admission
file when staging the new cache. Use the same tensors for all arms.
Expect substantial scratch space for weights, PTX, traces and plans.
Only the reduced archives are retained. The original drivers may cache
successful builds under `JQ_DIAG`. Use a fresh directory when changing
revision, toolchain or configuration.

## Full graph comparison

From 8e0a91c on GPU 1 run

```sh
CUDA_VISIBLE_DEVICES=1 JQ_CACHE="$S/release-inputs" OUT="$S/release" bash "$E/main/run.sh"
```

The driver uses the isolated environments discovered by
`bench/compare/inventory.py`. The measured vLLM, SGLang and TensorRT-LLM
interpreters were under `/workspace/llm-stack/envs/{vllm,sglang,trtllm}/bin`.
See [admission](../results/admission.csv) for the expected versions and
the archive's `stamp.versions` for module paths. Preserve the tuned
configuration files in the measured checkout. The driver saves the
environment, admission, forward and reverse graph medians, p10/p50/p90,
temperature, clocks and retries. Inspect `env.json` and the ten per-mode
JSON files before comparing a new run. Copy `main.jsonl.gz` from this
output as `release.jsonl.gz`. The other two main archives came from
6f355b2 on GPU 2 (`intermediate`) and f7595b5 on GPU 3 (`main`).
The external comparison excludes eager, failed and untuned paths.
The separate raw JQ gate and schedule are in `final_admit.jsonl.gz`.

## Reference, core and routing

In 76c16aa on GPU 0 collect the control, including the output tensors
needed for the frozen-schedule comparison. In 8e0a91c use a different
scratch directory. The v3 conversion belongs only to the report driver.

```sh
# 76c16aa
export CUDA_VISIBLE_DEVICES=0 JQ_DIAG="$S/base"
bash "$E/core/run.sh"
bash "$E/bitwise/run.sh" before

# 8e0a91c with the corresponding installation active
export CUDA_VISIBLE_DEVICES=0 JQ_DIAG="$S/final" PREVIOUS="$S/base"
bash "$E/core/run.sh"
bash "$E/replay/run.sh"
bash "$E/oracle/run.sh"
bash "$E/bitwise/run.sh" after
bash "$E/routing/run.sh"
bash "$E/revisions/run.sh"
bash "$E/boundaries/run.sh"
bash "$E/path/run.sh"
JQ_RANDOM_PLAN=1 bash "$E/path/run.sh"
for name in storage roles frames skew control opening stages opcheck withdraw; do
    bash "$E/$name/run.sh"
done
JQ_PREFIX_COMPARE=1 bash "$E/withdraw/run.sh"
JQ_DECODE_COMPARE=1 bash "$E/withdraw/run.sh"
JQ_DIAG="$S/contracts" bash "$E/contracts/run.sh"
OUT="$S/ready" bash "$E/readiness/run.sh"
```

Each core run emits `core.jsonl.gz` and `detail.jsonl.gz`, plus scratch
traces. Archive the former under its stem in the table below. The
retained details use `base0_detail`, `routed_detail` and `final_detail`.
Run `replay` after the indicated core captures. It derives compact
inputs for the historical simulator. Eligibility and errors are
recomputed offline.

| Core revision | GPU | Layout | Archive stem | Additional runs and names |
|---|---|---|---|---|
| 76c16aa | 3 | L0 | reference | reference-env.txt |
| 76c16aa | 0 | L0 | control | bitwise before |
| 0c38ec9 | 0 | L0 | opening | |
| 27a04ae | 0 | L0 | tail | |
| e89d532 | 0 | L0 | selected | |
| cdf6d75 | 0 | L0 | controlprice | |
| f7595b5 | 0 | L0 | routed | replay, roles |
| 8e0a91c | 0 | L0 | final | final_replay, final_roles, final_frames |
| 8e0a91c | 2 | L2 | mixed | mixed_replay, supply, cross |

Other drivers write their namesake files with these exceptions.
`oracle` emits `admit`, archived as `final_admit` on GPU 0. Run the
intermediate `oracle` and `frames` at f7595b5 on GPU 1 for `admit`
and `frames`. `path` emits `logical` or `random` in XZ. `control` emits
`contention`, `opening` emits `prefixes`, and the three `withdraw`
runs give `withdraw`, `entry` and `decode`. The readiness replay uses seed 5721 and writes `readiness.jsonl.gz`.
The contracts use seed 301,
the skew holdout 1373, randomized plans 21101 and op checks 2339.
The final route change and byte comparison reuses the exact GPU 0
tensors saved by `bitwise before`. The direct revision test loads
the two compatible executable artifacts into a single process.
The handoff contrast used the same procedure with `PREVIOUS` pointing
to the f7595b5 core directory, `JQ_DIAG` pointing to the 238b602 core
directory and `CUDA_VISIBLE_DEVICES=2 bash "$E/handoff/run.sh"`.
It times both arms on GPU 2 and produces `paired.jsonl.gz`.

After the GPU 0 runs, reuse the final compiled inputs on GPU 3 for
additional independent pairs. No ratio combines trials on these two
devices.

```sh
export CUDA_VISIBLE_DEVICES=3 JQ_DIAG="$S/final"
JQ_COUNTER_COMPARE=1 bash "$E/withdraw/run.sh"
bash "$E/drops/run.sh"
bash "$E/retention/run.sh"
bash "$E/controller/run.sh"
```

These produce `counters`, `drops`, `memcheck` with its sanitizer log,
`retention` and `extra_worker`. Drops use seed 3801 and retention 8823.
Compute Sanitizer must be on PATH. Invalid input tests in `contracts`
run in separate CUDA processes because a device trap ends the context.

## Menus, alternate kernels and calibration

Use 8e0a91c with its normal installation. Run the following on GPU 2
except for the indicated router instrumentation on GPU 0.

```sh
export CUDA_VISIBLE_DEVICES=2 JQ_DIAG="$S/mixed"
JQ_LAYOUT=L2 bash "$E/core/run.sh"
bash "$E/replay/run.sh"
bash "$E/supply/run.sh"
bash "$E/interaction/run.sh"
OUT="$S/sources" bash "$E/sources/run.sh"
OUT="$S/joint" bash "$E/joint/run.sh"
OUT="$S/cold" bash "$E/cold/run.sh"
export JQ_DIAG="$S/grid"
bash "$E/sweep/run.sh"
bash "$E/ranking/run.sh"
bash "$E/audit/run.sh"
bash "$E/audit/source.sh" > "$S/source-audit.txt"
bash "$E/caps/run.sh"
bash "$E/poison/run.sh"
CUDA_VISIBLE_DEVICES=0 bash "$E/router/run.sh"
```

The mixed interaction produces `cross`. Source and joint runs invoke
P16 and the K64 scratch variant in `joint/k64.patch`. Cold calibration
uses distinct empty measurement and validation caches and produces
`cold6`. The sweep archive is `grid` with 455 records including
11 rejected builds. The retained grid combines successful portions
of the initial run and reruns of missing cases. Each submenu is checked
for unique choices in the rebuild. The audit archive contains complete
IR and generated CUDA and the disabled-observer SASS comparison.
The cap probe applies `caps/probes.patch` to a scratch driver and writes
`caps/caps.json.gz` and `caps/times.jsonl.gz`, archived as `caps` and
`capst`. The poisoning probe uses seed 2127. The router observer produces
`substeps`. These are separate diagnostic launches.

The remaining patches use disposable builds. Start each of the following
two blocks with a **different dedicated development environment**.
`prepare.sh` requires a nonexistent destination and a clean source with
LLVM installed and CUTLASS available. It extracts the clean revision
and patches only the extracted source. Keep the working directory of
the measurement commands at the clean revision. The interpreter must
use the package built inside the indicated scratch directory.

```sh
export CUDA_VISIBLE_DEVICES=2 JQ_DIAG="$S/grid" OUT="$S/pair-build"
bash "$E/pair/prepare.sh"
(cd "$OUT" && bash scripts/build.sh)
bash "$E/pair/run.sh"
bash "$E/token_pair/run.sh"
bash "$E/page_wait/run.sh"
```

`pair/paired.patch` enables the wide row pair. `token_pair/geometry.patch`
is applied to a private copy of the library for the transposed variant.
The three archives are `pairwide`, `tokenpair` and `page_wait`.

```sh
export CUDA_VISIBLE_DEVICES=2 JQ_DIAG="$S/grid" OUT="$S/depth-build"
bash "$E/depth/prepare.sh"
(cd "$OUT" && bash scripts/build.sh)
bash "$E/depth/run.sh"
PATCHED="$OUT" bash "$E/depth/calibrate.sh"
JQ_EXPANDED_P=1 bash "$E/depth/run.sh"
```

`depth/windows.patch` changes the packed-only layout in this experiment.
`depth/steps.patch` expands P10 measurements. Save `windows`,
`steps.json.gz` and `expanded`. Restore the normal interpreter for other
runs. In the other probes the Python script makes any local replacements
in private copies and archives the revision of the base checkout.

## Installed workers and local service

Follow [serving](../../../docs/serving.md) to build the wheel from
8e0a91c and install it with `--no-deps --no-index` into an isolated
vLLM 0.11.0 environment. Use a fresh interpreter from that installation,
not a source import. Nsight Systems with graph-node tracing, an available
loopback port and the matching CUDA toolkit are required. The commands
generate their own deterministic two-layer model with no downloads.
Keep one output directory across the following runs.

```sh
export CUDA_VISIBLE_DEVICES=2 OUT="$S/worker"
for name in vllm plugin teacher block decode_steps serve streaming; do
    bash "$E/$name/run.sh"
done
cp "$OUT/stream.jsonl.gz" "$S/stream.jsonl.gz"
bash "$E/streaming/run.sh"
cp "$OUT/stream.jsonl.gz" "$S/stream_retry.jsonl.gz"
```

Save `vllm.json` as `vllm6.json` and `steps.jsonl.gz` as
`decode_steps.jsonl.gz`. Other files are `reject.json`, `teacher.json`,
`block.jsonl.gz` and `serve.json`. The server seed is 731. The block
test uses 380+B. The earlier `vllm.json` used a48227c on GPU 1.
For SGLang, put the Python tree of b1319a0da979726ed863deb8394873dea8a0dca1
first on PYTHONPATH in a separate environment with the installed JQ
wheel and dependencies in [the probe record](../results/sglang6.json).
The temporary plugin metadata is removed on exit. TensorRT-LLM uses
its separate 0.21.0 interpreter at a48227c. Each probe prints one
result JSON line.

```sh
CUDA_VISIBLE_DEVICES=2 bash "$E/sglang/run.sh" > "$S/sglang6.log"
# In the TensorRT-LLM environment and a48227c checkout
CUDA_VISIBLE_DEVICES=1 bash "$E/trtllm/run.sh" > "$S/trtllm.log"
```

Keep the last JSON object in each log as `sglang6.json` or `trtllm.json`.
The earlier `sglang.json` used a48227c on GPU 1. The SGLang runner smoke
and TensorRT-LLM interface probe have different scopes. Neither is a
complete service integration. Keep framework probes isolated from every
baseline environment.
