# Acquisition and archive guide

Use `./run.sh` here for the offline reproduction. The original inputs for these analyses are the archived graph statistics, event interval tables and probe samples. Each `Dn/run.sh` is independent of GPU availability. D5 also reads the W1 subset in D1. D6 uses D1 captures for the default phase comparison and replays its own compressed input.

## Fresh hardware acquisition

Use a separate checkout of this report because acquisition writes new data into its own directory. The driver assumes the original host's H800 device indices and uses the archived E1 reference on GPU 1. If GPU 1's UUID differs from `344fa712-6ca8-3673-b04b-33b9c3cbffac`, repeat the E1 graph baseline suite with `bench/compare` on the D2 device and supply that latency table to `resources.py` before interpreting the comparison.

Prepare the report checkout with the pinned CUTLASS and LLVM dependencies, a configured CMake build, and a dedicated Python environment containing the project's build dependencies including Torch. Run from the repository root. Use new paths outside the checkout for the reference and scratch data.

```bash
export JQ_DIAG=$(mktemp -d)
export JQ_BASE="$JQ_DIAG/reference"
export JQ_CACHE="$JQ_DIAG/cache"
git worktree add --detach "$JQ_BASE" 835eef4
mkdir -p "$JQ_BASE/third_party/install" "$JQ_BASE/third_party/cutlass"
ln -s "$PWD/third_party/install/llvm" "$JQ_BASE/third_party/install/llvm"
ln -s "$PWD/third_party/cutlass/include" "$JQ_BASE/third_party/cutlass/include"
python -m pip install --no-build-isolation -e "$JQ_BASE[dev]"
reports/m5.1/diagnosis/measure.sh
```

The driver uses the clean reference as its working directory. Its isolated compiler worktree contains P2 and P6. P2 acts on two-group, two-frame imports. The P6 bypass acts on paired imports. Only the experimental compiler is installed under the scratch package directory. The original collection used separate installations for these two sets. Patch application and assembly rejections are documented in [patches](patches/README.md). Use an empty scratch directory when changing a configuration. Successful intermediate results remain cached for resumption on interruption.

| Stage | Command or file | Outputs |
| --- | --- | --- |
| Production, trace, and patched schedules | `build.py`, `instrument.py` | Scratch cubins, assembly logs and manifests |
| Graph and production clocks | `collect.py`, `boundaries.py` | D2, D3, D5, D6, D7, D9, D10 and D11 trials |
| Timing records and independent plans | `capture.py timeline`, `capture.py mixed`, `capture.py D3` with the workloads in measure.sh | D1, D3, D4, D5, D6 and D8 |
| Source and reuse service | `p16_sources sources`, `p16_sources reuse` | D7, D11 |
| Per-item service and setup | `p17_intervals 2048 8 combine`, `p17_intervals 2048 8 pack`, `p17_intervals bootstrap` | D3, D4 |
| Global operation and fetch probes | `p18_frontend operations`, `D1/words.py`, `D5/straight.py` | D1, D5 |
| Isolated controller | `p13_workers kind=control w=W reps=50` | D5 and D8, W in 4, 16, 64, 128, 256 |
| Resource records | `static.py`, `resources.py` | D2 resources, D5 text and instruction comparison |
| Per-event reduction | `events.py`, `D6/replay/model.py --capture`, `archive.py` | Event tables, replay inputs and raw trial records |

The physical device index, UUID, clock ceilings, CUDA, Torch, driver, Git state and actual measurement command are in the JSONL stamps and env.txt. The p13 device row reports the UUID directly. Its command is listed above. Build jobs can run on a separate device of the same type. Only sample collection requires the assigned physical GPU. The probe sources are built explicitly with nvcc in measure.sh. They require an SM90a toolchain. The timing kernel needs a larger allocation than the ordinary nine-column view. Only the scratch driver creates this extended allocation. It reserves a header and 65,536 records per warp and rejects counts above capacity.

## Reading the files

* `trials.jsonl` stores independent runs by workload, route, B and case. `runs` stores attempts. A and B contain p10, median, p90 in µs. `stamps` contains the first five milestone offsets in ns and the tail fraction. Graph and trace use separate invocations. `trace_gap_ns` uses trace begin/end. `exposed_ns` uses final MMA to first MMA. Only the latter measures D1's switch definition. `timed.control` in the auxiliary boundary records is the plain parent. D1 gives the matched overhead comparison for each instrumentation family.
* The event tables use ns. Timing origin is grid entry. Plan origin is the earliest logged bootstrap forecast. A zero clock on an optional event means absent. The join keys are workload, route, B, layout, CTA and lease or monotonically increasing fragment index. A trace CTA is a worker index. Each persistent CTA occupies one SM. Worker indices do not label the same physical SM across launches.
* D1 stores one transition per row in `transitions.csv.xz.*`. The offline script reconstructs `transitions.csv`. Phase 0 is up and 1 is down. Moved compares original owner and actual executor. Missed means a prior unsuccessful dependency check recorded on the executing worker. The four exclusive intervals plus residual exactly cover each exposed edge. Substeps are inclusive. A zero step can mean it was unnecessary or hidden. `ctrl_ns` is the producing control call, with zero for a direct launch. `ready` is the successful test inside select. `step_overlap.csv` sums each step's own duration before the prior final MMA and its full sampled duration. It includes work submitted before the prior chain began. `feed_group=-1` marks self supply. Group numbers use four warps per group.
* D3 reconstructs `items.csv` with measured sum counts and atom counts from the active token and panel dimensions. D4's first direct result includes static work. `packed.csv` keeps the two independent clock origins. `readiness.csv` records every candidate through first routed submission. D5's text, function, source line and inline stack entries are different views of the same code. An unresolved inline stack stays in its own bucket.
* D6 reconstructs `expert_timeline.csv` and `kspan.csv`. The replay input contains per-worker offsets, per-lease fragment durations, observed phase turnover, ordered lease lists, full dependencies and K-span subsets. The validation table reports signed model/observed minus one. Estimate gains by subtracting each modified finish from the same layout's modeled finish. `production_ns` includes opening and exit and is a secondary reference.
* D7 source 0 uses the ordinary 64-row box, 1 a preblocked bulk copy, 2 four small bulk copies and 3 a 128-row box. Rival 0 is alone, 1 a second frame and 2 an atomic warp. Reported page rates count weight bytes only. D8 `final_begin` and `final_end` identify the final reset separately from the controller's own reset. The `early` column uses the source predecessor estimate and `forecast_gain` the controller's predicted finish.
* D9 router clocks are ns except the two whole-layer fields ending in `_us`. D10 reports the two parts of the grain setting explicitly. D11's `bytes` counts logical tile traffic, independent of physical cache hits.
