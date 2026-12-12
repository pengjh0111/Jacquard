# M1.5 Report

## Summary

M1.5 removes the stream binding, types the task IR and derives code generation from operand and registry metadata. The two-stage activation test exposed a circular wait that is now fixed. The clean acceptance build passed every enabled test. Natural-routing calls range from 93.395 to 872.308 µs ([E1](results/e1_latency.json), `rows[].latency_us.median`). The 64-token cap won all eight external cases with a zero oracle gap ([E4](results/e4_configs.json), `best` and `oracle_gap`). Both register transition forms retained their instructions and produced correct results with spills ([E5](results/e5_setmaxnreg.json), `rows[]`). The optional checkpoint and vLLM comparison were unavailable.

## Completion checks

| Check | Result |
|---|---|
| 1. Literal comparisons | Six matches. Three YAML scalar parsing lines in SpecFiles.cpp, one operand-source check in Specs.cpp and two generated CUDA comparisons in CudaEmitter.cpp. Both renaming cases restored identical CUDA and JSON. |
| 2. String kind fields | No prohibited ODS fields. |
| 3. MMA family decision | No `mma.family ==` matches in compiler/lib. Register reconfiguration uses the config flag. |
| 4. Agent guides | Byte-identical ordinary files. |
| 5. Report contents | Both milestone directories include logs, environment, reports, drivers and stamped results. E6 records the absent package. |
| 6. Size | No report file exceeds 5 MB. The entire M1.5 directory is below 1 MB. |
| 7. History | All commits use the owner's identity, permitted scopes and subjects of at most 72 characters. Check runs preceded individual commits. The short interval before the M1 records commit reflects the section 2.2 exception. Steps 11 through 15 also passed separate clean rebuilds after the stale-object finding. |
| 8. Acceptance | Clean checks passed at 7cb703c. No default policy change. |


## Implemented items

| Prompt section | Item | Status | Commits |
|---|---|---|---|
| 0 | Repair M1 and establish a measured baseline | done | b0d526a through this report |
| 1 | Keep both agent guides synchronized | done | b0d526a |
| 2.1 | Record device, toolkit, package and source environment | done | 01d8daf |
| 2.2 | Rebuild the M1 delivery and measure its unchanged kernel | done | 4d86198, 203aabe |
| 2.3 | Record all twelve review findings and M1 decisions | done | 203aabe |
| 3.1 | Honor caller stream ordering and capture after eager warmup | done | fd67a30, 64f278f |
| 3.2 | Use minimum runtime versions and exact development versions | done | 7716da1 |
| 4.1 | Use ODS enums and checked attribute assembly | done | ef686a8, 2d96452 |
| 4.2 | Type domain variables, row sets, indices, counts and K ranges | done | ef686a8 |
| 4.3 | Bind ABI fields and print explicit tile parameters | done | ef686a8 |
| 4.4 | Check canonical internal and shared external IR | done | ef686a8, 6a64544 |
| 4.5 | Verify dimensions, domains, buffers and references | done | ef686a8, 6a64544 |
| 4.6 | Type role, channel, descriptor and placement attributes | done | 2d96452 |
| 4.7 | Migrate lowering passes and diagnostics with their readers | done | ef686a8, 2d96452, 6a64544 |
| 5.1 | Centralize schema keys and preserve IR order | done | ef686a8, 7d777bd, bafbbee |
| 5.2 | Remove name-dependent lowering and emission | done | fb07a42, 7d777bd, c19c747, bafbbee, 51c4f75 |
| 5.3 | Derive descriptor slots, coordinates and split limits | done | 2d96452, fb07a42 |
| 5.4 | Expose emission as a pass and test symbol independence | done | c6ab2f2, 091e797 |
| 6.1 | Select micro-op implementations and instantiate ordered templates | done | 325396b, c19c747 |
| 6.2 | Allocate roles and channels from operand streams and policy | done | bafbbee |
| 6.3 | Select fitting N templates and support additional weight tile heights | done | c43f4b3, 18d9f92 |
| 6.4 | Use one register reallocation decision | done | 51c4f75 |
| 6.5 | Stride notifications across all rows | done | 136b915 |
| 7.1 | Verify concrete extents, event counts, roles and registry ranking | done | 091e797, 6a64544, 0318d19 |
| 7.2 | Exercise graph replay, policy variants, layers and trace decoding | done | 64f278f, 297e155, 7605c30 |
| 7.3 | Share model JSON across tests and experiments | done | 3853d0d |
| 7.4 | Exercise the requested BM and N samples | done | 18d9f92, 4e14678 |
| 7.5 | Replace string checks with parse failures | done | ef686a8, 6a64544 |
| 8.1 | Organize measurement modules and CLI documentation | done | beb9f01, d9b1f34, e0c08d8, caa52cb |
| 8.2 | Measure graph latency, traffic bounds, routing, imbalance and policy sensitivity | done | beb9f01, d9b1f34, e0c08d8, caa52cb |
| 8.3 | Measure channel and event waits, record controller phases and export traces | done | b7a42d4, 7605c30, e0c08d8 |
| 9.1 | Use clean sources, idle-device checks and dedicated streams | done | beb9f01, 7cb703c, this report |
| 9.2 | Measure all internal buckets and compare M1 | done | 203aabe, 7cb703c, this report |
| 9.3 | Measure phase spans, submission times and waits | done | e0c08d8, 7cb703c, this report |
| 9.4 | Measure four external routing distributions | done | 7cb703c, this report |
| 9.5 | Sweep ten configurations and compute the oracle gap | done | caa52cb, 7cb703c, this report |
| 9.6 | Test two register transition patterns against matched controls | done | 7cb703c, this report |
| 9.7 | Record the conditional vLLM baseline outcome | done | caa52cb, 7cb703c, this report |
| 10.1 | Report both milestones in the requested sections | done | 203aabe, this report |
| 10.2 | Link measurements to raw keys and decisions to deviations | done | 203aabe, this report |
| 10.3 | Preserve clean logs, environment, drivers and bounded outputs | done | 4d86198, 203aabe, 7cb703c, this report |
| 11.1 | Gate and commit each change separately | done | b0d526a, this report |
| 11.2 | Preserve the delivery and pre-change latency baselines | done | 4d86198, 203aabe, this report |
| 11.3 | Audit code, history, files and clean checks | done | this report |
| 11.4 | Identify the report, final revision and open issue count at handoff | done | this report |

## Deviations

| # | Prompt section | What differs | Why | Where | Decision |
|---|---|---|---|---|---|
| 1 | 2.2, 11.2 | Captured both files at clean 40cfd71 before step 1 using the exact script subsequently committed in step 2. Moved the old build aside. Committed the records in step 3. | Preserve the original HEAD and the required commit order. Shell execution rejects recursive force deletion. | reports/m1 | none |
| 2 | 7.3 | Paths and inline JSON objects share one reader. | Preserve the required M1 round trip. | python/jacquard/spec.py | D1 |
| 3 | 8.2 | Fixed input seed 42 and per-layer routing seeds. Start sizing with two layers and store the layer count per bucket. | Natural routing needs an untimed launch to size the working set. | bench/jqbench | D2 |
| 4 | 4.7, 5.2 | Migrated domain enumeration, event space, dimension handling and notification kinds together with the tile types. | Removing string fields requires updating their readers in the same buildable change. | compiler/lib | D3 |
| 5 | 4.6, 5.3 | Constructed the typed argument array from the domain in step 12. Descriptor binding and K range derivation follow in step 13. | Keep the new argument type valid without an intermediate name parser. | TileToWarp.cpp | D4 |
| 6 | 5.2 | Added the IDs buffer reference to the scheduled plan. | The emitter needs this reference after the tile route plan is erased. | Sched.td, WarpToSched.cpp | D5 |
| 7 | 11.1 | Earlier incremental checks passed, but the first step 16 link showed that Ninja had reused stale objects. Restarted with an empty build directory and completed clean rechecks of steps 11–15. | A private working copy had preserved source mtimes. Changed the transfer to refresh modified files. | Local build only | none |
| 8 | 6.4 | Added three target identity fields to the scheduled kernel. | Manifest creation needs this metadata after removing TargetSpec from emission. | Sched.td and WarpToSched.cpp | D5a |
| 9 | 7.2, 9.5 | Adjusted cp.async publication timing for two slots in the policy test commit. | The new small_f16 depth-two test hung. A debug reproduction reported an mbarrier timeout. The producer needed a third slot before releasing the second while WGMMA still held the first. | lib/jq/l1/aref.cuh, tests/e2e/test_policy_variants.py | D5b |
| 10 | 8.3 | Increased each trace shard header to one 40-byte record. | Keep record indexing uniform across producer and reader. | WarpToSched.cpp, trace.cuh, tools/trace.py | D6 |
| 11 | 7.1, 11.1 | Split store verifier counterexamples into a follow-up to item 24 after item 28. | Coverage review found missing invalid store row sets, column variables and split references. | tests/lit/tile/verify.mlir | none |
| 12 | 8.2, 9.3–9.4 | Defined SM busy time as the union of compute warp intervals and the tail over active compute SMs. | Simultaneous warps overlap and idle SMs have no finish time. | bench/jqbench/trace.py | D7 |
| 13 | 8.2, 9.7 | Allow repeated --routing arguments to latency. | Both vLLM distributions must share one stamped output file. | bench/jqbench/latency.py | D8 |
| 14 | 9.6 | Use the slowest of three group leaders for each SM and phase, with a second barrier to delimit the interval. | Separate compute skew from the time to complete a transition. | experiments/e5_setmaxnreg | D9 |
| 15 | 9.2 | Added paired bucket-one repeats on both revisions using the same latency command. | The initial median crossed the 3% investigation threshold. | results/e1_repeat_*.json | D10 |

## Test results

[check.log](check.log) starts with `7cb703c49cb871ba0bdf6baf47fdf683c8a804cb`. The build directory was moved out before running the entire check script. Pytest combines both suites in the log. The split below follows test collection. The optional checkpoint test skipped because JQ_QWEN3_30B_A3B_PATH was unset.

| Suite | Passed | Failed | Skipped |
|---|---|---|---|
| lit | 20 | 0 | 0 |
| lib | 10 | 0 | 0 |
| pytest tests/python | 29 | 0 | 0 |
| pytest tests/e2e | 34 | 0 | 1 |

## Experiments

The measurement environment is in [env.txt](env.txt). Each driver used the same idle GPU and the unmodified default policy unless the grid specifies an override. The stamp in each JSON records the exact command, commit, tree state and GPU. Each driver began with a clean working tree. Outputs were held outside the checkout between drivers and restored for this report. Run each driver independently to reproduce that state.

For graph measurements, each replay visits the layers twice. Each case uses five warmups and fifty timed replays. Times are per layer. Active expert counts are averages over layers. The layer count follows the L2 working set rule and is recorded under `config.layers` or in sweep rows. SoL divides the compulsory traffic by the copy bandwidth of that process. Ratios above one mean that the measured call exceeds the estimated transfer time.

### E1 — Internal latency and bandwidth bound

How close does natural Qwen3 routing come to the compulsory traffic bound across the nine buckets?

Run `JQ_BENCH_DEVICE=0 bash reports/m1.5/experiments/e1_latency/run.sh` from a clean checkout of the measured commit.

Sources are [E1](results/e1_latency.json) and [M1 E1](../m1/results/e1_latency.json). Match `rows[]` by `bucket`. Columns use `active_experts`, `latency_us.{median,p10,p90}`, `sol_us`, `ratio` and the M1 median. Change divides the new median by the M1 median and subtracts one.

| Bucket | Mean active experts | Median (p10–p90) µs | SoL µs | Ratio | M1 µs | Change |
|---|---|---|---|---|---|---|
| 1 | 8 | 93.395 (89.266–94.365) | 25.011 | 3.734 | 90.629 | +3.05% |
| 2 | 15 | 119.312 (118.782–124.122) | 46.745 | 2.552 | 119.104 | +0.17% |
| 4 | 29.5 | 176.992 (176.659–177.568) | 91.765 | 1.929 | 187.692 | -5.70% |
| 8 | 51 | 277.868 (277.364–278.439) | 158.522 | 1.753 | 287.404 | -3.32% |
| 16 | 83 | 435.856 (435.363–436.646) | 257.887 | 1.690 | 451.272 | -3.42% |
| 32 | 112 | 562.092 (560.948–563.076) | 347.960 | 1.615 | 579.748 | -3.05% |
| 64 | 126 | 619.240 (618.080–619.782) | 391.510 | 1.582 | 643.636 | -3.79% |
| 128 | 128 | 637.536 (636.460–638.822) | 397.893 | 1.602 | 664.216 | -4.02% |
| 256 | 128 | 872.308 (869.332–875.566) | 398.240 | 2.190 | 891.568 | -2.16% |

**Measured.** One token has the largest relative gap to SoL and is the only case more than 3% slower than M1. Every bucket from four tokens onward is faster in this run. The original one-token percentile ranges overlap. The smallest measured relative gap to SoL is at 64 tokens.

#### Investigation of the one-token change

To separate a first-case effect from repeated use, four pairs of new processes alternated the order of clean d9b1f34 (m1) and 7cb703c (m15) on the same device. Odd pairs ran M1 first. Each process ran eight bucket-one cases in order. Every case used the usual warmups and CUDA graph timing. These extra measurements leave the original E1 row intact.

The following command runs in the respective installed checkout with `stage` set to `m1` or `m15` and `i` set to the pair number. Move each output out of the worktree before starting the next process.

```sh
JQ_BENCH_DEVICE=0 PYTHONPATH=bench python -m jqbench.latency \
    --spec specs/qwen3_30b_a3b.json --routing natural --buckets 1,1,1,1,1,1,1,1 \
    --out "reports/m1.5/results/e1_repeat_${stage}_${i}.json"
```

For `results/e1_repeat_{stage}_{i}.json`, the first column for each revision uses `rows[0].latency_us.median` and the second uses the median of `rows[1:]` at that key. The final row pools each group across processes. Times are µs per call.

| Pair | M1 first | M1 later | M1.5 first | M1.5 later |
|---|---|---|---|---|
| 1 | 91.427 | 87.443 | 94.176 | 88.811 |
| 2 | 90.667 | 87.173 | 93.811 | 89.259 |
| 3 | 90.773 | 87.611 | 93.856 | 89.549 |
| 4 | 91.091 | 87.125 | 93.827 | 89.171 |
| Pooled | 90.932 | 87.404 | 93.841 | 89.255 |

**Measured.** The pooled first-case change was +3.20%. Later cases changed by +2.12%. The first case exceeded the later median by 3.528 µs in M1 and 4.587 µs in M1.5.

**Interpretation.** The first measurement after process setup amplifies the difference. A smaller difference remains after repeating the same bucket. The data separate the timing-order effect from that residual but do not identify a particular GPU instruction or clock state as its cause. The comparison kept policy, measurement warmup and kernel tuning fixed.


### E2 — Phase spans and wait cycles

Which phases and waits dominate a small, medium and large bucket? The traced build uses natural routing. A separate untimed eager launch of layer zero provides the intervals.

Run `JQ_BENCH_DEVICE=0 bash reports/m1.5/experiments/e2_trace/run.sh` from a clean checkout of the measured commit.

Source [E2](results/e2_trace.json), `rows[].trace.phases[]`. Span is `span_ns` divided by 1,000. Its share uses `trace.span_ns` from that launch. Task time sums `task_ns` over participating warps, including in-task waits. Submission is `submission_ns` across controllers. Plan uses the controller interval. Intervals overlap, so shares need not sum to 100%.

| Bucket | Phase | Span µs | Share | Warp sum µs | Submission µs |
|---|---|---|---|---|---|
| 1 | router | 8.480 | 6.47% | 537.536 | 3.040 |
| 1 | topk | 13.568 | 10.36% | 108.896 | 2.592 |
| 1 | plan | 17.344 | 13.24% | 2152.320 | 17.344 |
| 1 | w13 | 65.504 | 50.01% | 28753.600 | 3.488 |
| 1 | w2 | 93.120 | 71.10% | 37660.672 | 5.696 |
| 1 | combine | 59.456 | 45.39% | 77.184 | 3.648 |
| 64 | router | 21.184 | 2.34% | 1377.088 | 3.008 |
| 64 | topk | 34.176 | 3.77% | 1065.024 | 1.984 |
| 64 | plan | 45.568 | 5.03% | 5830.048 | 45.568 |
| 64 | w13 | 506.144 | 55.87% | 530072.544 | 135.168 |
| 64 | w2 | 441.280 | 48.71% | 307347.648 | 603.936 |
| 64 | combine | 183.264 | 20.23% | 3043.072 | 208.768 |
| 256 | router | 19.072 | 1.30% | 1267.520 | 2.752 |
| 256 | topk | 35.104 | 2.39% | 4226.272 | 1.952 |
| 256 | plan | 68.768 | 4.68% | 8725.920 | 68.768 |
| 256 | w13 | 955.936 | 65.06% | 844467.584 | 277.536 |
| 256 | w2 | 866.304 | 58.96% | 532232.224 | 1066.368 |
| 256 | combine | 366.464 | 24.94% | 15137.056 | 501.312 |

Wait fractions use E2 `rows[].trace.roles[role].wait_channel_fraction` and `wait_event_fraction`, pooling cycles within each role.

| Bucket | Role | Channel wait | Event wait |
|---|---|---|---|
| 1 | controller | 0.25% | 61.59% |
| 1 | load_weights | 80.35% | 0.00% |
| 1 | load_activations | 38.14% | 31.57% |
| 1 | compute | 55.56% | 0.09% |
| 64 | controller | 87.97% | 6.50% |
| 64 | load_weights | 76.99% | 0.00% |
| 64 | load_activations | 60.79% | 1.16% |
| 64 | compute | 38.22% | 0.16% |
| 256 | controller | 89.46% | 4.25% |
| 256 | load_weights | 78.55% | 0.00% |
| 256 | load_activations | 56.50% | 0.95% |
| 256 | compute | 39.33% | 0.61% |

Instrumentation overhead uses E2 divided by E1 at `rows[].latency_us.median`.

| Bucket | Traced µs | E1 µs | Multiple |
|---|---|---|---|
| 1 | 157.192 | 93.395 | 1.683 |
| 64 | 890.236 | 619.240 | 1.438 |
| 256 | 1431.676 | 872.308 | 1.641 |

**Measured.** W2 has the widest span at one token. W13 has the widest span at 64 and 256. The controller spends most of its cycles waiting on events at one token and on channel capacity at the two larger sizes. The weight loader spends more than three quarters of its recorded cycles waiting on channels in all three cases. Compute event waits remain below one percent.

**Interpretation.** The single-token launch exposes the dependency on route readiness. At higher counts, task-ring pressure and operand-channel occupancy both warrant investigation. Channel waits measure time at a barrier, including waiting for consumers to release slots. They cannot by themselves identify DRAM service time. Trace overhead is large enough that the instrumented timings should only be used for diagnosis.


### E3 — External routing and load balance

How does skew affect the work distribution and completion tail? Each distribution uses identical seeds across timed and traced runs, with uniform weights on selected experts.

Run `JQ_BENCH_DEVICE=0 bash reports/m1.5/experiments/e3_routing/run.sh` from a clean checkout of the measured commit.

Each row combines `results/e3_latency_<distribution>.json` fields `rows[].active_experts`, `latency_us.median` and `ratio` with `results/e3_trace_<distribution>.json` fields `rows[].trace.imbalance` and `tail_ns` divided by 1,000. Filenames replace the colon with an underscore. Busy time merges overlapping compute warp intervals per SM. Tail is the last compute finish minus the median active SM finish.

| Routing | Bucket | Mean active experts | Median µs | SoL ratio | Max/mean | Tail µs |
|---|---|---|---|---|---|---|
| uniform | 16 | 82.5 | 431.464 | 1.684 | 1.325 | 138.496 |
| uniform | 64 | 125.5 | 582.820 | 1.495 | 1.221 | 145.920 |
| uniform | 256 | 128 | 1011.300 | 2.540 | 1.259 | 303.104 |
| zipf:0.8 | 16 | 69.5 | 379.372 | 1.758 | 1.489 | 193.280 |
| zipf:0.8 | 64 | 112.5 | 595.956 | 1.705 | 1.351 | 221.440 |
| zipf:0.8 | 256 | 128 | 1139.824 | 2.863 | 1.393 | 479.744 |
| zipf:1.2 | 16 | 53.5 | 309.232 | 1.860 | 1.526 | 160.768 |
| zipf:1.2 | 64 | 95 | 573.996 | 1.944 | 1.492 | 303.360 |
| zipf:1.2 | 256 | 122 | 1298.256 | 3.420 | 1.591 | 763.904 |
| hot:8 | 16 | 66 | 351.592 | 1.715 | 1.403 | 135.424 |
| hot:8 | 64 | 115.5 | 611.360 | 1.704 | 1.263 | 170.496 |
| hot:8 | 256 | 128 | 841.540 | 2.114 | 1.226 | 211.712 |

**Measured.** At 16 tokens, Zipf 1.2 touches the fewest experts and has the shortest median. At 256 it still touches the fewest, but has the highest max/mean busy time, the longest tail and the highest median. The eight-hot distribution has the lowest latency and shortest tail at 256 despite touching all experts.

**Interpretation.** The compulsory weight volume explains only part of the difference between distributions. The long tail under Zipf 1.2 makes it a useful stress case for load balancing in M3. The hot case shows that skew alone does not predict how the static owners finish.


### E4 — Policy sensitivity

How much slower is the best single configuration than choosing a configuration per case? The [grid](experiments/e4_configs/grid.json) varies one policy choice at a time, coupling group count with tile height.

Run `JQ_BENCH_DEVICE=0 bash reports/m1.5/experiments/e4_configs/run.sh` from a clean checkout of the measured commit.

Source [E4](results/e4_configs.json). Cells are `rows[].latency_us.median` in µs indexed by `config`, `routing` and `bucket`. U denotes uniform and Z denotes Zipf with exponent 1.2. The last column uses `geometric_ratios`. Winners come from `best[].config`.

| Config | U1 | U16 | U64 | U256 | Z1 | Z16 | Z64 | Z256 | Geomean |
|---|---|---|---|---|---|---|---|---|---|
| base | 76.312 | 427.180 | 586.824 | 993.512 | 76.845 | 310.260 | 573.728 | 1313.004 | 1.4526 |
| ws2 | 113.413 | 558.684 | 705.612 | 989.336 | 118.264 | 400.272 | 683.084 | 1370.116 | 1.8073 |
| ws3 | 85.277 | 445.936 | 596.352 | 984.508 | 87.789 | 323.832 | 579.580 | 1294.184 | 1.5143 |
| ws6 | 77.344 | 434.988 | 596.728 | 1076.824 | 76.803 | 310.680 | 617.476 | 1347.108 | 1.4948 |
| as2 | 90.435 | 510.604 | 705.832 | 1007.504 | 90.259 | 366.072 | 642.956 | 1391.560 | 1.6554 |
| as4 | 77.144 | 427.396 | 593.112 | 1054.092 | 76.776 | 312.456 | 574.420 | 1296.556 | 1.4665 |
| cm64 | 61.824 | 325.832 | 445.372 | 519.204 | 62.344 | 229.656 | 378.240 | 682.520 | 1.0000 |
| cm128 | 74.867 | 446.160 | 628.044 | 948.520 | 76.157 | 318.832 | 518.520 | 811.152 | 1.3614 |
| wg1 | 86.811 | 537.520 | 720.168 | 1079.192 | 90.720 | 415.456 | 678.744 | 1495.720 | 1.7310 |
| wg3 | 81.563 | 391.616 | 540.420 | 647.596 | 76.619 | 291.496 | 516.332 | 1365.780 | 1.3372 |
| Winner | cm64 | cm64 | cm64 | cm64 | cm64 | cm64 | cm64 | cm64 | — |

**Measured.** The best single configuration is **cm64**. Its oracle gap is **0.00%** (`best_single`, `oracle_gap`).

cm64 wins all eight measured cases. The default has a 1.4526 geometric ratio to the case winners. cm128 improves both 256-token cases over base but loses at 16 tokens. Three compute groups improve the uniform 256-token median and increase the Zipf 256-token median. One group loses to base in every case. Two weight or activation stages cost time at 1, 16 and 64 tokens. Additional stages give mixed results.

**Interpretation.** The grid supports testing a 64-token cap as an M2 candidate. It gives no evidence of a benefit from selecting different configurations per case within this particular grid. This comparison does not isolate the reason for the improvement, since the cap changes the template set, activation storage and chain partitioning together. Default policy remains unchanged.


### E5 — Register switches at phase boundaries

Can a resident CTA alternate allocations at phase boundaries? A cooperative launch uses one 384-thread CTA per SM and 64 phases alternating (40, 232, 232) with (232, 136, 136). V1 reconverges before the barrier. V2 runs a separate loop in each role branch. The final switch restores the initial allocation. Each control repeats the same FMA work and barriers without reconfiguration. One leader per group measures the switch plus barrier. The statistic takes the maximum of those three times and subtracts the corresponding control time on the same physical SM and phase before taking the median.

Run `JQ_BENCH_DEVICE=0 bash reports/m1.5/experiments/e5_setmaxnreg/run.sh` from a clean checkout of the measured commit.

Source [E5](results/e5_setmaxnreg.json). Columns use `rows[].instructions`, `expected_instructions`, `spill_store_bytes`, `spill_load_bytes`, `errors`, `control_errors`, `threads`, `samples` and `cycles`. The raw compiler diagnostics and disassembly counts are in `ptxas` and `sass_counts`.

| Form | USETMAXREG actual/expected | Spill store/load B | Wrong threads (switch/control) | Threads per launch | Pairs | Median cycles |
|---|---|---|---|---|---|---|
| V1 | 6/6 | 3516/3816 | 0/0 | 50688 | 8448 | 156.0 |
| V2 | 9/9 | 2992/3008 | 0/0 | 50688 | 8448 | 144.0 |

**Measured.** Both kernel variants retain the expected number of register instructions. All threads match their host reference, including the controls. Both switching kernels report spill stores and loads.

**Interpretation.** These two fixed transitions are feasible on the measured toolkit and device. M3 can prototype phase-local changes with separate role loops. The observed time includes synchronization and the compiled code around each transition. Spill traffic prevents treating it as a cost for an isolated instruction or a guarantee for arbitrary schedules.


### E6 — vLLM fused experts

How does the external path compare under the E4 base conditions? The driver requests both routing distributions with the same buckets and reuses Jacquard times from E4.

Run `JQ_BENCH_DEVICE=0 bash reports/m1.5/experiments/e6_vllm/run.sh` from a clean checkout of the measured commit.

**Measured.** [E6](results/e6_vllm.json) records `vllm: not installed`.

**Interpretation.** No speedup can be inferred. No packages were installed for this experiment.

## Open issues

- **M2 single-token latency.** E1 regressed 3.05%. Paired repeats show that a larger first-case penalty pushes the difference past the threshold (+3.20% first, +2.12% later). Profile the remaining gap with controlled clock and code-generation comparisons before tuning.
- **M2 policy choice.** E4 favors cm64 in every external case. Evaluate the cap on internal routing, shared experts and M2 formats before changing defaults.
- **M3 load balance.** E3 shows the largest 256-token tail for Zipf 1.2. Use this case to evaluate owner assignment and work distribution.
- **M3 register switching.** E5 has nonzero spill counts for both forms. Recheck register pressure and transition cost in actual phase programs before adopting a strategy.
- **M2 checkpoint validation.** The conditional checkpoint test skipped. Run it with the supplied Qwen3 weights when available.
- **M6 comparison.** E6 records no installed vLLM. Use a provisioned environment for the fused-experts comparison.
