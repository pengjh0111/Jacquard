# M2 hardware measurements on H800

## Summary

This milestone adds 36 device functions with semantic coverage, a device-only build, nine CUDA probes and an offline PTX matrix. P1 measured occupancy on four GPUs. Three GPUs ran the private unicast and L2 retention sweeps. With 200 KiB per CTA, the primary GPU placed 120 SMs in size-eight clusters. Private 16 KiB pages delivered 2.227 TB/s at depth four with touch consumers. With four consumer CTAs in a cluster, leader multicast delivered 51.1% of the redundant unicast rate under those conditions. See [K1, K6 and K7](#findings). Online counter access failed, so traffic counters and instruction-fetch stalls are unavailable. Only the offline matrix covers RTX ISA acceptance. Model execution and target descriptions remain unchanged.

## Self-checks

The comparison against `422210a` is empty under compiler, runtime, python, specs and targets. The inline assembly and device constant scans under bench/probe returned no matches. AGENTS.md and CLAUDE.md compare equal. All 18 result files carry clean stamps at `f730b3b028f22c8320c8b6f0dd3eeabcbe6ebf40`. The largest is 2,171,180 bytes. Combined result size is 6,216,411 bytes. Status counts across all files are 248 error, 5610 ok, 240 timeout, 336 unsupported. The diagnostics section accounts for non-success rows. The first line of check.log identifies the last code commit. We removed build/ before running scripts/check.sh.

The coverage scan extracts added device definitions from `git diff -U0 422210a..HEAD -- lib/jq/l0`, checks each name against call expressions in tests/lib/test_*.cu and verifies a same-named ISA input. Its output follows.

```text
atom_add_relaxed_gpu    test_reduce
bulk_add                test_bulk
bulk_commit             test_bulk, test_continuation
bulk_in                 test_bulk, test_continuation
bulk_out                test_bulk, test_continuation
bulk_peer               test_bulk, test_continuation
bulk_wait               test_bulk, test_continuation
cluster_arrive          test_async, test_bulk, test_cluster, test_continuation, test_reduce, test_remote, test_tma_ext
cluster_id              test_cluster
cluster_rank            test_async, test_bulk, test_cluster, test_continuation, test_reduce, test_remote, test_tma_ext
cluster_try_wait        test_remote
cluster_wait            test_async, test_bulk, test_cluster, test_continuation, test_reduce, test_remote, test_tma_ext
elect                   test_control
evict_first             test_policy
evict_last              test_policy
launch_dependents       test_control
ld_cg                   test_bulk
ld_cluster              test_cluster
ld_global               test_bulk, test_continuation
ld_shared               test_bulk, test_continuation
mapa                    test_async, test_bulk, test_cluster, test_continuation, test_reduce, test_remote
prefetch_l2             test_bulk
red_async_inc           test_async
red_cluster             test_reduce
red_vector              test_reduce
remote_arrive           test_remote
sm_id                   test_cluster
sm_id_limit             test_cluster
st_async                test_async, test_continuation
st_global               test_bulk, test_continuation
st_release_gpu          test_continuation, test_reduce
st_shared               test_bulk, test_continuation
tma_hint                test_tma_ext
tma_multicast           test_tma_ext
wait_dependency         test_control
wgmma_rs                test_rs
36 functions, all covered
```

## Implemented items

| Section | Item | Status | Commits |
|---|---|---|---|
| 0–1 | Scope, layer boundary and device functions | done | ca19fd7–1656090 |
| 2 | Environment, standalone build, batching, timing and background traffic | done | 3e6482d, 0f159a4, 84a578b, cadcf59 |
| 2 | Hardware traffic counters and instruction stalls | partial | 3e6482d, 84a578b |
| 3 | P1 occupancy, topology, graphs and PDL | done | 6890d13, 2237acc |
| 4 | P2 page distribution and release | done | 3f3b5fa, 16bac90 |
| 5 | P3 vector loads and register-A consumption | done | 5b6b60b, 3f6ffa9 |
| 6 | P4 suspended accumulation, delivery and continuation | done | ba9ed38, 04ae6d0 |
| 7 | P5 partial reductions and epilogues | done | 1def5a4, 6ff04d8 |
| 8 | P6 signals, contention, work claims and polling | done | 93b7b52, bc87bd0 |
| 9 | P7 retention and side mapping | done | 6566409, 4086dd4 |
| 10 | P8 dispatch and code size | done | 49f5c74, 73db183 |
| 10 | P9 replicated planning | done | 734a23b, d6af51a |
| 11 | Offline ISA matrix on all available a/f targets | done | 8a6c16a, cedeb51 |
| 12–13 | Design, measurements, archive and checks | done | f730b3b and this report |

## Deviations


| ID | Prompt sections | Difference and reason | Location | Decision |
|---|---|---|---|---|
| 1 | 11, 13 | The owner requested H800 only. The offline matrix retains all assembler targets. There is no RTX runtime driver, CLC wrapper, or device comparison with sm120a.yaml. | bench/probe/isa | M2.1 |
| 2 | 2 | The driver runs one process per device and grid. It holds files in memory to stamp each run before any output changes Git state. Repetitions share calibration and each case has its own samples. | bench/probe/driver.py | M2.2 |
| 3 | 2 | Online metric discovery and a direct Nsight Compute capture both returned ERR_NVGPUCTRPERM. Records preserve discovery failures. Timing runs use no profiler. | scripts/env_report.sh, bench/probe/driver.py | M2.2 |
| 4 | 1, 2 | Additional vector moves, a cache-global load and flag operations are grouped with the related primitives and semantic tests. The TMA test uses explicit 128-byte destination alignment after a misaligned-address failure at vector alignment. | lib/jq/l0, tests/lib | M2.1 |
| 5 | 3 | Coverage uses the API occupancy including multiple CTAs per SM at 96 KiB. Launch and capture tests use 200 KiB. PDL uses a 16 or 160 KiB primary and reports the last trigger across CTAs. | p1_topology.cu | M2.3 |
| 6 | 2, 9 | Components with fewer than four observed SMs provide insufficient evidence for GPC classification. The side labels come from correlations of winsorized pointer-chase latency vectors. Hits are estimates from the midpoint of the cold and hot medians. | topology.py, p7_l2/run.sh | M2.4 |
| 7 | 4 | Each stream reads 64 pages per launch. Throughput uses all repetitions. Per-CTA statistics use the last repetition. Consumer work has volatile sinks because an initial disassembly showed elimination of unused tensor instructions. V1g uses complete cross-component groups only. | p2_pages.cu | M2.5 |
| 8 | 5 | A lane quartet transposes four vector reads to form register A. The read loop uses volatile sinks and 32 passes through the resident pages. The release-only case excludes concurrent local reads to isolate observation latency. | p3_remote_read.cu | M2.6 |
| 9 | 6 | There are no free SMs for a background role during full-card transfers. Both requested settings are recorded with zero background SMs there. The isolated cases select one pair per observed class. Continuation spans two groups of four k16 steps. | p4_state_move.cu | M2.7 |
| 10 | 7 | The activation store is FP32, matching the measured partial type. A repeated vector includes large opposing terms. Distinct outputs count entire bit strings, including the optional epilogue. | p5_reduce.cu | M2.8 |
| 11 | 8 | A second warp bounds the existing Events wait without changing product code. A separate run of the same Q4 kernel with polling disabled measures the offered background bandwidth. | p6_signal.cu | M2.9 |
| 12 | 10 | Random commands form a shuffled balanced multiset. Direct baselines are averaged over the same handlers. The requested ALU sizes cover the FMA body. The SASS table also counts the function overhead. | p8_dispatch.cu | M2.10 |
| 13 | 10 | P9 samples pairs with replacement. A single expert cannot get half the pairs at the model top-k with unique IDs per token. Commands describe runs of pages with boundary byte offsets. | p9_plan.cu | M2.11 |

## Test results

Clean [check.log](check.log) at `f730b3b028f22c8320c8b6f0dd3eeabcbe6ebf40`. The two pytest rows split the combined summary using the collected paths. The optional checkpoint path was unset. The device-only Release build also passed all 20 library tests. Formatting and lint checks passed. During development a P6 configure attempt referenced the pending P8 source. Its registration moved to the P8 change and the complete check ran again before committing P6.

| Suite | Passed | Failed | Skipped |
|---|---|---|---|
| lit | 20 | 0 | 0 |
| CUDA library | 20 | 0 | 0 |
| pytest tests/python | 29 | 0 | 0 |
| pytest tests/e2e | 34 | 0 | 1 |

## Findings

All numerical results below are from results/*.json. Paths identify the file and each experiment section gives the row coordinates. Unless specified, times are medians. Rates use decimal units, storage uses binary units. A slash separates values in the order specified in the row.

| ID | Observation | Source |
|---|---|---|
| K1 | CS 1, 2, 4, 8, 16 at 200 KiB, default policy. Each entry gives active clusters / used SMs / idle SMs. GPU 0 — 132/132/0, 66/132/0, 30/120/12, 15/120/12, 7/112/20. Components 2×18 + 5×16 + 8 + 4×2<br>GPU 1 — 132/132/0, 66/132/0, 30/120/12, 15/120/12, 7/112/20. Components 2×18 + 5×16 + 8 + 4×2<br>GPU 2 — 132/132/0, 66/132/0, 30/120/12, 15/120/12, 7/112/20. Components 2×18 + 5×16 + 8 + 4×2<br>GPU 3 — 132/132/0, 66/132/0, 30/120/12, 15/120/12, 7/112/20. Components 2×18 + 5×16 + 8 + 4×2 | [p1_topology_0.json](results/p1_topology_0.json) [p1_topology_1.json](results/p1_topology_1.json) [p1_topology_2.json](results/p1_topology_2.json) [p1_topology_3.json](results/p1_topology_3.json) |
| K2 | Cooperative cluster launches succeeded at capacity. One more cluster produced error code 720. Ordinary overfills timed out in 60/60 cases. | [p1_topology_0.json](results/p1_topology_0.json) |
| K3 | Capture and 100 replays, maximum CTA start skew. CS 2 128 ns / CS 4 96 ns | [p1_topology_0.json](results/p1_topology_0.json) |
| K4 | PDL succeeded in 288/288 cases. Earliest secondary start relative to the last primary end ranged from 0 to 2,304 ns. See P1 for prefetch pairs. | [p1_topology_0.json](results/p1_topology_0.json) |
| K5 | Eager ordinary / cooperative / cooperative CS 2, 4, 8. Host 1971 / 2000 / 2100 / 2192 / 2135 ns. Gap 2048 / 1792 / 2048 / 2048 / 2048 ns. | [p1_topology_0.json](results/p1_topology_0.json) |
| K6 | V0 touch at D4, in order 16/100%, 16/25%, 32/100%, 32/25% (KiB/active fraction). 2.227 TB/s (16.87 GB/s per physical SM) / 0.986 TB/s (7.47 GB/s per physical SM) / 2.622 TB/s (19.87 GB/s per physical SM) / 1.618 TB/s (12.26 GB/s per physical SM) | [p2_pages_0.json](results/p2_pages_0.json) [p2_pages_1.json](results/p2_pages_1.json) [p2_pages_2.json](results/p2_pages_2.json) |
| K7 | 16 KiB, touch, D4, all groups, k=2/4/8. V2/V1 0.585 / 0.511 / 0.546. V3/V1 0.335 / 0.206 / 0.124. HBM and sector ratios unavailable under ERR_NVGPUCTRPERM. | [p2_pages_0.json](results/p2_pages_0.json) |
| K8 | V2 k4 16 KiB touch, D2/4/6/8. Release to next acquisition 512 / 512 / 512 / 512 ns. P2 tabulates first depths within 5% of observed peak. | [p2_pages_0.json](results/p2_pages_0.json) |
| K9 | V2/V3 k4 16 KiB touch D4, one 5 µs stall every eight pages. Throughput loss 35.22% / 14.07% | [p2_pages_0.json](results/p2_pages_0.json) |
| K10 | CS 2, one vector reader 13.89 GB/s. Remote RS / local SS at N=8/16/32/64 26.81% / 27.34% / 27.14% / 29.51% | [p3_remote_read.json](results/p3_remote_read.json) |
| K11 | One transfer, no stream, N64. S1a/S1b/S2a/S2b/S3a/S3b median (p90) ns 721 (722) / 743 (745) / 768 (1024) / 1280 (1280) / 1280 (1536) / 2048 (2048). Global pairs cross GPC and L2 side. | [p4_state_move.json](results/p4_state_move.json) |
| K12 | Four producers, N16, no stream. R1–R6 first-to-ready ns (patterns) 2048 (1) / 5888 (23) / 2304 (1) / 4096 (33) / 4096 (80) / 3328 (1) | [p5_reduce.json](results/p5_reduce.json) |
| K13 | Four producers, N16, no stream. R1/R3/R4/R5/R6 final issue to activation 3072 / 3072 / 5120 / 4864 / 4352 ns. | [p5_reduce.json](results/p5_reduce.json) |
| K14 | Tight global flag, medians in ns cross_far 690.2, cross_near 690.5, gpc_near 603.8, tpc_near 589.2. CS 2 mbarrier / red.async 500.3 / 212.9 ns one way. | [p6_signal.json](results/p6_signal.json) |
| K15 | Single counter relaxed, 1/8/32/all CTAs. 3.2 / 25.5 / 97.2 / 394.8 Mops/s. P6 lists work claims. | [p6_signal.json](results/p6_signal.json) |
| K16 | Tight polling at 8/32/half SMs. Loss -0.08% / -0.20% / 0.09%. Wake 1536 / 1280 / 1024 ns. | [p6_signal.json](results/p6_signal.json) |
| K17 | 4 MiB. First sampled times under 90% and 50% hit rate in µs, p0/p1/p2/p1+p2/p3. 0, 0 / 0, 50 / 0, >100 / 0, >100 / 0, 2 | [p7_l2_0.json](results/p7_l2_0.json) [p7_l2_1.json](results/p7_l2_1.json) [p7_l2_2.json](results/p7_l2_2.json) |
| K18 | L2 side counts 64 and 68. HBM multiplier unavailable under ERR_NVGPUCTRPERM. | [p7_l2_map.json](results/p7_l2_map.json) [p7_l2_0.json](results/p7_l2_0.json) |
| K19 | Random switch, 512 FMAs. Largest adjacent increase at K=32 (257.0 KiB of handlers), 1066.9 cycles/command above direct. P9 largest median CTA maximum 22.39 µs. | [p8_dispatch.json](results/p8_dispatch.json) [p9_plan.json](results/p9_plan.json) |
| K20 | H800 size-16 nonportable cluster launches and WGMMA SS/RS succeeded. The ISA table lists all assembler targets. RTX runtime and TargetSpec comparison excluded by the owner. | [p1_topology_0.json](results/p1_topology_0.json) [isa_matrix.json](results/isa_matrix.json) |

## Experiments

The commands below run from the repository root with `JQ_BENCH_DEVICE=0`. See [Probes](../../docs/design.md#probes) for the device-only build, the ordered procedure and staging of results in a clean checkout. Each filename below is relative to `results/`. Unless otherwise specified, data refer to device 0, with five warmups and 50 event samples or 100 for latency cases. A table cell with multiple cases uses the median of their individual medians unless it names a different statistic. Each device header gives the measured SM frequencies, timer resolution and topology used to interpret the rows. Signed losses and differences retain sampling noise.

### P1. Residency and launches

**Question**  How many CTAs can cross a common arrival barrier, and which launch features work together?

**Setup**  384 threads per CTA. Each coverage run uses the occupancy result followed by one extra cluster with and without cooperative launch. Each first instruction timestamp is indexed by block index. Indices in the cluster and rank arrays use the same order.

Run `reports/m2/experiments/p1_topology/run.sh`. Source files are p1_topology_&lt;GPU&gt;.json, rows tagged coverage, capture, launch and pdl. The next table uses 200 KiB and policy 0. The columns give CS, max_active, used, idle, CS2 partner stability across 20 launches per cell, and maximum graph skew over 100 replays.

| GPU | CS | Clusters | Used SMs | Idle SMs | Fixed pairs | Skew ns |
|---|---|---|---|---|---|---|
| 0 | 1 | 132 | 132 | 0 | — | — |
| 0 | 2 | 66 | 132 | 0 | True | 128 |
| 0 | 4 | 30 | 120 | 12 | — | 96 |
| 0 | 8 | 15 | 120 | 12 | — | — |
| 0 | 16 | 7 | 112 | 20 | — | — |
| 1 | 1 | 132 | 132 | 0 | — | — |
| 1 | 2 | 66 | 132 | 0 | True | 128 |
| 1 | 4 | 30 | 120 | 12 | — | 96 |
| 1 | 8 | 15 | 120 | 12 | — | — |
| 1 | 16 | 7 | 112 | 20 | — | — |
| 2 | 1 | 132 | 132 | 0 | — | — |
| 2 | 2 | 66 | 132 | 0 | True | 128 |
| 2 | 4 | 30 | 120 | 12 | — | 96 |
| 2 | 8 | 15 | 120 | 12 | — | — |
| 2 | 16 | 7 | 112 | 20 | — | — |
| 3 | 1 | 132 | 132 | 0 | — | — |
| 3 | 2 | 66 | 132 | 0 | True | 128 |
| 3 | 4 | 30 | 120 | 12 | — | 96 |
| 3 | 8 | 15 | 120 | 12 | — | — |
| 3 | 16 | 7 | 112 | 20 | — | — |

**Observed**  The component sizes for each GPU appear in K1. Size-two components have insufficient cluster evidence for GPC membership. At 96 KiB, more than one CTA can be resident per SM. In the CS 4 coverage rows on all four GPUs, default and spread each placed 62 clusters on 124 SMs. Load balancing placed 66 clusters on 132 SMs. At 200 KiB the union of SMs used by CS 4, 8 and 16 across all three policies was 120 on each card. The 132-SM union in the reference comparison includes the smaller reservations.

| Mode | CS | API host ns | Gap ns | Two kernels µs |
|---|---|---|---|---|
| eager | — | 1971 | 2048 | 7.328 |
| graph | — | 1722 | 1792 | 6.944 |
| eager cooperative | — | 2000 | 1792 | 7.392 |
| graph cooperative | — | 1808 | 1792 | 7.088 |
| eager cooperative | 2 | 2100 | 2048 | 7.808 |
| graph cooperative | 2 | 1833 | 2048 | 7.616 |
| eager cooperative | 4 | 2192 | 2048 | 7.616 |
| graph cooperative | 4 | 1786 | 1792 | 7.104 |
| eager cooperative | 8 | 2135 | 2048 | 7.552 |
| graph cooperative | 8 | 1800 | 1792 | 7.072 |

PDL rows below group durations 20/50 µs, 8/32 MiB, the three trigger settings and both prefetch states by launch mode and primary reservation. Trigger offsets exclude implicit triggers. Start and wait offsets use the last primary completion. Read span is the elapsed time from earliest dependency return through the last reader. Gain is the median paired reduction in read_ns at fixed duration, trigger fraction and bytes.

| Mode | KiB | Secondary | OK | Start vs trigger ns | Start vs end ns | Wait vs end ns | Read gain |
|---|---|---|---|---|---|---|---|
| eager | 16 | plain | 24/24 | 7808 | 256 | 768 | 25.34% |
| eager | 16 | coop | 24/24 | 9472 | 2048 | 2368 | 24.10% |
| eager | 16 | CS 2 + coop | 24/24 | 9600 | 2048 | 2432 | 24.61% |
| eager | 160 | plain | 24/24 | 7808 | 256 | 768 | 25.12% |
| eager | 160 | coop | 24/24 | 9472 | 2048 | 2304 | 24.67% |
| eager | 160 | CS 2 + coop | 24/24 | 9600 | 2048 | 2432 | 24.61% |
| graph | 16 | plain | 24/24 | 7680 | 256 | 768 | 23.93% |
| graph | 16 | coop | 24/24 | 7808 | 256 | 896 | 23.59% |
| graph | 16 | CS 2 + coop | 24/24 | 7936 | 512 | 1024 | 24.61% |
| graph | 160 | plain | 24/24 | 7552 | 256 | 640 | 23.93% |
| graph | 160 | coop | 24/24 | 7808 | 256 | 896 | 24.28% |
| graph | 160 | CS 2 + coop | 24/24 | 7936 | 512 | 1024 | 24.61% |

**Observed**  0 of 288 primary-device PDL configurations have a negative median start offset. The measured median start was at or after the last primary CTA timestamp even with the smaller primary reservation. The read gain column covers the dependent read interval alone.

### P2. Operand page sharing

**Question**  How do fan-out, ring depth and consumer pace change delivery?

**Setup**  Cold weight pages. The measured event covers the whole launch. The last launch also records the per-CTA rate, empty and full waits, and the interval from final release to slot reuse. The first table uses V0 touch and four slots.

Run `reports/m2/experiments/p2_pages/run.sh`. See p2_pages_&lt;GPU&gt;.json. unique_TBs counts distinct pages and delivered_TBs counts copies received. At V0 they coincide. The extra runs repeat the complete V0 grid.

| GPU | KiB | Active % | SMs | TB/s | Per active CTA GB/s | Per physical SM GB/s |
|---|---|---|---|---|---|---|
| 0 | 16 | 100 | 132 | 2.227 | 19.15 | 16.87 |
| 0 | 16 | 25 | 33 | 0.986 | 36.61 | 7.47 |
| 0 | 32 | 100 | 132 | 2.622 | 21.55 | 19.87 |
| 0 | 32 | 25 | 33 | 1.618 | 58.25 | 12.26 |
| 1 | 16 | 100 | 132 | 2.234 | 19.26 | 16.93 |
| 1 | 16 | 25 | 33 | 0.992 | 37.45 | 7.51 |
| 1 | 32 | 100 | 132 | 2.631 | 21.54 | 19.93 |
| 1 | 32 | 25 | 33 | 1.624 | 58.88 | 12.30 |
| 2 | 16 | 100 | 132 | 2.238 | 19.61 | 16.96 |
| 2 | 16 | 25 | 33 | 0.988 | 37.36 | 7.48 |
| 2 | 32 | 100 | 132 | 2.631 | 21.62 | 19.93 |
| 2 | 32 | 25 | 33 | 1.629 | 59.58 | 12.34 |

The next table gives delivered_TBs ratios at D4, followed by the first tested depth reaching 95% of that variant’s maximum supported median in this sweep. The last pair is V2 / V3 median release_ns at D4. A delay is in ns. V1g groups have one member per observed GPC component. The active field in each raw row records how many members fit. The HBM byte and L2 sector ratios are unavailable for every cell because ncu rejected the counter query.

| k | KiB | Consumer | % | V2/V1 | V3/V1 | V2/V1g | D V1 / V1g / V2 / V3 | Release ns |
|---|---|---|---|---|---|---|---|---|
| 2 | 16 | touch | 100 | 0.585 | 0.335 | 0.637 | 6 / 4 / 2 / 2 | 768 / 1536 |
| 2 | 16 | touch | 25 | 0.544 | 0.284 | 0.574 | 4 / 4 / 2 / 2 | 512 / 1280 |
| 2 | 16 | M8 | 100 | 0.602 | 0.346 | 0.646 | 4 / 4 / 2 / 2 | 512 / 1280 |
| 2 | 16 | M8 | 25 | 0.573 | 0.346 | 0.608 | 4 / 4 / 2 / 2 | 512 / 1280 |
| 2 | 16 | M64 | 100 | 0.565 | 0.337 | 0.605 | 4 / 4 / 2 / 2 | 768 / 1536 |
| 2 | 16 | M64 | 25 | 0.594 | 0.339 | 0.629 | 4 / 4 / 2 / 2 | 512 / 1408 |
| 2 | 16 | delay 500 | 100 | 0.711 | 0.420 | 0.756 | 2 / 2 / 2 / 2 | 512 / 1536 |
| 2 | 16 | delay 500 | 25 | 0.724 | 0.432 | 0.770 | 2 / 2 / 2 / 2 | 512 / 1536 |
| 2 | 16 | delay 1000 | 100 | 0.797 | 0.521 | 0.847 | 2 / 2 / 2 / 2 | 512 / 1536 |
| 2 | 16 | delay 1000 | 25 | 0.798 | 0.534 | 0.849 | 2 / 2 / 2 / 2 | 512 / 1536 |
| 2 | 16 | delay 2000 | 100 | 0.866 | 0.643 | 0.921 | 2 / 2 / 2 / 2 | 512 / 1536 |
| 2 | 16 | delay 2000 | 25 | 0.866 | 0.650 | 0.923 | 2 / 2 / 2 / 2 | 512 / 1536 |
| 2 | 32 | touch | 100 | 0.734 | 0.466 | 0.872 | 4 / 2 / 2 / 2 | 768 / 1536 |
| 2 | 32 | touch | 25 | 0.492 | 0.283 | 0.525 | 4 / 4 / 2 / 2 | 768 / 1280 |
| 2 | 32 | M8 | 100 | 0.664 | 0.414 | 0.777 | 4 / 2 / 2 / 2 | 768 / 1536 |
| 2 | 32 | M8 | 25 | 0.613 | 0.354 | 0.651 | 4 / 4 / 2 / 2 | 512 / 1536 |
| 2 | 32 | M64 | 100 | 0.642 | 0.402 | 0.753 | 4 / 2 / 2 / 2 | 768 / 1536 |
| 2 | 32 | M64 | 25 | 0.649 | 0.375 | 0.688 | 4 / 4 / 2 / 2 | 512 / 1536 |
| 2 | 32 | delay 500 | 100 | 0.690 | 0.421 | 0.774 | 4 / 2 / 2 / 2 | 512 / 1536 |
| 2 | 32 | delay 500 | 25 | 0.721 | 0.418 | 0.766 | 2 / 2 / 2 / 2 | 512 / 1536 |
| 2 | 32 | delay 1000 | 100 | 0.789 | 0.513 | 0.836 | 2 / 2 / 2 / 2 | 512 / 1536 |
| 2 | 32 | delay 1000 | 25 | 0.801 | 0.519 | 0.852 | 2 / 2 / 2 / 2 | 512 / 1536 |
| 2 | 32 | delay 2000 | 100 | 0.865 | 0.637 | 0.920 | 2 / 2 / 2 / 2 | 512 / 1536 |
| 2 | 32 | delay 2000 | 25 | 0.868 | 0.642 | 0.924 | 2 / 2 / 2 / 2 | 512 / 1536 |
| 4 | 16 | touch | 100 | 0.511 | 0.206 | 0.515 | 4 / 4 / 2 / 4 | 512 / 2048 |
| 4 | 16 | touch | 25 | 0.558 | 0.223 | 0.555 | 4 / 4 / 2 / 2 | 512 / 1792 |
| 4 | 16 | M8 | 100 | 0.594 | 0.242 | 0.573 | 4 / 4 / 2 / 2 | 512 / 2048 |
| 4 | 16 | M8 | 25 | 0.599 | 0.249 | 0.597 | 4 / 2 / 2 / 2 | 512 / 2048 |
| 4 | 16 | M64 | 100 | 0.570 | 0.237 | 0.550 | 4 / 4 / 2 / 2 | 512 / 2304 |
| 4 | 16 | M64 | 25 | 0.608 | 0.242 | 0.606 | 4 / 2 / 2 / 2 | 512 / 2304 |
| 4 | 16 | delay 500 | 100 | 0.721 | 0.318 | 0.696 | 2 / 2 / 2 / 2 | 512 / 2304 |
| 4 | 16 | delay 500 | 25 | 0.730 | 0.329 | 0.728 | 2 / 2 / 2 / 2 | 512 / 2048 |
| 4 | 16 | delay 1000 | 100 | 0.797 | 0.411 | 0.771 | 2 / 2 / 2 / 2 | 512 / 2304 |
| 4 | 16 | delay 1000 | 25 | 0.802 | 0.424 | 0.800 | 2 / 2 / 2 / 2 | 512 / 2048 |
| 4 | 16 | delay 2000 | 100 | 0.866 | 0.537 | 0.837 | 2 / 2 / 2 / 2 | 512 / 2304 |
| 4 | 16 | delay 2000 | 25 | 0.869 | 0.548 | 0.868 | 2 / 2 / 2 / 2 | 512 / 2048 |
| 4 | 32 | touch | 100 | 0.558 | 0.242 | 0.618 | 6 / 4 / 2 / 2 | 768 / 2048 |
| 4 | 32 | touch | 25 | 0.522 | 0.220 | 0.521 | 4 / 4 / 2 / 4 | 512 / 2048 |
| 4 | 32 | M8 | 100 | 0.598 | 0.253 | 0.592 | 4 / 4 / 2 / 2 | 768 / 2560 |
| 4 | 32 | M8 | 25 | 0.634 | 0.261 | 0.637 | 2 / 2 / 2 / 2 | 512 / 2560 |
| 4 | 32 | M64 | 100 | 0.627 | 0.272 | 0.609 | 4 / 4 / 2 / 2 | 512 / 2560 |
| 4 | 32 | M64 | 25 | 0.670 | 0.282 | 0.671 | 2 / 2 / 2 / 2 | 512 / 2304 |
| 4 | 32 | delay 500 | 100 | 0.706 | 0.312 | 0.684 | 2 / 2 / 2 / 2 | 512 / 2304 |
| 4 | 32 | delay 500 | 25 | 0.727 | 0.322 | 0.729 | 2 / 2 / 2 / 2 | 512 / 2304 |
| 4 | 32 | delay 1000 | 100 | 0.799 | 0.403 | 0.773 | 2 / 2 / 2 / 2 | 512 / 2304 |
| 4 | 32 | delay 1000 | 25 | 0.802 | 0.416 | 0.802 | 2 / 2 / 2 / 2 | 512 / 2304 |
| 4 | 32 | delay 2000 | 100 | 0.866 | 0.531 | 0.838 | 2 / 2 / 2 / 2 | 512 / 2304 |
| 4 | 32 | delay 2000 | 25 | 0.868 | 0.540 | 0.869 | 2 / 2 / 2 / 2 | 512 / 2304 |
| 8 | 16 | touch | 100 | 0.546 | 0.124 | 1.010 | 4 / 4 / 2 / 2 | 512 / 3072 |
| 8 | 16 | touch | 25 | 0.560 | 0.146 | 0.833 | 4 / 4 / 2 / 4 | 512 / 3328 |
| 8 | 16 | M8 | 100 | 0.607 | 0.145 | 1.127 | 4 / 2 / 2 / 2 | 512 / 3584 |
| 8 | 16 | M8 | 25 | 0.611 | 0.148 | 0.910 | 2 / 2 / 2 / 2 | 512 / 4096 |
| 8 | 16 | M64 | 100 | 0.596 | 0.145 | 1.104 | 4 / 2 / 2 / 2 | 512 / 4352 |
| 8 | 16 | M64 | 25 | 0.608 | 0.146 | 0.905 | 2 / 2 / 2 / 2 | 512 / 4352 |
| 8 | 16 | delay 500 | 100 | 0.728 | 0.203 | 1.355 | 2 / 2 / 2 / 2 | 512 / 4096 |
| 8 | 16 | delay 500 | 25 | 0.727 | 0.204 | 1.086 | 2 / 2 / 2 / 2 | 512 / 4096 |
| 8 | 16 | delay 1000 | 100 | 0.799 | 0.276 | 1.492 | 2 / 2 / 2 / 2 | 512 / 4096 |
| 8 | 16 | delay 1000 | 25 | 0.799 | 0.278 | 1.195 | 2 / 2 / 2 / 2 | 512 / 4096 |
| 8 | 16 | delay 2000 | 100 | 0.867 | 0.385 | 1.620 | 2 / 2 / 2 / 2 | 512 / 4096 |
| 8 | 16 | delay 2000 | 25 | 0.867 | 0.387 | 1.297 | 2 / 2 / 2 / 2 | 512 / 4096 |
| 8 | 32 | touch | 100 | 0.492 | 0.125 | 0.894 | 4 / 4 / 2 / 2 | 768 / 3328 |
| 8 | 32 | touch | 25 | 0.542 | 0.136 | 0.805 | 4 / 4 / 2 / 4 | 512 / 3328 |
| 8 | 32 | M8 | 100 | 0.618 | 0.159 | 1.146 | 4 / 2 / 2 / 2 | 512 / 4352 |
| 8 | 32 | M8 | 25 | 0.650 | 0.161 | 0.970 | 2 / 2 / 2 / 2 | 512 / 4352 |
| 8 | 32 | M64 | 100 | 0.652 | 0.174 | 1.207 | 4 / 2 / 2 / 2 | 512 / 4352 |
| 8 | 32 | M64 | 25 | 0.677 | 0.175 | 1.008 | 2 / 2 / 2 / 2 | 512 / 4352 |
| 8 | 32 | delay 500 | 100 | 0.722 | 0.202 | 1.343 | 2 / 2 / 2 / 2 | 512 / 4096 |
| 8 | 32 | delay 500 | 25 | 0.731 | 0.204 | 1.090 | 2 / 2 / 2 / 2 | 512 / 4096 |
| 8 | 32 | delay 1000 | 100 | 0.800 | 0.274 | 1.492 | 2 / 2 / 2 / 2 | 512 / 4096 |
| 8 | 32 | delay 1000 | 25 | 0.801 | 0.277 | 1.197 | 2 / 2 / 2 / 2 | 512 / 4096 |
| 8 | 32 | delay 2000 | 100 | 0.867 | 0.384 | 1.620 | 2 / 2 / 2 / 2 | 512 / 4096 |
| 8 | 32 | delay 2000 | 25 | 0.868 | 0.387 | 1.299 | 2 / 2 / 2 / 2 | 512 / 4096 |

Slow-consumer losses below pair each k4 case with the identical grid point at zero stall. Entries give the median percentage loss across both page sizes, all consumer modes and active fractions for each supported depth. At depth eight only 16 KiB fits.

| Variant | Every pages | Stall ns | D2 | D4 | D6 | D8 |
|---|---|---|---|---|---|---|
| V2 | 8 | 1000 | 10.05% | 9.84% | 9.92% | 11.08% |
| V2 | 8 | 5000 | 32.50% | 31.45% | 31.23% | 33.16% |
| V2 | 32 | 1000 | 5.42% | 5.59% | 5.21% | 5.85% |
| V2 | 32 | 5000 | 11.72% | 11.16% | 11.42% | 12.37% |
| V3 | 8 | 1000 | -0.24% | 0.07% | 0.24% | 0.50% |
| V3 | 8 | 5000 | 10.09% | 10.97% | 11.18% | 13.23% |
| V3 | 32 | 1000 | -0.17% | -0.23% | -0.05% | -0.04% |
| V3 | 32 | 5000 | -0.03% | 0.84% | 1.23% | 1.80% |

**Observed**  V4 used two independent two-CTA groups. 48 cells fit, with 0.158–2.999 TB/s delivered. At k4, 16 KiB, D4 and full participation, touch delivery was 3.588 / 3.556 / 1.833 / 0.740 TB/s for V1 / V1g / V2 / V3. The V2 producer empty wait fraction was 83.70% and the consumer full wait fraction was 26.16%.

### P3. Remote register operands

**Question**  What does one reader consume from a single resident copy?

**Setup**  Each reader sweeps eight 16 KiB pages 32 times. The host interference column is the change in host_GBs against the same cluster without peer reads. Release is measured with the host waiting for the final peer.

Run `reports/m2/experiments/p3_remote_read/run.sh`. Source p3_remote_read.json, path 0 for vector reads, then paths 1/2/3 for local SS, local RS and remote RS. Per-SM readings are in sm_GBs.

| CS | Readers per host | GB/s each | B/cycle | Sum GB/s | Each with host GB/s | Host change | Release ns |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 13.89 | 6.96 | 918.8 | 13.9 | -1.98% | 512 |
| 4 | 1 | 13.59 | 6.81 | 412.7 | 13.6 | 2.48% | 512 |
| 4 | 2 | 13.57 | 6.80 | 826.2 | 13.6 | -0.93% | 512 |
| 4 | 3 | 13.06 | 6.55 | 1176.0 | 13.1 | -4.94% | 512 |

| CS | Readers | N | Cycles/page SS / local RS / remote RS | Remote GB/s | Remote / SS | Remote / K6 per SM |
|---|---|---|---|---|---|---|
| 2 | 1 | 8 | 708.7 / 1672.9 / 2643.7 | 12.4 | 26.81% | 0.73 |
| 2 | 1 | 16 | 724.8 / 1647.9 / 2651.1 | 12.3 | 27.34% | 0.73 |
| 2 | 1 | 32 | 714.5 / 1638.6 / 2632.7 | 12.4 | 27.14% | 0.74 |
| 2 | 1 | 64 | 803.5 / 1867.6 / 2722.6 | 12.0 | 29.51% | 0.71 |
| 4 | 1 | 8 | 702.8 / 1672.9 / 2662.3 | 12.3 | 26.40% | 0.73 |
| 4 | 1 | 16 | 724.8 / 1647.9 / 2670.8 | 12.2 | 27.14% | 0.73 |
| 4 | 1 | 32 | 710.5 / 1638.6 / 2651.7 | 12.3 | 26.79% | 0.73 |
| 4 | 1 | 64 | 803.5 / 1867.6 / 2742.3 | 11.9 | 29.30% | 0.71 |
| 4 | 2 | 8 | 702.8 / 1672.9 / 2922.1 | 11.2 | 24.05% | 0.66 |
| 4 | 2 | 16 | 727.8 / 1647.9 / 2939.9 | 11.1 | 24.75% | 0.66 |
| 4 | 2 | 32 | 710.5 / 1638.6 / 2934.7 | 11.1 | 24.21% | 0.66 |
| 4 | 2 | 64 | 803.5 / 1867.6 / 3003.6 | 10.9 | 26.75% | 0.64 |
| 4 | 3 | 8 | 702.8 / 1672.9 / 3015.3 | 10.8 | 23.31% | 0.64 |
| 4 | 3 | 16 | 724.8 / 1647.9 / 3022.0 | 10.8 | 23.98% | 0.64 |
| 4 | 3 | 32 | 710.5 / 1638.6 / 2970.3 | 11.0 | 23.92% | 0.65 |
| 4 | 3 | 64 | 803.5 / 1867.6 / 3051.8 | 10.7 | 26.33% | 0.63 |

**Observed**  At CS 2 the remote register path delivered 12.0–12.4 GB/s per reader across the four N values. The last column divides logical operand consumption by the private unicast share at 16 KiB and depth four. This comparison uses measured delivery, with no estimate of physical HBM transactions.

### P4. Accumulator suspension

**Question**  How long does a transfer occupy its sender and delay a continuation?

**Setup**  Each case moves 64×N floats. S1a and S1b use the same or another local group. S2a and S2b use peer stores or a bulk transfer. S3a and S3b use vector or bulk global operations. The isolated global rows below use different GPC components on opposite L2 sides.

Run `reports/m2/experiments/p4_state_move/run.sh`. Source p4_state_move.json, path indices 1 through 6, chain=0 except for extra_ns. The table gives the no-stream case, then the isolated background run and the two-groups-per-SM run. Equivalent bytes multiply latency by the reference_GBs header rate.

| Path | N | Median ns | p90 ns | Send cycles | Equiv B | S4 extra ns | With stream ns | Stream loss | Full GB/s |
|---|---|---|---|---|---|---|---|---|---|
| S1a | 8 | 293 | 293 | 391 | 4944 | 243 | 291 | -25.95% | 1056.0 |
| S1a | 16 | 436 | 436 | 624 | 7352 | 392 | 438 | -25.56% | 1778.5 |
| S1a | 32 | 520 | 521 | 745 | 8771 | 477 | 522 | -25.33% | 3072.0 |
| S1a | 64 | 721 | 722 | 980 | 12158 | 681 | 722 | -24.79% | 4505.6 |
| S1a | 128 | 1080 | 1081 | 1470 | 18230 | 1040 | 1082 | -25.25% | 5751.8 |
| S1b | 8 | 330 | 330 | 404 | 5565 | 234 | 330 | -25.61% | 938.7 |
| S1b | 16 | 460 | 467 | 699 | 7764 | 371 | 462 | -25.82% | 1469.2 |
| S1b | 32 | 473 | 474 | 828 | 7974 | 468 | 474 | -25.72% | 2503.1 |
| S1b | 64 | 743 | 745 | 1037 | 12539 | 695 | 750 | -24.74% | 3975.5 |
| S1b | 128 | 1069 | 1084 | 1619 | 18037 | 1066 | 1081 | -25.26% | 5406.7 |
| S2a | 8 | 256 | 512 | 408 | 4320 | 428 | 256 | -23.81% | 889.3 |
| S2a | 16 | 256 | 512 | 626 | 4320 | 532 | 512 | -24.67% | 1408.0 |
| S2a | 32 | 512 | 768 | 697 | 8639 | 630 | 512 | -24.49% | 2112.0 |
| S2a | 64 | 768 | 1024 | 894 | 12959 | 1050 | 768 | -23.94% | 2650.4 |
| S2a | 128 | 1280 | 1536 | 1698 | 21598 | 1689 | 1280 | -24.84% | 3037.5 |
| S2b | 8 | 512 | 512 | 493 | 8639 | 428 | 512 | -24.21% | 804.6 |
| S2b | 16 | 512 | 768 | 800 | 8639 | 660 | 768 | -24.31% | 1165.2 |
| S2b | 32 | 768 | 1024 | 1157 | 12959 | 1142 | 768 | -24.13% | 1689.6 |
| S2b | 64 | 1280 | 1280 | 1761 | 21598 | 1562 | 1280 | -24.10% | 2145.5 |
| S2b | 128 | 2048 | 2048 | 3020 | 34557 | 2201 | 2048 | -25.53% | 2599.4 |
| S3a | 8 | 1024 | 1280 | 1034 | 17278 | 1196 | 1280 | -23.37% | 272.5 |
| S3a | 16 | 1024 | 1280 | 1278 | 17278 | 1428 | 1280 | -24.18% | 603.4 |
| S3a | 32 | 1280 | 1280 | 1434 | 21598 | 1654 | 1280 | -24.96% | 1072.8 |
| S3a | 64 | 1280 | 1536 | 1721 | 21598 | 1818 | 1536 | -25.80% | 1590.2 |
| S3a | 128 | 1792 | 2048 | 2340 | 30237 | 2457 | 1792 | -25.92% | 1959.1 |
| S3b | 8 | 1280 | 1280 | 1225 | 21598 | 1452 | 1280 | -23.97% | 248.5 |
| S3b | 16 | 1664 | 1792 | 1508 | 28077 | 1684 | 1664 | -25.58% | 469.3 |
| S3b | 32 | 1536 | 1792 | 1758 | 25917 | 1910 | 1792 | -25.55% | 804.6 |
| S3b | 64 | 2048 | 2048 | 2232 | 34557 | 2330 | 2304 | -25.57% | 1175.4 |
| S3b | 128 | 2816 | 2816 | 3237 | 47515 | 2969 | 2816 | -25.98% | 1461.3 |

| Global route | N | Same TPC ns | Same GPC ns | Cross same side ns | Cross other side ns |
|---|---|---|---|---|---|
| S3a | 8 | 1280 | 1024 | 1152 | 1024 |
| S3a | 16 | 1024 | 1024 | 1024 | 1024 |
| S3a | 32 | 1280 | 1280 | 1280 | 1280 |
| S3a | 64 | 1280 | 1280 | 1280 | 1280 |
| S3a | 128 | 1792 | 1792 | 1792 | 1792 |
| S3b | 8 | 1280 | 1280 | 1280 | 1280 |
| S3b | 16 | 1536 | 1536 | 1536 | 1664 |
| S3b | 32 | 1536 | 1536 | 1536 | 1536 |
| S3b | 64 | 1792 | 1792 | 1792 | 2048 |
| S3b | 128 | 2816 | 2816 | 2816 | 2816 |

**Observed**  The full transfer cases report zero streaming SMs in both requested background settings. The isolated cases include background production and drain in the reported throughput. Negative loss indicates a higher sampled rate than the separate 50 µs control.

### P5. Reduction and activation

**Question**  How does the merge operation affect time and repeatability?

**Setup**  The clocks start at issue by the earliest and latest producers respectively. Each configuration repeats identical inputs 100 times. A pattern is a complete output bit string. No tolerance or value comparison enters this count.

Run `reports/m2/experiments/p5_reduce/run.sh`. Source p5_reduce.json. Entries use N=1/8/16/64 in that order. Times are median ns with no stream except where indicated. R2 has no activation variant.

| Method | P | First ns | Last ns | Issue cycles | Patterns | SwiGLU last ns | With stream last ns | Stream loss |
|---|---|---|---|---|---|---|---|---|
| R1 | 2 | 640 / 1024 / 1536 / 5376 | 512 / 1024 / 1536 / 5376 | 420 / 462 / 564 / 1492 | 1 / 1 / 1 / 1 | 1024 / 1536 / 2560 / 8960 | 768 / 1024 / 1536 / 5376 | -19.96% / -19.94% / -20.83% / -23.78% |
| R1 | 4 | 768 / 1280 / 2048 / 6656 | 768 / 1280 / 2048 / 6656 | 402 / 457 / 545 / 1497 | 1 / 1 / 1 / 1 | 1024 / 1792 / 3072 / 10240 | 768 / 1280 / 1920 / 6656 | -17.51% / -16.66% / -16.17% / -22.76% |
| R1 | 8 | 768 / 1280 / 2304 / 8192 | 768 / 1280 / 2304 / 8192 | 402 / 457 / 559 / 1480 | 1 / 1 / 1 / 1 | 1024 / 2048 / 3328 / 11776 | 768 / 1280 / 2304 / 8192 | -14.92% / -13.84% / -13.97% / -16.96% |
| R2 | 2 | 2304 / 2816 / 4608 / 15616 | 2304 / 2816 / 4608 / 15616 | 3076 / 3810 / 6446 / 21662 | 1 / 1 / 1 / 1 | — | 2304 / 2816 / 4608 / 15616 | -22.89% / -22.77% / -23.20% / -2.76% |
| R2 | 4 | 3072 / 4096 / 5888 / 17408 | 3072 / 4096 / 5888 / 17408 | 4375 / 5368 / 9072 / 28554 | 2 / 4 / 23 / 20 | — | 3072 / 3840 / 5888 / 17408 | -19.45% / -20.55% / -20.92% / -6.17% |
| R2 | 8 | 4096 / 6912 / 10752 / 32512 | 4096 / 6912 / 10496 / 32512 | 5329 / 11018 / 17960 / 57148 | 4 / 18 / 86 / 90 | — | 4096 / 6912 / 10752 / 32512 | -17.19% / -18.36% / -12.55% / -7.70% |
| R3 | 2 | 768 / 1280 / 1792 / 6144 | 768 / 1280 / 1792 / 6144 | 562 / 619 / 744 / 2058 | 1 / 1 / 1 / 1 | 1024 / 1792 / 2816 / 9984 | 768 / 1280 / 1792 / 6400 | -20.66% / -20.47% / -21.59% / -19.83% |
| R3 | 4 | 768 / 1280 / 2304 / 7680 | 768 / 1280 / 2048 / 7680 | 537 / 585 / 723 / 2052 | 1 / 1 / 1 / 1 | 1024 / 2048 / 3072 / 11008 | 768 / 1280 / 2304 / 7424 | -17.38% / -16.95% / -16.83% / -22.33% |
| R3 | 8 | 768 / 1536 / 2560 / 9216 | 768 / 1536 / 2560 / 8960 | 537 / 585 / 739 / 2054 | 1 / 1 / 1 / 1 | 1024 / 2048 / 3584 / 12544 | 768 / 1536 / 2560 / 8960 | -14.68% / -13.63% / -14.24% / -15.88% |
| R4 | 2 | 1792 / 2560 / 3328 / 11008 | 1792 / 2560 / 3328 / 11008 | 1889 / 1760 / 2196 / 3794 | 1 / 1 / 1 / 1 | 2048 / 3072 / 4352 / 14336 | 1792 / 2816 / 3584 / 14080 | -23.27% / -22.22% / -24.23% / -3.47% |
| R4 | 4 | 1792 / 2560 / 4096 / 11008 | 1792 / 2304 / 4096 / 11008 | 1844 / 1934 / 2131 / 3798 | 2 / 4 / 33 / 93 | 2048 / 2816 / 5120 / 14080 | 1792 / 2560 / 4352 / 13568 | -22.71% / -22.35% / -23.26% / -3.94% |
| R4 | 8 | 1792 / 2816 / 4096 / 11264 | 1792 / 2816 / 3840 / 11264 | 1757 / 1872 / 2078 / 3915 | 2 / 7 / 29 / 100 | 2048 / 3328 / 4864 / 14592 | 1792 / 2816 / 4096 / 16128 | -22.08% / -22.05% / -23.43% / -3.35% |
| R4 | 16 | 1536 / 2560 / 3328 / 11008 | 1536 / 2560 / 3072 / 11008 | 1766 / 1875 / 2082 / 3957 | 17 / 87 / 96 / 100 | 1792 / 3072 / 4096 / 14336 | 1792 / 2816 / 3328 / 17920 | -20.08% / -18.05% / -18.90% / -4.27% |
| R4 | 32 | 1792 / 2304 / 3584 / 11520 | 1536 / 2304 / 3584 / 11264 | 1758 / 1962 / 2342 / 4428 | 23 / 94 / 100 / 100 | 1792 / 2816 / 4352 / 14592 | 1792 / 2304 / 3584 / 12800 | -17.49% / -16.55% / -16.35% / -9.79% |
| R5 | 2 | 1792 / 2560 / 3328 / 10496 | 1792 / 2560 / 3328 / 10496 | 1761 / 1580 / 1952 / 2933 | 1 / 1 / 1 / 1 | 2048 / 3072 / 4096 / 13824 | 1792 / 2560 / 3584 / 13312 | -23.18% / -22.54% / -23.89% / -3.96% |
| R5 | 4 | 1792 / 2304 / 4096 / 10496 | 1792 / 2304 / 4096 / 10496 | 1735 / 1764 / 1895 / 2935 | 2 / 27 / 80 / 99 | 2048 / 2816 / 4864 / 13824 | 1792 / 2304 / 4096 / 13312 | -22.52% / -21.87% / -23.45% / -4.25% |
| R5 | 8 | 1792 / 2816 / 3840 / 10752 | 1792 / 2560 / 3840 / 10752 | 1628 / 1710 / 1809 / 3053 | 2 / 34 / 77 / 100 | 2048 / 3328 / 4608 / 14080 | 1792 / 2816 / 4096 / 17408 | -21.87% / -21.09% / -22.98% / -3.53% |
| R5 | 16 | 1536 / 2560 / 3072 / 10496 | 1536 / 2560 / 3072 / 10496 | 1641 / 1684 / 1818 / 3050 | 18 / 98 / 100 / 100 | 1792 / 3072 / 3840 / 13824 | 1536 / 2560 / 3328 / 17152 | -19.84% / -18.01% / -18.89% / -3.93% |
| R5 | 32 | 1536 / 2048 / 3328 / 10752 | 1536 / 2048 / 3328 / 10752 | 1632 / 1694 / 1972 / 3273 | 11 / 100 / 100 / 100 | 1792 / 2560 / 4352 / 14080 | 1792 / 2304 / 3328 / 12032 | -17.37% / -16.77% / -16.18% / -11.16% |
| R6 | 2 | 1536 / 2560 / 4096 / 13312 | 1536 / 2560 / 4096 / 13312 | 1750 / 1570 / 1942 / 2915 | 1 / 1 / 1 / 1 | 1792 / 3072 / 5120 / 16640 | 1536 / 2560 / 4352 / 26368 | -22.07% / -21.95% / -24.39% / -4.61% |
| R6 | 4 | 1536 / 2304 / 3328 / 10240 | 1408 / 2304 / 3328 / 10240 | 1724 / 1757 / 1890 / 2906 | 1 / 1 / 1 / 1 | 1792 / 2816 / 4352 / 13824 | 1536 / 2304 / 3584 / 19456 | -21.51% / -21.25% / -23.37% / -3.35% |
| R6 | 8 | 1536 / 2816 / 4096 / 12544 | 1536 / 2560 / 4096 / 12288 | 1614 / 1697 / 1795 / 2995 | 1 / 1 / 1 / 1 | 1792 / 3072 / 5120 / 16128 | 1536 / 2816 / 4352 / 31488 | -21.11% / -21.22% / -23.10% / -6.17% |
| R6 | 16 | 1536 / 2816 / 4608 / 15360 | 1536 / 2816 / 4608 / 15360 | 1621 / 1666 / 1813 / 2988 | 1 / 1 / 1 / 1 | 1792 / 3328 / 5376 / 18688 | 1536 / 3072 / 4608 / 31744 | -19.91% / -18.24% / -20.98% / -6.99% |
| R6 | 32 | 1792 / 4352 / 7168 / 25600 | 1792 / 4096 / 7168 / 25600 | 1625 / 1682 / 1839 / 3028 | 1 / 1 / 1 / 1 | 2048 / 4608 / 8192 / 28928 | 2048 / 4352 / 8576 / 53248 | -16.97% / -17.15% / -16.59% / -10.26% |

**Observed**  Maximum observed pattern counts per mechanism R1 through R6 over all settings were 1 / 100 / 1 / 100 / 100 / 1. A count of one describes only these trials. As in P4, the signed background loss compares throughput during the transfer with a separate 50 µs stream control. The measurement windows differ in duration. Negative values alone cannot establish a benefit from concurrent reductions.

### P6. Signaling, contention and polling

**Question**  What do explicit handoffs and contested increments cost?

**Setup**  A pair exchanges 1,000 round trips per repetition. Q1 reports the median of the 16 pair medians in each observed class. The labels near and far denote same and opposite inferred L2 sides. The middle three columns use exponential backoff with the indicated first sleep and a 1,024 ns cap.

Run `reports/m2/experiments/p6_signal/run.sh`. Source p6_signal.json. The Events baseline uses its production delay schedule. Q2 modes 0, 1 and 2 represent the cluster barrier, remote arrival and asynchronous increment respectively.

| Class | Tight ns | 32 ns | 256 ns | 1,024 ns | Events ns |
|---|---|---|---|---|---|
| cross_far | 690.2 | 768.0 | 1024.0 | 2047.9 | 1023.7 |
| cross_near | 690.5 | 768.0 | 1024.1 | 2048.0 | 1023.4 |
| gpc_near | 603.8 | 728.3 | 1023.9 | 2047.7 | 865.1 |
| tpc_near | 589.2 | 760.0 | 1023.8 | 2047.9 | 1023.5 |

| Q2 mode | CS | Cycles | ns |
|---|---|---|---|
| Barrier | 2 | 768.6 | 385.3 |
| Barrier | 4 | 785.0 | 393.5 |
| Barrier | 8 | 821.5 | 411.8 |
| Arrival | 2 | 998.0 | 500.3 |
| Async inc | 2 | 424.6 | 212.9 |

Q3 uses one issuing lane per participating CTA. Each cell gives median throughput in millions of operations or claims per second, and median ns per operation on the issuer. The last column uses one cache line per two-CTA cluster.

| CTAs | Order | Operation | One line | 128 random lines | Cluster |
|---|---|---|---|---|---|
| 1 | relaxed | add | 3.2 / 313.6 | 3.7 / 268.3 | 2.9 / 342.6 |
| 1 | relaxed | claim | 2.6 / 380.6 | 3.0 / 333.8 | 2.4 / 409.5 |
| 1 | acq_rel | add | 1.5 / 653.2 | 1.6 / 607.9 | 1.5 / 682.2 |
| 1 | acq_rel | claim | 1.4 / 720.6 | 1.5 / 674.2 | 1.3 / 749.5 |
| 8 | relaxed | add | 25.5 / 273.4 | 28.7 / 276.0 | 23.3 / 305.7 |
| 8 | relaxed | claim | 21.0 / 339.2 | 23.3 / 338.4 | 19.5 / 371.6 |
| 8 | acq_rel | add | 12.1 / 614.5 | 12.9 / 608.1 | 11.5 / 646.8 |
| 8 | acq_rel | claim | 11.0 / 676.8 | 11.7 / 672.2 | 10.5 / 712.0 |
| 32 | relaxed | add | 97.2 / 279.0 | 112.5 / 277.5 | 85.6 / 307.5 |
| 32 | relaxed | claim | 80.1 / 347.7 | 90.0 / 344.8 | 72.4 / 376.0 |
| 32 | acq_rel | add | 48.1 / 614.7 | 51.7 / 608.3 | 44.0 / 644.3 |
| 32 | acq_rel | claim | 43.6 / 682.8 | 46.8 / 678.7 | 40.3 / 708.8 |
| 132 | relaxed | add | 394.8 / 279.7 | 453.6 / 275.6 | 346.7 / 305.8 |
| 132 | relaxed | claim | 324.9 / 348.0 | 363.1 / 342.0 | 290.8 / 374.6 |
| 132 | acq_rel | add | 196.7 / 616.4 | 208.3 / 610.0 | 180.4 / 644.4 |
| 132 | acq_rel | claim | 177.6 / 684.8 | 187.7 / 676.6 | 165.4 / 714.0 |

| Q4 pollers | First sleep ns | Stream GB/s | Loss | Wake ns | Wake p90 ns |
|---|---|---|---|---|---|
| 8 | 0 | 2957.9 | -0.08% | 1536 | 2048 |
| 8 | 32 | 2961.4 | -0.20% | 2304 | 3328 |
| 8 | 256 | 2956.5 | -0.04% | 2304 | 3328 |
| 8 | 1024 | 2965.6 | -0.34% | 2304 | 3072 |
| 32 | 0 | 2666.6 | -0.20% | 1280 | 1792 |
| 32 | 32 | 2663.9 | -0.09% | 2048 | 2560 |
| 32 | 256 | 2664.0 | -0.10% | 2304 | 3072 |
| 32 | 1024 | 2661.2 | 0.01% | 2304 | 3072 |
| 66 | 0 | 1867.0 | 0.09% | 1024 | 1280 |
| 66 | 32 | 1868.5 | 0.01% | 1792 | 2816 |
| 66 | 256 | 1867.9 | 0.04% | 1792 | 2560 |
| 66 | 1024 | 1869.0 | -0.01% | 1792 | 2560 |

**Observed**  The no-poll controls use sleep=-1 in Q4. Across polling settings, the signed bandwidth loss ranged from −0.34% to 0.09% relative to the matched controls.

### P7. L2 retention and partition evidence

**Question**  How long after the first access does another SM still observe hot-like service?

**Setup**  L3 ran first, immediately after P1. One lane per SM chased the same 4,096 lines in a warmed 64 MiB allocation. The map correlates clipped latency vectors. L1 classifies each page relative to paired hot/cold controls. A prefetch delay starts at submission. The curves can be nonmonotonic. The threshold crossing is the first sampled delay below the indicated fraction. A zero means the estimated hit rate was already below threshold in the zero-delay measurement. The >100 mark means there was no crossing.

Run `reports/m2/experiments/p7_l2/run.sh`. Sources p7_l2_map.json (cycles, side, centers_cycles and near_fraction), p7_l2_&lt;GPU&gt;.json (hit, page_hit, threshold_ns and bg_GBs). The two controls and the no-background L4 cases have their own mode and bg fields.

| GPU | KiB | Policy | Hit % at 0 / 2 / 5 / 10 / 20 / 50 / 100 µs | First below 90% (µs) | First below 50% (µs) | BG GB/s | Loss vs p0 |
|---|---|---|---|---|---|---|---|
| 0 | 512 | p0 | 51.9 / 51.6 / 53.8 / 53.8 / 52.9 / 50.7 / 74.9 | 0 | >100 | 2719.7 | 0.00% |
| 0 | 512 | p1 | 94.4 / 95.3 / 95.7 / 96.4 / 97.0 / 95.7 / 97.1 | >100 | >100 | 2592.7 | 4.67% |
| 0 | 512 | p2 | 94.0 / 94.1 / 94.1 / 94.1 / 94.1 / 90.1 / 94.8 | >100 | >100 | 2724.6 | -0.18% |
| 0 | 512 | p1+p2 | 95.2 / 94.2 / 94.0 / 93.2 / 93.1 / 92.0 / 94.7 | >100 | >100 | 2720.6 | -0.03% |
| 0 | 512 | p3 | 65.7 / 69.6 / 73.2 / 81.2 / 92.3 / 96.9 / 96.8 | 0 | >100 | 2406.3 | 11.52% |
| 0 | 4096 | p0 | 13.0 / 13.6 / 13.7 / 13.7 / 13.9 / 14.6 / 14.4 | 0 | 0 | 2950.7 | 0.00% |
| 0 | 4096 | p1 | 77.5 / 75.7 / 72.1 / 61.3 / 50.6 / 28.7 / 14.7 | 0 | 50 | 2937.1 | 0.46% |
| 0 | 4096 | p2 | 85.4 / 85.1 / 85.8 / 84.6 / 85.6 / 86.3 / 84.0 | 0 | >100 | 2878.4 | 2.45% |
| 0 | 4096 | p1+p2 | 83.2 / 82.7 / 83.3 / 82.8 / 82.7 / 82.5 / 84.2 | 0 | >100 | 2854.9 | 3.25% |
| 0 | 4096 | p3 | 52.3 / 17.8 / 12.8 / 11.9 / 11.5 / 10.9 / 11.5 | 0 | 2 | 2889.2 | 2.09% |
| 1 | 512 | p0 | 66.1 / 67.2 / 66.9 / 65.8 / 66.6 / 60.1 / 79.1 | 0 | >100 | 2725.3 | 0.00% |
| 1 | 512 | p1 | 96.6 / 96.4 / 96.4 / 97.2 / 97.6 / 98.7 / 97.9 | >100 | >100 | 2597.5 | 4.69% |
| 1 | 512 | p2 | 98.4 / 97.5 / 98.4 / 98.3 / 99.0 / 99.1 / 99.1 | >100 | >100 | 2720.4 | 0.18% |
| 1 | 512 | p1+p2 | 97.9 / 98.0 / 97.8 / 97.7 / 98.3 / 97.9 / 98.8 | >100 | >100 | 2722.1 | 0.12% |
| 1 | 512 | p3 | 74.5 / 77.8 / 80.5 / 89.4 / 95.7 / 98.4 / 98.5 | 0 | >100 | 2452.8 | 10.00% |
| 1 | 4096 | p0 | 12.9 / 13.2 / 12.8 / 13.5 / 14.0 / 14.6 / 13.0 | 0 | 0 | 2965.9 | 0.00% |
| 1 | 4096 | p1 | 89.5 / 88.5 / 87.5 / 83.9 / 81.7 / 48.2 / 16.2 | 0 | 50 | 2945.4 | 0.69% |
| 1 | 4096 | p2 | 89.0 / 89.2 / 89.0 / 89.2 / 89.7 / 88.5 / 86.8 | 0 | >100 | 2881.3 | 2.86% |
| 1 | 4096 | p1+p2 | 93.5 / 93.1 / 93.6 / 93.5 / 94.3 / 94.5 / 96.0 | >100 | >100 | 2861.2 | 3.53% |
| 1 | 4096 | p3 | 69.6 / 42.0 / 25.4 / 16.6 / 14.2 / 11.3 / 11.7 | 0 | 2 | 2899.3 | 2.25% |
| 2 | 512 | p0 | 67.1 / 67.1 / 67.4 / 64.3 / 65.5 / 61.7 / 80.0 | 0 | >100 | 2721.6 | 0.00% |
| 2 | 512 | p1 | 96.4 / 96.4 / 96.6 / 97.5 / 97.6 / 99.1 / 98.1 | >100 | >100 | 2591.7 | 4.77% |
| 2 | 512 | p2 | 97.0 / 97.4 / 97.5 / 97.8 / 98.4 / 98.6 / 99.0 | >100 | >100 | 2720.5 | 0.04% |
| 2 | 512 | p1+p2 | 97.7 / 97.5 / 97.7 / 97.7 / 98.5 / 99.2 / 98.6 | >100 | >100 | 2729.6 | -0.30% |
| 2 | 512 | p3 | 74.6 / 78.0 / 82.0 / 90.1 / 96.2 / 98.3 / 98.5 | 0 | >100 | 2450.4 | 9.96% |
| 2 | 4096 | p0 | 12.2 / 12.2 / 12.5 / 12.7 / 13.2 / 13.9 / 12.9 | 0 | 0 | 2960.4 | 0.00% |
| 2 | 4096 | p1 | 90.5 / 90.0 / 87.7 / 83.9 / 80.9 / 50.1 / 16.1 | 5 | 100 | 2939.7 | 0.70% |
| 2 | 4096 | p2 | 89.1 / 89.1 / 89.0 / 89.1 / 89.8 / 89.0 / 87.4 | 0 | >100 | 2874.4 | 2.91% |
| 2 | 4096 | p1+p2 | 92.8 / 93.2 / 93.0 / 93.5 / 93.6 / 94.5 / 95.7 | >100 | >100 | 2858.4 | 3.45% |
| 2 | 4096 | p3 | 68.2 / 41.2 / 27.2 / 17.5 / 15.2 / 11.4 / 10.8 | 0 | 2 | 2891.5 | 2.33% |

Side 0 SMs — 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 32, 33, 34, 35, 36, 37, 38, 39, 48, 49, 50, 51, 52, 53, 54, 55, 64, 65, 66, 67, 68, 69, 78, 79, 80, 81, 82, 83, 92, 93, 94, 95, 96, 97, 106, 107, 108, 109, 110, 111, 124, 125, 126, 127, 128, 129, 130, 131.

Side 1 SMs — 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31, 40, 41, 42, 43, 44, 45, 46, 47, 56, 57, 58, 59, 60, 61, 62, 63, 70, 71, 72, 73, 74, 75, 76, 77, 84, 85, 86, 87, 88, 89, 90, 91, 98, 99, 100, 101, 102, 103, 104, 105, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123.

**Observed**  Across SMs the two latency centers had medians 297.1 and 327.0 cycles. The near-line fraction ranged over 41.0–62.0%. L4 measured these second-reader rates without background traffic. The HBM multiplier is unobserved.

| L4 pair | Sides | Threshold ns | Hit % | Median ns |
|---|---|---|---|---|
| 0 → 2 | same | 370.9 | 100.00% | 238.6 |
| 0 → 8 | opposite | 370.9 | 99.61% | 323.3 |

### P8. Dispatch and code size

**Question**  At what active code volume do command costs increase?

**Setup**  One producer and a four-warp consumer exchange 1,024 32-byte commands through 16 slots. Each K uses the first K independent handlers. Every method has identical command counts per variant. A run length of zero identifies a balanced random shuffle.

Run `reports/m2/experiments/p8_dispatch/run.sh`. Source p8_dispatch.json. delta is cycles_command.median minus the mean of the matched direct medians. The device.sass_bytes table uses ELF function offsets and counts FFMA and BRX instructions in cuobjdump disassembly. Raw register and spill diagnostics appear under device.ptxas.

| Handlers | Kernel bytes | Handler bytes | Switch BRX | K at largest rise | Active B | Rise |
|---|---|---|---|---|---|---|
| MMA | 1062656 | 1280–6672 | 31 | 64 | 223728 | 107.76% |
| 32 FMA | 1062656 | 544–544 | 31 | 64 | 34816 | 3.08% |
| 128 FMA | 1062656 | 2080–2080 | 31 | 64 | 133120 | 12.21% |
| 512 FMA | 1062656 | 8224–8224 | 31 | 32 | 263168 | 17.11% |

| Handler | Dispatch | Run | K1 | K2 | K4 | K8 | K16 | K32 | K64 |
|---|---|---|---|---|---|---|---|---|---|
| MMA | switch | shuffle | 297.9 | 330.2 | 373.5 | 399.2 | 412.9 | 435.3 | 658.6 |
| MMA | switch | 1 | 297.9 | 341.7 | 377.2 | 397.8 | 407.3 | 404.0 | 499.1 |
| MMA | switch | 4 | 297.9 | 322.3 | 352.4 | 383.9 | 403.0 | 406.8 | 429.8 |
| MMA | switch | 16 | 297.9 | 317.4 | 345.9 | 381.9 | 400.5 | 397.7 | 405.5 |
| MMA | pointer | shuffle | 393.3 | 396.4 | 402.4 | 407.2 | 413.8 | 432.8 | 570.8 |
| MMA | pointer | 1 | 393.0 | 400.3 | 405.5 | 404.0 | 418.5 | 407.5 | 507.5 |
| MMA | pointer | 4 | 392.7 | 395.9 | 394.8 | 392.5 | 390.6 | 391.6 | 408.4 |
| MMA | pointer | 16 | 393.1 | 395.0 | 392.5 | 391.2 | 386.5 | 390.0 | 384.9 |
| 32 FMA | switch | shuffle | 204.2 | 218.2 | 241.6 | 255.9 | 270.8 | 293.3 | 320.3 |
| 32 FMA | switch | 1 | 204.3 | 221.6 | 255.4 | 259.2 | 260.6 | 270.9 | 275.7 |
| 32 FMA | switch | 4 | 204.3 | 212.1 | 219.3 | 229.3 | 239.8 | 252.9 | 270.3 |
| 32 FMA | switch | 16 | 204.2 | 205.1 | 210.9 | 221.5 | 232.8 | 247.2 | 263.7 |
| 32 FMA | pointer | shuffle | 253.1 | 251.2 | 252.6 | 264.7 | 269.6 | 276.3 | 301.1 |
| 32 FMA | pointer | 1 | 253.1 | 251.2 | 254.8 | 268.8 | 265.9 | 265.4 | 283.3 |
| 32 FMA | pointer | 4 | 253.1 | 251.2 | 252.6 | 256.6 | 258.2 | 260.8 | 278.6 |
| 32 FMA | pointer | 16 | 253.1 | 251.2 | 252.2 | 254.5 | 256.7 | 259.2 | 277.4 |
| 128 FMA | switch | shuffle | 376.2 | 390.6 | 393.8 | 407.2 | 433.1 | 433.1 | 586.4 |
| 128 FMA | switch | 1 | 376.3 | 385.5 | 394.9 | 411.7 | 427.4 | 428.4 | 508.2 |
| 128 FMA | switch | 4 | 376.3 | 382.0 | 391.1 | 401.4 | 409.8 | 418.9 | 430.3 |
| 128 FMA | switch | 16 | 376.3 | 381.1 | 389.7 | 398.4 | 408.3 | 415.8 | 425.3 |
| 128 FMA | pointer | shuffle | 361.6 | 374.5 | 381.0 | 385.6 | 395.3 | 414.0 | 477.6 |
| 128 FMA | pointer | 1 | 361.4 | 389.4 | 388.0 | 387.5 | 402.3 | 393.8 | 455.7 |
| 128 FMA | pointer | 4 | 361.4 | 367.3 | 367.1 | 368.7 | 371.8 | 372.3 | 401.8 |
| 128 FMA | pointer | 16 | 361.4 | 362.4 | 362.9 | 363.1 | 363.8 | 366.6 | 389.1 |
| 512 FMA | switch | shuffle | 361.0 | 355.6 | 375.5 | 413.3 | 559.3 | 1066.9 | 1406.0 |
| 512 FMA | switch | 1 | 360.8 | 371.1 | 407.2 | 464.7 | 920.2 | 1206.7 | 1198.4 |
| 512 FMA | switch | 4 | 360.9 | 354.5 | 363.5 | 387.3 | 519.8 | 584.8 | 593.7 |
| 512 FMA | switch | 16 | 361.0 | 354.9 | 362.6 | 375.1 | 407.5 | 427.1 | 442.3 |
| 512 FMA | pointer | shuffle | 374.1 | 384.8 | 396.0 | 415.3 | 526.1 | 964.9 | 1201.3 |
| 512 FMA | pointer | 1 | 374.1 | 397.7 | 424.9 | 418.7 | 737.9 | 1201.6 | 1170.5 |
| 512 FMA | pointer | 4 | 374.2 | 375.4 | 386.0 | 396.5 | 474.3 | 576.9 | 569.5 |
| 512 FMA | pointer | 16 | 374.1 | 372.7 | 376.2 | 379.9 | 402.4 | 423.0 | 420.5 |

**Observed**  The largest rises compare adjacent K values for the random switch stream using total cycles per command. The largest step is a descriptive change point. The instruction-stall counter was unavailable. ptxas also reported WGMMA serialization around external calls and stack spills. The timing alone cannot attribute a rise uniquely to instruction-cache misses.

### P9. Replicated planning

**Question**  How long does the last SM take to construct its slice?

**Setup**  One 384-thread CTA per SM uses 32, 128 or 384 planning threads. Shared histograms, two prefix scans and ordered compaction precede two binary searches. Each command covers a projection subrange. Uniform and Zipf sampling use independent pairs. The hot distribution fixes half the pairs at expert zero.

Run `reports/m2/experiments/p9_plan/run.sh`. Source p9_plan.json. The cells report median max_ns in µs over repetitions. The final column gives median readiness skew in ns in the same thread order. Arrays cta_cycles and cta_ns follow device.sm_ids.

| Experts | B | Distribution | 1 warp | 4 warps | CTA | Skew ns |
|---|---|---|---|---|---|---|
| 64 | 1 | uniform | 4.587 | 3.879 | 4.460 | 288 / 288 / 448 |
| 64 | 1 | zipf | 4.560 | 3.861 | 4.379 | 288 / 288 / 448 |
| 64 | 1 | hot | 4.585 | 3.849 | 4.371 | 288 / 288 / 448 |
| 64 | 4 | uniform | 4.732 | 4.024 | 4.628 | 288 / 288 / 448 |
| 64 | 4 | zipf | 4.622 | 3.936 | 4.530 | 288 / 288 / 448 |
| 64 | 4 | hot | 4.649 | 3.940 | 4.543 | 288 / 288 / 448 |
| 64 | 16 | uniform | 5.355 | 4.114 | 4.720 | 288 / 288 / 448 |
| 64 | 16 | zipf | 5.272 | 4.037 | 4.635 | 288 / 288 / 448 |
| 64 | 16 | hot | 5.334 | 4.106 | 4.679 | 288 / 288 / 448 |
| 64 | 64 | uniform | 7.404 | 4.598 | 4.885 | 288 / 288 / 448 |
| 64 | 64 | zipf | 7.425 | 4.603 | 4.890 | 288 / 288 / 448 |
| 64 | 64 | hot | 7.403 | 4.601 | 4.883 | 288 / 288 / 448 |
| 64 | 256 | uniform | 15.814 | 6.596 | 5.535 | 288 / 288 / 448 |
| 64 | 256 | zipf | 15.816 | 6.595 | 5.526 | 288 / 288 / 448 |
| 64 | 256 | hot | 15.817 | 6.594 | 5.541 | 288 / 288 / 448 |
| 128 | 1 | uniform | 6.316 | 4.284 | 4.886 | 288 / 288 / 448 |
| 128 | 1 | zipf | 6.256 | 4.264 | 4.801 | 288 / 288 / 448 |
| 128 | 1 | hot | 6.255 | 4.251 | 4.804 | 288 / 288 / 448 |
| 128 | 4 | uniform | 6.462 | 4.431 | 5.040 | 288 / 288 / 448 |
| 128 | 4 | zipf | 6.319 | 4.347 | 4.952 | 288 / 288 / 448 |
| 128 | 4 | hot | 6.379 | 4.347 | 4.959 | 288 / 288 / 448 |
| 128 | 16 | uniform | 7.151 | 4.572 | 5.186 | 288 / 288 / 448 |
| 128 | 16 | zipf | 7.063 | 4.507 | 5.107 | 288 / 288 / 448 |
| 128 | 16 | hot | 7.081 | 4.510 | 5.108 | 288 / 288 / 448 |
| 128 | 64 | uniform | 9.209 | 5.095 | 5.380 | 288 / 288 / 448 |
| 128 | 64 | zipf | 9.235 | 5.062 | 5.354 | 288 / 288 / 448 |
| 128 | 64 | hot | 9.240 | 5.094 | 5.388 | 288 / 288 / 448 |
| 128 | 256 | uniform | 17.612 | 7.087 | 6.043 | 288 / 288 / 448 |
| 128 | 256 | zipf | 17.630 | 7.094 | 6.043 | 288 / 288 / 448 |
| 128 | 256 | hot | 17.608 | 7.090 | 6.040 | 288 / 288 / 448 |
| 256 | 1 | uniform | 10.927 | 5.714 | 5.465 | 288 / 288 / 448 |
| 256 | 1 | zipf | 10.837 | 5.665 | 5.406 | 288 / 288 / 448 |
| 256 | 1 | hot | 10.866 | 5.660 | 5.431 | 288 / 288 / 448 |
| 256 | 4 | uniform | 11.134 | 5.864 | 5.598 | 288 / 288 / 448 |
| 256 | 4 | zipf | 10.900 | 5.749 | 5.530 | 288 / 288 / 448 |
| 256 | 4 | hot | 11.134 | 5.845 | 5.531 | 288 / 288 / 448 |
| 256 | 16 | uniform | 11.837 | 6.022 | 5.754 | 288 / 288 / 448 |
| 256 | 16 | zipf | 11.746 | 5.940 | 5.654 | 288 / 288 / 448 |
| 256 | 16 | hot | 11.755 | 5.943 | 5.675 | 288 / 288 / 448 |
| 256 | 64 | uniform | 14.001 | 6.598 | 6.021 | 288 / 288 / 448 |
| 256 | 64 | zipf | 13.910 | 6.524 | 5.923 | 288 / 288 / 448 |
| 256 | 64 | hot | 13.959 | 6.573 | 5.986 | 288 / 288 / 448 |
| 256 | 256 | uniform | 22.334 | 8.594 | 6.690 | 288 / 288 / 448 |
| 256 | 256 | zipf | 22.394 | 8.591 | 6.685 | 288 / 288 / 448 |
| 256 | 256 | hot | 22.374 | 8.605 | 6.697 | 288 / 288 / 448 |

**Observed**  The median maximum per-SM planning time ranged over 3.849–22.394 µs. The interval starts after observing the ready flag and ends at the command-table barrier.

### ISA acceptance and device capabilities

**Question**  Which forms can the installed assembler encode?

**Setup**  Each independent PTX 8.7 input is assembled for every a/f target advertised by ptxas. A successful assembly may still generate a warning. Only the H800 column describes execution.

Run `reports/m2/experiments/isa_matrix/run.sh`. Source isa_matrix.json, rows grouped by target and form. The device fields come from p1_topology_0.json. The library tests and probe timings supply the H800 evidence.

| Feature or input | H800 execution | sm_100a | sm_101a | sm_120a | sm_90a |
|---|---|---|---|---|---|
| Cluster launch | CS 16 opt-in | — | — | — | — |
| CTA opt-in bytes | 232448 | — | — | — | — |
| L2 bytes | 52428800 | — | — | — | — |
| SMs | 132 | — | — | — | — |
| atom_add_relaxed_gpu | exercised | yes | yes | yes | yes |
| bulk_add | exercised | yes | yes | yes | yes |
| bulk_commit | exercised | yes | yes | yes | yes |
| bulk_in | exercised | yes | yes | yes | yes |
| bulk_out | exercised | yes | yes | yes | yes |
| bulk_peer | exercised | yes | yes | yes | yes |
| bulk_wait | exercised | yes | yes | yes | yes |
| clc_query | not run | yes | yes | yes | no |
| clc_try | not run | yes | yes | yes | no |
| cluster_arrive | exercised | yes | yes | yes | yes |
| cluster_id | exercised | yes | yes | yes | yes |
| cluster_rank | exercised | yes | yes | yes | yes |
| cluster_try_wait | exercised | yes | yes | yes | yes |
| cluster_wait | exercised | yes | yes | yes | yes |
| elect | exercised | yes | yes | yes | yes |
| evict_first | exercised | yes | yes | yes | yes |
| evict_last | exercised | yes | yes | yes | yes |
| launch_dependents | exercised | yes | yes | yes | yes |
| ld_cg | exercised | yes | yes | yes | yes |
| ld_cluster | exercised | yes | yes | yes | yes |
| ld_global | exercised | yes | yes | yes | yes |
| ld_shared | exercised | yes | yes | yes | yes |
| mapa | exercised | yes | yes | yes | yes |
| prefetch_l2 | exercised | yes | yes | yes | yes |
| red_async_inc | exercised | yes | yes | yes | yes |
| red_cluster | exercised | yes | yes | yes | yes |
| red_vector | exercised | yes | yes | yes | yes |
| remote_arrive | exercised | yes | yes | yes | yes |
| setmaxnreg | M1.5 E5 | yes* | yes* | yes* | yes* |
| sm_id | exercised | yes | yes | yes | yes |
| sm_id_limit | exercised | yes | yes | yes | yes |
| st_async | exercised | yes | yes | yes | yes |
| st_global | exercised | yes | yes | yes | yes |
| st_release_gpu | exercised | yes | yes | yes | yes |
| st_shared | exercised | yes | yes | yes | yes |
| tcgen05_alloc | not run | yes | yes | no | no |
| tcgen05_mma | not run | yes | yes | no | no |
| tma_hint | exercised | yes | yes | yes | yes |
| tma_multicast | exercised | yes | yes | yes* | yes |
| wait_dependency | exercised | yes | yes | yes | yes |
| wgmma_rs | exercised | no | no | no | yes |
| wgmma_ss | exercised | no | no | no | yes |

**Observed**  An asterisk marks an accepted input with ptxas messages. Standalone setmaxnreg can be ignored by ptxas in a minimal entry. The earlier [switch experiment](../m1.5/REPORT.md) records the device behavior. tcgen05_alloc tests tensor memory allocation. CLC and tcgen05 are assembler-only in this milestone. The offline sm_120a column cannot establish runtime support or establish a discrepancy in targets/sm120a.yaml.

### Diagnostics and comparison with the reference measurements

| Record family | Status | Code | Rows | Condition |
|---|---|---|---|---|
| over_coop | error | 720 | 240 | Capacity plus one cluster exceeds the cooperative limit. |
| over_normal | timeout | — | 240 | The first wave cannot reach the requested count before the watchdog. |
| ncu | error | — | 8 | The driver denies performance counters to this session. |

All 240 ordinary overfill timeouts are intentional residency observations. The target is one cluster larger than API capacity. Observed arrivals fall short by 1–16 CTAs at the one-second limit. Each p1_topology file records the SM, arrival count and start skew. The cooperative launches return cudaErrorCooperativeLaunchTooLarge before execution.

The 324 rejected page configurations requested 262272–532736 dynamic shared bytes including ring barriers. The driver returned cudaErrorInvalidValue at the opt-in request. V4 reserves both slot segments. No smaller depth was substituted. The separate ISA rejections are the cells marked no above. The assembler message for each is preserved in isa_matrix.json.

Online metric discovery returned ERR_NVGPUCTRPERM in 8 driver records. [env.txt](env.txt) includes the profiler version and permission state. All six metric names were checked with `ncu --query-metrics --chip gh100 --query-metrics-mode all`. The missing columns are DRAM reads and writes, L2 read sectors, hit sectors, reduction sectors and the no-instruction stall fraction. No counter-based traffic estimates are inferred from timing.

**Topology.** The [physical non-idealities study](https://arxiv.org/abs/2610.37466) gives a 124-SM eligible set and 120 simultaneous SMs for the larger portable clusters. Across all policies and reservations the observed union for CS 4/8/16 contained 132 / 132 / 132 / 132 SMs by device. K1 gives simultaneous coverage. The [reported size-16 launch](https://forums.developer.nvidia.com/t/why-is-the-amount-of-thread-blocks-per-cluster-and-the-dynamic-shared-memory-that-i-can-allocate-much-lower-than-expected/316095) used a different shared reservation. At 200 KiB, 112 CTAs launched and 128 returned code 720 for CS 16 on all four devices.

**Page throughput.** [When and Why to Use TMA, Figure 6](https://arxiv.org/pdf/2610.34907) compares redundant unicast with leader multicast on H100. The supplied 1.3–2.2× envelope applies to that streaming test. The following values are V1 / V2 at 16 KiB, D4, full activity. The last column groups all matched rows including both active fractions, both page sizes and each supported depth. An outlier is below 0.7 × 1.3 or above 1.3 × 2.2.

| Consumer | k2 | k4 | k8 | All ratios | Outside band |
|---|---|---|---|---|---|
| touch | 1.71 | 1.96 | 1.83 | 1.28–2.08 | 0/42 |
| M8 | 1.66 | 1.68 | 1.65 | 1.35–1.74 | 0/42 |
| M64 | 1.77 | 1.76 | 1.68 | 1.37–1.81 | 0/42 |
| 500 ns | 1.41 | 1.39 | 1.37 | 1.30–1.45 | 0/42 |
| 1000 ns | 1.26 | 1.25 | 1.25 | 1.25–1.29 | 0/42 |
| 2000 ns | 1.15 | 1.15 | 1.15 | 1.15–1.17 | 0/42 |

**Measured contributors.** At k4, 16 KiB, D4, V2 spends 83.70% of producer time waiting for release with touch consumers, and 90.38% with a 2 µs delay. The multicast ring must collect all consumer releases before reuse. Both unicast and multicast include the injected delays, MMA work, a 64-page fill and drain, and telemetry stores in the timing. Increasing the common consumer interval pushes the ratio toward one. Partial activity also changes the demand for shared bandwidth. These costs and the H800 device differ from the reference setup. The lack of traffic counters prevents a causal split between memory traffic and release costs.

**Latency definitions.** The [Hopper microbenchmark study](https://arxiv.org/html/2501.12084v2) reports 181 cycles for a scalar peer access and 1,110 cycles for a global store/load. Our Q1 tight-poll half round trip has a median 1226 cycles using the sending SM calibration. The Q2 arrival and asynchronous increment cases measure 998 and 425 cycles. These protocols include signaling, acquiring and watchdog polling. P3 deliberately pipelines vector reads and reports bandwidth, so dividing those cycles by the load count would measure throughput. The L3 centers above use simultaneous, identical chains on all SMs with per-access timestamp and sample stores. The reported PCIe near/far values of 258/414 cycles are a scale comparison only.

## Open issues

1. Performance counter access is restricted. The profiler rows and env.txt contain ERR_NVGPUCTRPERM. The M3 measurement follow-up needs an environment with counter access for K7, K18, reduction traffic and the K19 instruction-stall attribution.

2. The launch union cannot establish physical GPC membership for the isolated pairs. P1 stores the components and idle sets. Any M3 work using those SMs as classified pairs needs additional topology evidence.

3. The compiler reports WGMMA serialization and spills in P8. The handler footprints and diagnostics are archived with the timing. Any M3 attribution of the observed dispatch changes must distinguish these effects from instruction fetch.
