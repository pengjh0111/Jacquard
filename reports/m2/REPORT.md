# M2 hardware measurements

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
