# E6. Correctness and observability

## Setup

Use the clean [gate](../../check.log) at the measured code revision. Each diagnostic overhead uses separate single-layer graphs on the same device and data. The timings exclude host decoding. The log path includes allocating and zeroing the output via graph capture.

## Results

The Python suite passed 371 tests with 1 skip. The checkpoint variable was unset. The primary grid has 150 W1 cases and another 200 cases on W2–W5 including an extra length of 64. Both controller counts run the property checker, repeated calls and graph replay. One stress case runs two routes, each with 1,000 eager calls and 1,000 replays. It checks every ledger for one issue and a completion per expected ID. Complete plancheck runs before and after the repeated calls. No test tolerance changed.

[BF16 slot test](combine.log) reported `max_abs_slots=0.0164470673 max_abs_output=0.0296049118 max_abs_reference=10.0789471`. Slot error measures the ordered FP32 sum of rounded contributions against the unrounded sum. Output error adds final BF16 storage. The CUDA test also checks equality to the rounded-slot oracle under independently delayed arrivals. The graph comparison records end-to-end errors in [admission data](../E1/current/).

| Equal-cut comparison | Scope | Result |
|---|---|---|
| Row N = 8, 16, 32 | W1 B=64, all-same, both controller counts | Bitwise equal |
| Token as M vs row | test_token_m at matched cuts | Bitwise equal |
| Weight sharing vs single row N=16 | test_pairs with matched cuts | Bitwise equal |
| Activation sharing vs S=2 | test_pairs with matched cuts | Bitwise equal |
| Other family pairs or changes of cuts | No matched grouping | Unconfirmed, numerical reference where exercised |

| Instrument | Median incremental µs | p10 | p90 |
|---|---:|---:|---:|
| timestamps | 5.088 | -18.472 | 46.936 |
| plan | 124.176 | 101.680 | 264.248 |
| trace | 20.856 | -27.152 | 82.024 |

![Instrumentation](summary.svg)

## Field coverage

[Machine-readable values](../coverage.json) are collected from actual launches. Array and object entries are distinct complete values. Only the launch cluster, fixed placement and complete strategy list are specified as singleton fields.

| Schedule field | Distinct | Values or range |
|---|---:|---|
| `compile.cluster` | 1 | 1 |
| `compile.controllers` | 2 | 0, 1 |
| `compile.entries` | 8 | See recorded arrays |
| `compile.fragments.capacity` | 2 | 1, 2 |
| `compile.fragments.scan_limit` | 2 | 1, 2 |
| `compile.inbox.capacity` | 6 | 8, 40, 64, 80, 128, 256 |
| `compile.kernel.max_parts` | 2 | 2, 3 |
| `compile.kernel.threads` | 2 | 256, 384 |
| `compile.kernel.warpgroups` | 2 | 2, 3 |
| `compile.modes` | 14 | See recorded arrays |
| `compile.pdl` | 2 | False, True |
| `compile.pool.page_k` | 3 | See recorded arrays |
| `compile.pool.slot_bytes` | 2 | 16384, 32768 |
| `compile.pool.unit_bytes` | 4 | 1024, 2048, 4096, 17408 |
| `compile.pool.window` | 4 | 2, 3, 4, 6 |
| `compile.prefix.pages` | 2 | 0, 1 |
| `compile.route.form` | 2 | gemv, mma |
| `compile.route.splits` | 4 | 1, 2, 4, 8 |
| `compile.static.placement` | 1 | round_robin |
| `compile.strategies` | 1 | See recorded arrays |
| `compile.trace_records` | 2 | 1024, 8192 |
| `compile.variants` | 6 | See recorded arrays |
| `runtime.ablation.capability_masks` | 3 | See recorded arrays |
| `runtime.ablation.migrate` | 2 | False, True |
| `runtime.ablation.mode` | 3 | auto, compute, stream |
| `runtime.ablation.strategy` | 5 | auto, outer, packed, resident, stream |
| `runtime.control.alpha` | 3 | 16384, 21845, 32768 |
| `runtime.control.horizon` | 3 | 0, 1, 2 |
| `runtime.control.hysteresis` | 12 | See recorded arrays |
| `runtime.control.initial_rate` | 2 | 32768, 65536 |
| `runtime.control.min_time` | 2 | 2, 605 |
| `runtime.control.move_limit` | 3 | 4, 128, 131 |
| `runtime.control.pool_threshold` | 18 | 21187–1000000 |
| `runtime.control.spin` | 2 | 605, 606 |
| `runtime.debug.delay_ns` | 2 | 0, 257 |
| `runtime.debug.timeout_ms` | 2 | 2000, 4000 |
| `runtime.fragments.scan_limit` | 2 | 1, 2 |
| `runtime.lease.min_per_worker` | 6 | 5, 6, 7, 9, 15, 16 |
| `runtime.mode_hysteresis` | 2 | 0, 65536 |
| `runtime.mode_lookahead` | 2 | 1, 2 |
| `runtime.phi` | 3 | 0, 256, 4096 |
| `runtime.pool.preissue.depth` | 5 | 0, 1, 2, 3, 6 |
| `runtime.pool.preissue.fragments` | 2 | 1, 2 |
| `runtime.prefetch.w2_pages` | 3 | 0, 1, 2 |
| `runtime.tables.chain_fixed` | 15 | See recorded arrays |
| `runtime.tables.feed` | 13 | See recorded arrays |
| `runtime.tables.lease_target` | 20 | See recorded arrays |
| `runtime.tables.merge_cost` | 14 | See recorded arrays |
| `runtime.tables.mode` | 9 | See recorded arrays |
| `runtime.tables.page_cost` | 15 | See recorded arrays |
| `runtime.tables.reconf` | 2 | 7136, 7137 |
| `runtime.tables.sigma` | 2 | 0, 65536 |
| `runtime.tables.static_load` | 3 | See recorded arrays |
| `runtime.tables.strategy` | 19 | See recorded arrays |
| `runtime.worker.poll` | 2 | 605, 606 |
| `runtime.worker.spin` | 2 | 0, 605 |

## Observations

[Overhead measurements](overhead.csv) include noise and independent migration decisions. Diagnostic builds can change scheduling and register use. A timed trace is never ranked with ordinary graphs. A finite stress test cannot establish liveness for all possible zero-horizon transfer sequences.
