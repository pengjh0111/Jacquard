# E6. Correctness and measurement overhead

Clean pytest run on dc7dd69 with 352 passed, 1 skipped in 2640.82s (0:44:00). The optional checkpoint was absent. The W1 grid covers 150 cases and W2 through W5 cover another 200 including 64-token regression cases. Two single-width comparisons cover both controller settings. Stress includes two series of 1,000 graph replays.

Median single-layer latency changes over 36 points were 178.07 µs with trace and 108.76 µs with the device log. Host decoding and readback are outside the graph.

[Per-case overhead](overhead.csv) · [Resolved arrays and scalars](../coverage.json)

| Schedule field | Distinct values | Values |
|---|---:|---|
| `compile.cluster` | 1 | 1 |
| `compile.controllers` | 2 | 1, 0 |
| `compile.entries` | 6 | See resolved arrays |
| `compile.inbox.capacity` | 2 | 512, 256 |
| `compile.kernel.max_parts` | 2 | 2, 3 |
| `compile.kernel.page_k` | 1 | 64 |
| `compile.kernel.threads` | 2 | 384, 256 |
| `compile.kernel.warpgroups` | 2 | 3, 2 |
| `compile.modes` | 8 | See resolved arrays |
| `compile.pdl` | 2 | True, False |
| `compile.pool.depth` | 2 | 2, 3 |
| `compile.pool.slot_bytes` | 1 | 16384 |
| `compile.prefix.pages` | 2 | 0, 1 |
| `compile.ready.capacity` | 2 | 2, 1 |
| `compile.ready.scan_limit` | 2 | 2, 1 |
| `compile.route.form` | 2 | gemv, mma |
| `compile.route.splits` | 2 | 1, 2 |
| `compile.static.placement` | 1 | round_robin |
| `compile.strategies` | 1 | See resolved arrays |
| `compile.trace_records` | 2 | 8192, 1024 |
| `compile.variants` | 3 | See resolved arrays |
| `runtime.ablation.capability_masks` | 3 | See resolved arrays |
| `runtime.ablation.migrate` | 2 | True, False |
| `runtime.ablation.mode` | 3 | auto, compute, stream |
| `runtime.ablation.strategy` | 5 | auto, stream, outer, resident, permute |
| `runtime.control.alpha` | 2 | 32768, 16384 |
| `runtime.control.horizon` | 2 | 1, 0 |
| `runtime.control.hysteresis` | 14 | See resolved arrays |
| `runtime.control.initial_rate` | 2 | 65536, 32768 |
| `runtime.control.min_time` | 2 | 1, 2 |
| `runtime.control.move_limit` | 3 | 4, 131, 128 |
| `runtime.control.pool_threshold` | 11 | 222683, 167899, 167566, 112288, 183759, 1000000, 167570, 444181, 222632, 1232665, 222591 |
| `runtime.control.spin` | 2 | 602, 603 |
| `runtime.debug.delay_ns` | 2 | 0, 257 |
| `runtime.debug.timeout_ms` | 2 | 2000, 4000 |
| `runtime.mode_hysteresis` | 2 | 65536, 0 |
| `runtime.mode_lookahead` | 2 | 1, 2 |
| `runtime.phi` | 3 | 0, 4096, 256 |
| `runtime.ready.scan_limit` | 2 | 2, 1 |
| `runtime.tables.chain_fixed` | 3 | See resolved arrays |
| `runtime.tables.lease_target` | 13 | See resolved arrays |
| `runtime.tables.merge_cost` | 9 | See resolved arrays |
| `runtime.tables.mode` | 8 | See resolved arrays |
| `runtime.tables.page_cost` | 2 | See resolved arrays |
| `runtime.tables.reconf` | 2 | 7040, 7041 |
| `runtime.tables.sigma` | 2 | 0, 65536 |
| `runtime.tables.static_load` | 3 | See resolved arrays |
| `runtime.tables.strategy` | 12 | See resolved arrays |
| `runtime.worker.spin` | 2 | 32, 0 |
