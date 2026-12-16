# Schedule schema 1

Use `jq-compile --chooser rule --schedule file.json` or pass a dictionary
or path as `schedule=` to `jacquard.compile`. The compiler applies `all`
first and then `buckets.<B>`. Each entry accepts nested compile and runtime
objects. The artifact exposes the resolved schedule through
`Artifact.schedule`. Use `jacquard.schedule.override` with dotted paths
to edit a copy and discard stale derived layouts.

The optional device key and structural spec string must match the export.
Each supplied derived object must match the computed grid, capacity,
shared and workspace ranges and width lookup exactly. Ranges contain byte
offset and byte length. Width lookup starts at length one.

The compiler defines the fields in `jq-compile --print-schedule-schema`.
All defaults below are rule inputs for M5 to replace. See M4.5 E3 for
mechanism comparisons, E4 for register limits and E5 for page and dispatch
measurements. Layout alignment comes from align.smem and align.workspace.
Debug and trace storage use debug.timeout_ms and trace.records_per_warp.
Both activation registry entries require SWIZZLE_128B panels.

| Path | Type | Domain | Reader | Rule input |
|---|---|---|---|---|
| `compile.kernel.cluster` | integer | resident cluster size | launch | cluster.size |
| `compile.kernel.groups` | integer | 2 or 3 | roles | warps.compute_wgs |
| `compile.kernel.states` | integer | 1 or 2 | step | states.per_wg |
| `compile.kernel.registers.producer` | integer | setmaxnreg | roles | warps.producer_regs or warps.shared_router_producer_regs |
| `compile.kernel.registers.compute` | integer | setmaxnreg | roles | RegisterBudget and warps.compute_reserve_regs for width |
| `compile.kernel.pair` | integer | 1 or 2 | activation | kernel.pair or act.pair_min_n |
| `compile.kernel.page_k` | integer | panel multiple | ring | ring.page_k candidates |
| `compile.kernel.depth` | integer | greater than mma_inflight | ring | kernel.depth or ring.min_depth and free bytes |
| `compile.kernel.widths` | array | increasing multiples of 8 through 256 | dispatch | kernel.widths or power-of-two candidates priced by unit and dispatch |
| `compile.kernel.mma_inflight` | integer | 1 or 2 | step | kernel.mma_inflight |
| `compile.kernel.act.mode.w13` | enum | stream or resident | activation | kernel.act.mode.w13 |
| `compile.kernel.act.mode.w2` | enum | stream or resident | activation | kernel.act.mode.w2 |
| `compile.kernel.act.depth` | integer | greater than mma_inflight | ring | ring.act_depth candidates |
| `compile.kernel.act.warps` | integer | 1 or 2 | roles | kernel.act.warps |
| `compile.kernel.pdl` | boolean | supported by target | launch | launch.pdl capability |
| `compile.prologue.router.form` | enum | gemv or mma | router | prologue.router.form or router.gemv_max_tokens |
| `compile.prologue.router.splits` | integer | divisor of pages | router | prologue.router.splits or largest divisor through router.max_splits |
| `compile.prologue.select.placement` | enum | distributed or replicated | select | select.replicate_max_tokens |
| `compile.prologue.select.tokens_per_unit` | integer | positive | select | select.task_tokens |
| `compile.combine.tokens` | integer | positive | combine | combine.token_block |
| `compile.static.placement` | enum | round_robin, packed, lpt or explicit | static | round_robin |
| `compile.static.workers` | integer | 1 through worker count | static | all |
| `compile.static.explicit` | array | distributed unit owners | static | empty |
| `compile.prefix.assignment` | assignment | modulo or array by expert | prefix | modulo |
| `compile.prefix.form` | enum | none or l2 or ring | prefix | prefix.ring and prefix.pages |
| `compile.prefix.pages` | integer | nonnegative | prefix | prefix.pages |
| `compile.cuts.receive_slots` | integer | 0 or 1 per group per projection | handoff | cuts.receive_slots |
| `runtime.partition.rule` | enum | equal_pages or cost | plan | equal_pages |
| `runtime.partition.costs` | costs | derived or unsigned charges | plan | derived |
| `runtime.partition.static_load` | costs | derived or unsigned worker loads | plan | derived |
| `runtime.cuts.channels.cta` | boolean | enabled | division | true |
| `runtime.cuts.channels.cluster` | boolean | enabled | division | true |
| `runtime.cuts.channels.global` | boolean | enabled | division | true |
| `runtime.snap.cta` | number | [0,1] | division | fixup.sigma_cta |
| `runtime.snap.cluster` | number | [0,1] | division | fixup.sigma_cluster |
| `runtime.snap.global` | number | [0,1] | division | fixup.sigma_global |
| `runtime.cuts.push_max_bytes` | integer | nonnegative | handoff | fixup.push_max_bytes |
| `runtime.traversal` | enum | spatial or temporal | plan | sharing.order |
| `compile.claims.enabled` | boolean | stream, pair 1, no ring seed | claim | false |
| `runtime.claims.phi.w13` | number | [0,1) Q16 | claim | zero |
| `runtime.claims.phi.w2` | number | [0,1) Q16 | claim | zero |
| `runtime.claims.lookahead` | integer | 0 or 1 | claim | zero |
| `runtime.cache.router.weight` | enum | normal, first, last, reuse | fill | first |
| `runtime.cache.router.act` | enum | normal, first, last | fill | normal |
| `runtime.cache.shared_w13.weight` | enum | normal, first, last, reuse | fill | first |
| `runtime.cache.shared_w13.act` | enum | normal, first, last | fill | normal |
| `runtime.cache.shared_w2.weight` | enum | normal, first, last, reuse | fill | first |
| `runtime.cache.shared_w2.act` | enum | normal, first, last | fill | normal |
| `runtime.cache.w13.weight` | enum | normal, first, last, reuse | fill | reuse |
| `runtime.cache.w13.act` | enum | normal, first, last | fill | normal |
| `runtime.cache.w2.weight` | enum | normal, first, last, reuse | fill | reuse |
| `runtime.cache.w2.act` | enum | normal, first, last | fill | normal |
| `runtime.order` | enum | phase or merged | plan | phase |
| `runtime.expert_order` | enum | id or count_desc | plan | id preserves M4.5 order |
| `runtime.blocks` | enum | uniform or fit | plan | runtime.blocks |

The cluster must be resident, pair must divide groups, and the initial
whole register quanta must cover all producer and compute groups.
Accumulation must leave registers free for control. The selected page
divides each contract. Both streaming depths exceed the in-flight count.
The aligned sum of the rings, runtime tables, planning scratch, optional resident, replica, receive
and seed areas must fit both device and target. Local cuts require a
receive slot. A ring prefix leaves at least one ordinary page. GEMV uses
one split. External routes use one split and no replica.

Use `jq-compile --runtime-only --out-dir DIR --schedule changes.json`
to patch an artifact. It validates compile fields against schedule.json and
writes schedule.json and runtime.bin. The manifest and derived.runtime
give the byte offset and length of each bucket and relative field offsets.
The control warp copies the selected bucket into shared memory.

`engine.set_runtime_schedule(bucket, changes)` accepts a partial runtime
object and updates that engine on the current stream. Replay graphs on
that stream or establish stream ordering before replay. The device buffer
address stays fixed. `engine.runtime_schedule(bucket)` returns a copy.
Separate engines can use different values for the same compiled artifact.

The `derived` setting resolves to integer arrays in `derived.costs` and
`derived.static_load`. The cost rule uses calibrated prices. Equal pages
uses unit page prices and ignores initial loads. The compiler stores
`charges_ns`, `static_work` and four ready times in nanoseconds. The
`ready_ns` order is equal pages then cost, each with phase then merged.
The load is the larger of static work and ready time. Conversion rounds
up to multiples of `cost_unit_ns`. Explicit arrays use those units.

The cost rule consumes integer charges in a flat array. The first five
words are CTA, cluster and global transfer costs, then W13 and W2 command
costs. For W13 and then W2, append one triple for each compiled width in
ascending order. Each triple gives the subsequent page cost, first page
cost and finish cost. First refers to token block zero of that expert.
Page costs must be positive. Static loads are ordered by CTA then by
worker within the CTA. The compiler checks the worst case of all rows
assigned to one worker with the largest starting load. A disabled
boundary channel forces snapping even at zero sigma.

Queue capacity bounds all static commands and all routed rows, including
waits, prefixes and END. Command and fill storage follows the common
workspace buffers. Shared tails publish completed entries to the CTA.
Cost plans report each line's total, minimum feasible water level,
starting loads and predicted ends in the per-CTA prediction list.

Use `engine.dump_plan(bucket, routing)` outside graph capture with a
`debug=True` or `trace=True` build. The routing
dictionary contains the same device tensors as forward, keyed by `hidden`
and `valid_tokens`, plus `topk_ids` and `topk_weights` in external mode.
The optional `layer` is zero by default. The call runs the kernel, returns
its output tensor and copies each CTA's published queues and boundaries to
the host. Pass the result to `jacquard.tools.plancheck.check` to validate
coverage, CSR counts, queue termination, fills and boundary agreement.
