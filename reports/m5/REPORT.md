# M5 runtime warp scheduling and control

## Summary

Jacquard now compiles one single-GPU BF16 MoE layer to a cooperative
worker kernel. Expert counts drive the initial lease distribution.
The controller can transfer unissued work. A single selector dispatches
typed work to eligible executors. Register budgets and activation
access can change inside the call. The original command-stream runtime
is removed. See the [v4 plan](../../docs/plan/technical_plan_v4.md)
and [roadmap](../../docs/plan/todo_v4.md).

**The performance targets were missed.** The table compares unmodified
defaults against a new 0df8dd6 run and admitted framework baselines.
A speedup below one means Jacquard was slower.

| Workload | Points | Faster than fastest | At most M4.6 | Geometric speedup | Median SoL | Drift on repeat |
|---|---:|---:|---:|---:|---:|---:|
| W1 | 60 | 0 | 0 | 0.02572 | 28.30 | 26 |
| W2 | 60 | 0 | 0 | 0.02775 | 18.17 | 14 |
| W3 | 60 | 0 | 0 | 0.01924 | 31.22 | 26 |
| W4 | 60 | 0 | 0 | 0.03045 | 19.14 | 21 |
| W5 | 60 | 0 | 0 | 0.03166 | 19.20 | 26 |

W1 natural and Zipf through 64 win at 0 of 18 points.

Median latency divided by active weight streaming time through 256 tokens is 19.287.

Median latency divided by active weight streaming time through 1024 tokens is 23.687.

The clean gate passed 23 compiler tests, 33 CUDA tests and 352 Python
tests. One optional checkpoint was missing. The release supports one
controller at most. Critical limitations include the cost of polling,
ordering stalls when many experts require packing and a large residual
in the time breakdown. These results do not establish a speed benefit
for the worker design. The strongest controlled intervention was to
remove packing at fixed chain geometry on W1. See [E2](experiments/E2/packing.md).

## Progress

| TODO | Scope | Package | Status and revision |
|---|---|---|---|
| M5.1 | Warp IR and legality | WP3 | Integrated at WP6e |
| M5.2 | Pools, ready work and local queues | WP4 | Integrated at WP6e |
| M5.3 | Worker loop and selection | WP6 | Worker kernel and selection integrated at WP6e |
| M5.4 | Count and publish routes | WP5 | Integrated at WP6e |
| M5.5 | Bootstrap | WP5 | Integrated at WP6e |
| M5.6 | Static leases and prefetch | WP5 | Round-robin shared leases and L2 prefix at WP6e, timing gap below |
| M5.7 | Ownership and inboxes | WP4 | Ownership integrated at WP6e, inboxes active in WP9 |
| M5.8 | Progress and controller | WP4, WP9 | One cooperative controller, M5-D19 |
| M5.9 | Completion and generation | WP4 | Integrated at WP6e |
| M5.10 | Last-arrival reduction | WP4 | Integrated at WP6e |
| M5.11 | Issue horizon and reserved capacity | WP4, WP6 | Reserved windows in WP6e, migration horizon at WP9 |
| M5.12 | Activation strategies | WP7 | Four strategies in one entry, M5-D16 |
| M5.13 | Register feasibility | WP2 | Feasible on 1818e41, see E3 |
| M5.14 | Register modes | WP8 | Runtime transitions in WP8, M5-D17 and D18 |
| M5.15 | Capability chooser | WP6, WP10 | Variant menus and entry budget at WP10, costs at WP11b |
| M5.16 | Schedule v2 | WP6, WP10 | Fields, docs and schema test at WP10 |
| M5.17 | Layout and emission | WP6 | Shared workspace and entry intervals at WP10 |
| M5.18 | Engine and observability | WP6 | Engine, plan and item trace in WP6e. WP9 adds completion samples, migration and grant records |
| M5.19 | Cost model and integer tables | WP11 | Aggregate forecasts and device prices at WP11b, D24–D26 |
| M5.20 | Device calibration | WP11 | Schema 4 and H800 device data at WP11a–b, D23 |
| M5.21 | Remove displaced mechanisms | WP6, WP12 | Execution cutover WP6e and audit WP12, D27 |
| M5.22 | Correctness and robustness | WP13 | Grid, watchdog and coverage collector at WP13, D28 |
| M5.23 | Measurements and acceptance | WP14 | E1–E6 and audit at WP14, D29–D30. Performance missed |

WP1 archives the two v4 documents, keeps v3 in place, updates the agent
rules and illustrates the design in the README. No execution change.

## Decisions

- M5-D01 Preserve both register transitions in one loop
  - Where: Prompt 4 §9.1 and §9.3, bench/probe/p12_reconf.cu and lib/jq/l1/reconfigure.cuh. The code layout and timing boundaries are implementation choices.
  - Options: Join the paths after selecting the cap, or enclose the wide chain within a statically bounded region. Restrict changes to startup if the probe fails.
  - Choice: Use a template per cap and a common medium-cap region. Each participating group decreases its limit if needed, meets at a counted barrier, increases if needed, then meets again. Use the unaligned form of barrier.sync because the groups can reach distinct instructions. Derive the medium limit by rounding the equal allocation down to a register quantum. Transfer one rounded quarter of that limit to each wide group from the light group.
  - Evidence: The joined prototype produced C7507 and no register changes in SASS. The bounded probe checks both WGMMA widths, all four allocation instructions, initial register use, spills, stack, diagnostic codes and each output element. The clean E3 probe on 1818e41 passed all checks on both transitions and all tested chain lengths. In-loop switching is feasible and WP8 must implement it. See reports/m5/experiments/E3/reconf.json and reconf.md. Switch time starts at the last warp arrival and ends at the last departure. Arrival spread is reported separately.
  - Impact: The protocol accepts a participant count so M6 transfers can run outside a transitioning group. M7 must validate each new accumulator and conversion region against its caps. A clean probe alone cannot verify the eventual worker loop.
  - Commit: [bench] verify persistent warpgroup register transitions

- M5-D02 Express capabilities as attributes and symbol references
  - Where: Prompt 4 §3, compiler/include/jq/Dialect/Warp and compiler/lib/Dialect/Warp.
  - Options: Regions within each work type or a flat symbol table in the config. Use integer masks or references for mode membership.
  - Choice: Only config owns a region. Work kinds, executor shapes and projections are enums. Mode lists reference work type symbols by group. Order lines by static or routed stage and then projection. Each line uses the fixed expert, token block, row and page order within that rank. A down projection names its matching up projection. A static lease names a line or a prefetch work type.
  - Evidence: tests/lit/warp/capabilities.mlir exercises the independent IR and its rejection paths. An explicit rank lets the verifier check every dependency locally and excludes cycles.
  - Impact: M6 can add a source without duplicating executor regions. M7 can introduce new eligible work types with independent register and scratch requirements.
  - Commit: [compiler] verify typed work and lease dependencies in warp IR

- M5-D03 Use a block-scoped bitmap for free slots
  - Where: Prompt 4 §4.1, lib/jq/l1/pool.cuh.
  - Options: Bitmap or index ring.
  - Choice: Use one 64-bit word with a per-slot phase. CAS removes a free bit only if the remaining count respects the reservation. Release flips the phase and signals empty before returning the bit.
  - Evidence: test_pool exercises both reservation limits and TMA data on twelve concurrent warps. The bitmap tests capacity and reserves a slot in one successful update.
  - Impact: M6 can use the same allocation for local pages. M7 must stay within the bitmap width or revisit this layout for smaller pages.
  - Commit: 3794277

- M5-D04 Sort ready descriptors by global key
  - Where: Prompt 4 §4.2, lib/jq/l1/ready.cuh.
  - Options: 16 or 32 bytes, fixed capacity or a template size.
  - Choice: Store 32 bytes including the key, event target and lease coordinates. Use a capacity template for each queue, with a separate runtime scan bound. A busy queue yields immediately. Only a warp leader attempts a lock.
  - Evidence: test_ready concurrently publishes and removes twelve descriptors, then checks that a blocked head stays in place and that the scan bound is respected.
  - Impact: M6 can introduce another queue for new item kinds. M7 variants can share the descriptor via the variant index.
  - Commit: 3794277

- M5-D05 Give one writer each inbox and serialize ownership by CAS
  - Where: Prompt 4 §§4.3–4.5, lib/jq/l1/leases.cuh, lease_table.cuh and progress.cuh.
  - Options: Pack the generation with the owner and state or publish an auxiliary word. Use one writer per destination or coordinate multiple writers.
  - Choice: Use the upper 32 bits for generation, two state bits and 30 owner bits. Compare against the bootstrap grant or unassigned state on a generation mismatch. Use a single publisher per destination and release/acquire head and tail. Treat telemetry as advisory.
  - Evidence: test_lease_table races issue against migration and checks old-generation grants. test_leases checks physical wrap, full refusal and key insertion. test_progress checks relaxed snapshots.
  - Impact: M6 must preserve one inbox publisher for each destination. M7 changes prices without changing ownership.
  - Commit: 3794277

- M5-D06 Reset counters on final departure and clear lease words on wrap
  - Where: Prompt 4 §§4.4, 4.6 and 4.7, lib/jq/l1/counters.cuh and lib/jq/l2/xform/partial.cuh.
  - Options: Generation-tag each event or let the final observer reset events.
  - Choice: Reset the counter range in the last departing CTA. Advance the generation there, skip zero and invalidate all lease words at wrap, including unused words. Stripe partials by lane and add in part order with round-to-nearest FP32 additions. Broadcast the final-arrival decision within the participating group.
  - Evidence: test_lease_table captures a kernel and replays it 1,000 times across wrap. test_last_arrival permutes eight parts with cancellation and checks all lanes.
  - Impact: M6 will extend the departure condition. M7 can reuse FP32 merge when low-bit terms accumulate in FP32.
  - Commit: 3794277

- M5-D07 Replicate bootstrap across all participating warps
  - Where: Prompt 4 §6.4, lib/jq/l2/ctrl/bootstrap.cuh.
  - Options: One group or all warps for the count prefix. Materialize leases or derive them by index.
  - Choice: All warps cooperate on the same inclusive prefixes. Inactive experts have empty intervals. One thread per worker contributes its static load. Remove workers above the current mean until the active set stops changing. A worker uses its two boundaries to enumerate only local leases. The controller reads the same index space, including the unassigned suffix. IDs in increasing order define the routed keys.
  - Evidence: test_bootstrap compares the complete device-produced records across three CTAs and checks exact coverage, part order, bounds and per-worker cost, including empty experts and empty work. No host partitioner is involved.
  - Impact: M6 can supply counts from another source to the same function. M7 can change variant prices while preserving integer prefixes.
  - Commit: a5fe4bf

- M5-D08 Keep the arithmetic of a routed token independent of arrival order
  - Where: Prompt 4 §§6.2, 6.4 and 14.4, token lists and BlockCuts. The layout and the treatment of short targets are implementation choices.
  - Options: Densely pack lists after selection or preallocate one range per expert. Carry the cost remainder between token blocks or restart it at each block.
  - Choice: Use expert-major ranges with a fixed stride for flat pair IDs and a compact count prefix for intermediate activations. Repeat one cut pattern for every block of an expert, including a short final block. For targets below one row, start the cost interval anew at the row and enumerate only strict interior cuts. A fixed term belongs to the last page. The snap comparison uses integer Q16 cost.
  - Evidence: test_select_lists checks both sources as multisets. test_bootstrap checks the numbering of the portions contributing to every cut row, including targets below the page price.
  - Impact: M6 must size the ranges for its maximum arrivals. M7 may change integer prices without introducing arrival-order-dependent grouping.
  - Commit: a5fe4bf

- M5-D09 Bound page ownership by a shared window
  - Where: Prompt 4 §§4.1, 4.2, 5.2 and 5.3, lib/jq/l2/ctrl/worker.cuh. The publication protocol is an implementation choice.
  - Options: Allocate all pages up front, or retain only the issue window. Keep a single cursor across both operands or allow independent producers.
  - Choice: Keep one sorted cursor per operand and chain. A successful selection allocates a ticket and advances that cursor. Each operand has a bounded set of outstanding tickets per chain, taken from CTA-wide pools. Only the oldest outstanding key can use the reservation. Publish each ticket with block release and retire it after the in-flight bound. The queue lock never spans a transfer. Chain admission requires both first pages and its dependency. The group can service a weight request between steps through the same selector.
  - Evidence: test_worker checks capability filtering, priority, blocked work and a multi-page BF16 multiply using more pages than fit simultaneously. Initial ptxas C7515 serialized each MMA. Dropping the helper or changing N did not remove it. Fencing initialization before the variable-length loop restored WARPGROUP.DEPBAR.LE 2 inside the loop and 0 only at exit in test_worker SASS. A bounded window avoids storage proportional to K and keeps capacity available for the oldest chain.
  - Impact: M6 can add a dependency predicate without changing pool ownership. M7 must adjust slot strides and register bounds for the packed variants.
  - Commit: [lib] select typed work and retire shared operand pages

- M5-D10 Stream the local lease interval through a bounded expansion queue
  - Where: Prompt 4 §§4.3, 5.2, 6.4, lib/jq/l2/ctrl/dispatch.cuh. Queue storage and completion ordering are implementation choices.
  - Options: Store all assigned lease numbers, or materialize a bounded prefix. Maintain a reference count per lease or retire parts in issue order.
  - Choice: Keep the bootstrap interval as two indices. A single outstanding control item serializes expansion. Materialize only pending IDs and active row fragments. Independent consumers can finish out of order. Retire the completed prefix before publishing a lease completion. Window depth and queue capacity are compile parameters. Limit active fragments so nonreserved slots can cover all concurrent windows, with one oldest fragment permitted on a minimal pool.
  - Evidence: test_dispatch uses bootstrap on device, runs the control item concurrently with consumers, and checks per-page coverage and completion under reordered finishes. The bounded queue handles intervals longer than its storage.
  - Impact: M6 will need to merge arrivals in key order with the interval. M7 changes slot sizes and therefore the number of admissible windows.
  - Commit: [lib] expand lease intervals into bounded local work

- M5-D11 Address hidden rows and merge slots independently
  - Where: Prompt 4 §§4.7 and 5.3, lib/jq/l2/ctrl/expert.cuh. The address mapping is an implementation choice.
  - Options: Pad each expert's hidden matrix or pack it densely and pad only the merge area.
  - Choice: Use the compact offset from bootstrap for hidden rows and their completion counters. Use one descriptor per actual live height for reads. Pad the merge address space by up to one vector minus one token per expert. Maintain one reduction target per output token and combine in choice order.
  - Evidence: The token list test admits different orderings. Addressing by the original pair ID preserves choice order in the final sum. A partial final vector cannot overwrite another expert's partials with this padding. In test_expert the first build indexed local shape and price arrays dynamically. Explicit projection field selection and a mode mask removed the observed stack frame while retaining one outstanding WGMMA group (see the WP6c test results).
  - Impact: M6 must keep compact positions distinct from source-token positions. M7 can use the same reduction order for FP32 partials.
  - Commit: [lib] run routed projections with the lease dispatcher

- M5-D12 Separate capability validation from policy and table expansion
  - Where: Prompt 4 §§10.1–10.2, WP6 initial chooser and compiler/lib/Support/Capabilities.cpp. The representation of intervals and binary table layout are implementation choices.
  - Options: Recompile per length or carry one set of variants and dense integer lookups. Validate patches in each caller or resolve them once in the compiler.
  - Choice: Represent each interval by its inclusive upper bound. Resolve overrides against a complete v2 document, reject foreign keys, validate the resolved values without policy or measurements, and expand interval ends into integer arrays at compilation. Use one lookup for counts and one for actual lengths. The WP6 policy uses a single stream mode and no controller.
  - Evidence: tests/lit/warp/choose_capabilities.mlir uses synthetic calibration. A fixed table length for a compiled entry allows CUDA graph replay at a stable address.
  - Impact: M6 can reuse the count lookup. M7 needs its own prices and legal shape menu. Neither extension needs a host allocator.
  - Commit: [compiler] choose and validate a single capability set

- M5-D13 Bind typed workers once and allocate the maximum live range
  - Where: Prompt 4 §§10.3–11, TileToWarp, WarpWorkers, WarpToSched and WorkerLoop.h. The binding and storage representation are implementation choices.
  - Options: Reconstruct implicit handler positions from names, or bind registry implementations to typed work and emit their variant sets. Size intermediate storage per call or for the largest legal input.
  - Choice: Work types reference registry symbols. Opcodes reference work types. Typed contract attributes determine weight indices. The configuration and kernel store only the entry interval. The workspace holds event ranges, compact hidden rows, cut storage and a generation word with fixed addresses throughout graph replay. The engine accepts exact input lengths within the compiled interval.
  - Evidence: The lease dispatcher and routed projection tests run on the same jq-lib templates. The lit pipeline checks the bindings, entry interval and nonoverlapping ranges. The runtime checks residency on the loaded kernel.
  - Impact: M6 must bound total received pairs when sizing the workspace. M7 supplies different weight layouts through the same registry.
  - Commit: [compiler] lower worker capabilities to one persistent entry

- M5-D14 Hand off the last part to a combine warp
  - Where: Prompt 4 §§4.7, 5.2 and 11, unmarked space in queue ownership and log layout.
  - Options: Distribute one ready item per token or one per completed down-projection fragment.
  - Choice: The final chain publishes one combine item after the warpgroup store barrier. Its consumer owns the frame until all top-k sums triggered by the fragment have finished. This bounds combine queue occupancy by the active frame count. Lease logs distinguish issue, first-row chain execution, pre-release publication of hidden rows and retirement. Record both endpoint cut targets and count issuances independently in the requested snapshot.
  - Evidence: test_combine_unit covers missing and shared contributions. test_plan_matrix checks row and token coverage and the hidden dependency against the device log. The negative cases in test_reject_corrupt_log alter an actual record.
  - Impact: M6 can extend the completion dependency at this handoff. M7 can reuse the same queue for FP32 contributions to BF16 output.
  - Commit: [compiler] lower worker capabilities to one persistent entry

- M5-D15 Collect observations outside the production build
  - Where: Prompt 4 §§5.5 and 11, unmarked layout choices for diagnostics and trace.
  - Options: Device printf on timeout or mapped snapshots. A global append queue or one bounded shard per elected warp.
  - Choice: Keep the latest per-SM control snapshot in mapped debug memory. Record trace intervals per executor with the number of participating warps. Accumulate unsuccessful selections until the next item or exit. The trace reports selection and operand waits in cycles and execution intervals in global timer nanoseconds. Use the last useful operation before global exit for the completion tail.
  - Evidence: In the WP6e debug build ptxas reported C7510 at the printf call. The driver rejected that binary. With mapped records the debug and item-trace tests pass, including a check against the IDs in the lease log.
  - Impact: M6 can add movement events to the same stream. M7 can record dequantization as an item. The record layout is independent of the weight dtype.
  - Commit: [compiler] lower worker capabilities to one persistent entry

- M5-D16 Give the first routed lease the permutation
  - Where: Prompt 4 §8.1, permutation placement and resident lifetime.
  - Options: Stripe rows over all workers or assign one warp item to the owner of the first lease. Reserve a separate resident tile or reassign activation slots as a group.
  - Choice: Publish one permutation item when expanding the first fragment of the first routed lease of an expert. Use its compact offset in the existing token prefix. Publish completion after vector stores and an async proxy fence. Hold one complete resident block separately from activation slots. Reuse across consecutive rows and evict only when the older frames have retired. Two-state chains share one activation page across adjacent up-projection rows. Down projections always read the compact hidden matrix by TMA.
  - Evidence: Bootstrap gives each expert exactly one zero-offset fragment in test_bootstrap. A single completion event per expert suffices. The expert CUDA test exercises the same dispatcher with each strategy. The e2e cases check equal widths across strategies and replay with changed strategy tables.
  - Impact: M6 needs received rows before permutation. M7 must account for the per-block activation area when sizing packed pages. Neither changes the issue dependency.
  - Commit: [lib] dispatch activation strategies by expert count

- M5-D17 Share the page and activation layout across modes
  - Where: Prompt 4 §§9.2–9.4, SM-local drain, choice table and encoding.
  - Options: Change the shared layout after draining its owners, or use a common allocation. Switch with a partially occupied pipeline or at an empty frame boundary.
  - Choice: All modes use the same layout. Score a bounded prefix of local variants with signed table entries and apply a fixed-point hysteresis test. Keep the next issued lease unexpanded while older frames retire. Once drained, all groups whose caps change use the same decrease, rendezvous and increase primitive as the WP2 probe. Keep the resident block intact. A request cannot coincide with global completion because the triggering lease is already issued and unfinished.
  - Evidence: WP2 verified repeated changes in both directions. An empty frame set implies no pending WGMMA groups, no live operand tickets and no pending combine item by the WP6 retirement invariant. test_expert and graph tests check both numerical results and actual mode use.
  - Impact: M6 may keep receive storage live across mode changes. M7 can add low-bit variant scores. Changing the use of shared storage would require a new lifetime proof.
  - Commit: [lib] switch register budgets at drained lease boundaries

- M5-D18 Constrain launch occupancy for register allocation
  - Where: Prompt 4 §§9.1–9.4, unmarked production code-generation constraint.
  - Options: Thread-only launch bounds or an explicit minimum CTA count matching the cooperative grid.
  - Choice: Use a minimum of one CTA per SM. Reject C7507 and C7508 in the compile driver as well as unsafe WGMMA calls. The temporary capability policy uses one register step per MMA group and limits the wider two-state instantiations. The chooser supplies every cap and variant benefit.
  - Evidence: Starting with the b192a7c worker and adding the WP8 switching protocol, the thread-only declaration gave C7508 and no transition instructions. The explicit count retained both allocation and both deallocation sites in cuobjdump. The original seven-variant trial had 52 bytes of spill stores and 320 bytes of loads. Restricting the menu to single-state widths through 32 and two-state widths through 16 removed both in the synthetic internal trial. Reproduce by compiling tests/lit/Inputs/internal.mlir with the four-SM lit fixture, changing the two width fields in policy and inspecting nvcc -Xptxas=-v and cuobjdump -sass on the generated kernel. This is a resource decision, with no latency claim.
  - Impact: M6 needs the same residency check with its receive scratch. M7 must re-evaluate register classes and variant selection with dequantization.
  - Commit: [lib] switch register budgets at drained lease boundaries

- M5-D19 Serialize ownership changes and reserve space for unassigned work
  - Where: Prompt 4 §§7.1–7.5, participation in the opening, sampling and transfer order.
  - Options: Exclude the controller from the opening or include it until bootstrap. Use independent transfer decisions or elect one decision maker over parallel samples.
  - Choice: Include every CTA through bootstrap. The last CTA runs the controller. One thread per worker samples progress and computes a speed. An elected leader commits transfers. A destination only accepts keys after its entire original interval and its last grant. Move an original lease at most once. Decrement the donor's upper cursor after success. Reserve enough aggregate inbox entries for the unassigned suffix and issue its next key to an eligible worker. Use the same completion generation as the workers.
  - Evidence: P1 forbids inserting a smaller key behind an issued one. The sorted suffix rule makes it unnecessary to race a worker to observe its latest issue cursor. test_lease_table covers the remaining issue versus migration race. test_controller checks both transfer classes, horizon, budget, and rejection paths on the device.
  - Impact: M6 may extend the creation prefix without changing CAS states. M7 needs new prices, not new migration semantics.
  - Commit: [lib] migrate unissued leases from a cooperative controller

- M5-D20 Perturb selected items in debug builds
  - Where: Prompt 4 §14.3, lib/jq/l2/ctrl/expert.cuh.
  - Options: Stall the producer before publication or wait after selection and before invoking the handler.
  - Choice: The latter keeps queue locking and the selection policy unchanged. Mix the device clock, item key and CTA index with xorshift, broadcast one delay per warp and use the runtime delay_ns bound. The delay code is compiled only under JQ_KERNEL_DEBUG. The pressure test uses one live frame with the reservation plus one spare page and the same bound on activation slots.
  - Evidence: test_stress exercises ownership races while inflating the time between selection and execution. One live frame only needs its own window and the spare page verified by P6.
  - Impact: M6 and M7 can exercise asynchronous arrivals and new item kinds with the same injection point.
  - Commit: [lib] migrate unissued leases from a cooperative controller

- M5-D21 Partition widths into contiguous entry intervals
  - Where: Prompt 4 §§10.1–10.5, unmarked entry construction and representation.
  - Options: Search all partitions or grow each interval through the last complete width that fits. Allow repeated handlers or keep disjoint sets.
  - Choice: Price the whole set of states of each width together, in width order. End a nonfinal interval at its largest width. Give each entry a separate count-indexed strategy sequence in runtime.bin, including its own forced widths. Zero denotes an unavailable forced width. The maximum tensor map extent and workspace remain common to the layer.
  - Evidence: lit/emit/entries.mlir uses the synthetic dispatch grid to force two entries and compares all emitted files after import. test_distinct_entries exercises both sides of the boundary and rejects an unavailable resident override.
  - Impact: M6 retains one input layout for locally counted tokens. M7 needs dispatch data for the new item implementations. WP11 replaces the provisional variant scores.
  - Commit: [compiler] partition capability entries and validate schedule v2

- M5-D22 Assign router splits before selecting executors
  - Where: Prompt 4 §6.1, unmarked implementation of router tile assignment.
  - Options: Enqueue every row or enqueue bounded strided work with a deterministic split number.
  - Choice: A route item owns a strided subset of one split. GEMV uses a warp. MMA uses all four warps of an eligible group, two alternating panels, and one tile of eight tokens. Select reduces the splits in increasing order. Shared memory for the router aliases worker storage after opening.
  - Evidence: test_router_mma uses nonmultiples of the expert and token tile sizes and an uneven page split. test_split_router checks both handlers with two splits and three input sizes. Plan logging and ordinary calls agree.
  - Impact: M6 can supply external routes through the same select operation. M7 can keep the BF16 router independent of expert weights.
  - Commit: [compiler] partition capability entries and validate schedule v2

- M5-D23 Measure work items and control operations at the production interfaces
  - Where: Prompt 4 §12.3, unmarked calibration sample grids and timing boundaries.
  - Options: Estimate operation costs from old command timing or instrument the actual worker and sample the device functions in isolation.
  - Choice: Sample production trace events and join chains with their device lease records. Fit nonnegative page and fixed terms across four K extents with R² reported for the resulting prediction. Use the same bootstrap and controller decision for a synthetic donor and receiver. Measure the interval after CAS to issue on a second CTA. Instrument last arrival at the two barriers with a template observer, empty in production. Use the same gather, permute and TMA functions for activation microbenchmarks. Keep the standalone register probe.
  - Evidence: The p13_workers development smoke covered each mechanism, including the two-CTA ownership handoff. The production smoke captured both projections and the six-variant entry. The clean sample set and fit quality belong to E5.
  - Impact: M6 needs to price any new transfer path. M7 can add matrix types to the unit keys without changing the device scheduling oracle.
  - Commit: [bench] calibrate worker execution and control primitives

- M5-D24 Price the capability menu with a closed-form demand model
  - Where: Prompt 4 §10.1 and §12.1. The controller-independent cut convention is an unmarked choice in §12.2.
  - Options: Simulate events or price aggregate demand. Optimize against a single skew or give the three required routing samples equal weight.
  - Choice: Use equal weights per batch and routing sample. Minimize the cost of a token block times the number of blocks, plus any one-time packing cost, independently at each expert count. Compare opening forms over the batch grid. Estimate activity from distinct top-k marginal probabilities. Charge a bandwidth-adjusted final row as residual work. Use the full grid size when pricing pages and sizing leases, then the actual worker count for the prediction and initial ownership. This keeps cuts unchanged when the controller count changes. Use the largest observed price across legal variants for each projection in the two-element runtime price arrays. Default to one controller with migration enabled. Keep the unassigned fraction at zero so the same schedule can disable the controller independently. Use a two MiB policy ceiling for the instruction footprint.
  - Evidence: The development dispatch sweep measured a footprint above the old one MiB ceiling at five variants. Splitting there removed resident support in the upper interval. The two MiB ceiling admits the default menu and the smaller synthetic budget in tests/lit/emit/entries.mlir still exercises splitting. The unit grid prices both modes. tests/lit/specs/costs.mlir checks interpolation and units. test_migration checks the controller invariant. E5 reports the fit and prediction errors.
  - Impact: M6 must include transport in the aggregate work and keep the same arithmetic boundaries across changing worker counts. M7 must supply new per-format grids and panel sizes.
  - Commit: [compiler] price capabilities from measured work and routing demand

- M5-D25 Limit default double-state width with the controller present
  - Where: Prompt 4 §10.1, unmarked default resource limit, supersedes the width ceiling in M5-D18.
  - Options: Keep both outer widths, recompute executor indices, or cap the double-state menu earlier.
  - Choice: Default to N=8 for outer, retaining N=8,16,32 for single-state handlers. Allow explicit selection of N=16 outer in the policy. Keep the zero-spill tests.
  - Evidence: At one controller, the WP11 chooser trial on synthetic GEMV, shared_ext and W5 GEMV reported store/load bytes of 20/40, 12/32 and 16/32. Recomputing indices left 8/16, 8/24 and 4/8. Limiting the outer menu removed spills and stack in all three. Reproduce with jacquard.compile, schedule compile.controllers=1 and compile.route.form=gemv, setting capabilities.outer_width to 16 and 8 and inspecting ptxas.log. This is a resource constraint. E1 uses the final menu.
  - Impact: M6 and M7 must reevaluate the menu with their own handler register requirements.
  - Commit: [compiler] price capabilities from measured work and routing demand

- M5-D26 Export the bootstrap forecast before the first issue
  - Where: Prompt 4 §12.4, unmarked sample origin and storage.
  - Options: Reconstruct load from the lease log or log each worker's initial estimate on device.
  - Choice: Prefix the diagnostic lease array with generation, one bootstrap observation and predicted absolute finish per worker. In a diagnostic launch the first CTA records the whole forecast in parallel, one thread per worker. Price the original interval and cyclic shared leases with the same method the controller calls. Record actual completion from the last progress sample. Workers with no executed work use their bootstrap observation as the finish.
  - Evidence: The plan checker sums costs by logged original owner and checks the predicted delta including shared work. This check requires no host scheduler. A per-CTA serial forecast trial increased register pressure and spilled in shared_ext. Moving the diagnostic writes before controller branching and distributing them across one CTA removed spills in the resource sweep.
  - Impact: M6 may add a transport term to the same forecast. M7 needs its own price tables but can reuse the diagnostic layout.
  - Commit: [compiler] price capabilities from measured work and routing demand

- M5-D27 Keep input length lists at the frontend boundary
  - Where: Prompt 4 §13, unmarked scope of the removal audit and §3 unchanged graph and tile IR.
  - Options: Change the public layer specification and upstream IR or retain their length list and delete executable per-length selection.
  - Choice: Keep the input list for compatibility with the specified graph and tile dialects and experiment grids. Use its maximum for workspace capacity. Delete the unused operation role metadata, old selection switch and obsolete ticket measurement. Label historical decisions by replacement area.
  - Evidence: The removal audit lists the remaining input, benchmark and historical references. The engine chooses only a capability entry interval. The entry test launches unlisted input lengths on both sides of a split.
  - Impact: M6 can reuse the same length bound. M7 needs capability entries for any new format, with no change to the public length list.
  - Commit: [docs] document worker progress and remove obsolete role metadata

- M5-D28 Observe resolved schedules at actual launches
  - Where: Prompt 4 §§14.3–14.5, unmarked test instrumentation and invocation initialization.
  - Options: Infer coverage from test inputs or observe resolved field values at the engine. Set the generation before every test call or initialize a debug engine near wrap once.
  - Choice: Record distinct field values when forward or plan calls return. Arm the independent host timeout on forward, plan and graph replay. Initialize only a new debug workspace at UINT32_MAX minus two. After one ordinary call and a diagnostic call, the first replay crosses wrap. Keep one CPU output per case until the opposite controller configuration runs.
  - Evidence: test_stress checks the generation on both sides of the replay loop. The workload and plan matrices compare output bytes across controller counts and against the reference. test_width_only checks uncut N=8,16,32 chains at fixed S. The session writes build/schedule-coverage.json for E6.
  - Impact: The watchdog and coverage collection are confined to tests. M6 must include any new kinds in coverage. M7 needs separate invariance evidence for each arithmetic format.
  - Commit: [tests] exercise controller invariance and graph rollover

- M5-D29 Keep the MMA group together across consecutive chains
  - Where: Prompt 4 §5.1, Expert::run and experiments/E3/select.cu.
  - Options: Poll the group queue alone or let all four warps independently scan movement and control queues and then regroup.
  - Choice: Keep the group intact. A selected chain may issue a weight page between MMA steps. Independent executors keep supplying its activation and weight pages.
  - Evidence: E3 at dc7dd69 uses the production selector and broadcast on empty queues. The median chain miss took 223 cycles. A miss, four independent scans and a rendezvous took 951 cycles. This measures the added polling cost only. A workload with persistent light work might recover that cost. The comparator does not establish which complete kernel is faster.
  - Impact: M6 should measure ready transfer density before changing executor sizes. M7 needs a new comparison if its lighter work changes the idle interval.
  - Commit: [reports] measure M5 scheduling and audit the worker runtime

- M5-D30 Separate production latency from diagnostic samples
  - Where: Prompt 4 §§12.4 and 15, unmarked choice of paired sample populations and attribution.
  - Options: Infer ordinary latency from the instrumented span or pair separate, matched inputs by workload, route and length.
  - Choice: Use ABBA graphs for acceptance. Record the opening and tail from a separate item trace. Compare a diagnostic lease execution against the forecast written by that same call. Measure log overhead with the engine device call, excluding host decoding. Apply full-activity calibrated stream throughput to active weight bytes.
  - Evidence: E6 measures perturbation explicitly. The driver refused hardware profiling. E4 retains a residual because concurrent work and wait intervals are not additive on the critical path.
  - Impact: M6 must include communication in its lower bound. M7 needs a format-specific stream measurement. Neither extension is implemented here.
  - Commit: [reports] measure M5 scheduling and audit the worker runtime

## Deviations

WP14 compares the graph-capable framework implementations. The
dynamic torch.where implementations were already ineligible in
M4.6. Their event latencies, older Jacquard versions before M4.6,
and hand overrides are outside this ranking. compare.tune tunes the
frameworks only. It contains no Jacquard search. The harness uses
the checked-in framework configurations and installed bundled
configurations. No new tuned Jacquard result was produced.

Performance misses and the remaining calibration discrepancies are
listed under Acceptance. The separate controlled experiment identifies
an expensive strategy but does not change the production schedule or
reprice an expert-wide publication dependency. The per-item comparison
covers dispatch by kind and actual service for projection chains.
Service errors for movement, control and epilogue items remain
unconfirmed. The hardware counter restriction prevents isolating
bandwidth loss. The residual in E4 includes it. No hardware behavior
is inferred from missing counters.

The E3 empty-queue comparison estimates regrouping overhead. Full
light-item execution by otherwise idle MMA groups was not measured.
The shared queue groups all chain variants of the same kind. Both
register modes can run the same variants. The fixed input panel,
slot bytes and single-CTA cluster have only one legal numeric value.
They cannot meet a literal requirement for two numeric values. The
only placement is round_robin and the complete four-strategy list
is required. E6 shows the exact observed domains. Earlier WP4–5
decisions had their commit links recorded together. WP14 expands
them into individual Commit fields.

The first push of c7806ff hit a proxy timeout. A retry fast-forwarded
origin/main before the next package was published. The first E3
probe invocation stopped at the idle-device check. The recorded
retry passed the same check. Measurements are from the clean revision
identified in each stamp. WP14 scripts were invoked from an external
directory so their result files could be archived in the same commit.
The campaign used independent GPUs for independent experiments.
Only the controlled comparisons themselves use a common physical GPU.

The E5 aggregate model remains uncorrected for the extra dependency
latency of packing. Calibration averages were not silently replaced
with application measurements. The fixed-geometry test is a diagnosis.
A second validation set with independent routes would be needed to
assess a model that prices exposed stalls. W5 excludes the backend
that failed admission. Raw errors are retained.

WP13 tests the natural distribution with the internal router and
the four explicit distributions with the external interface. The
full grid checks plan snapshots and compares ordinary calls and CUDA
graphs. Stress checks every replay output and validates the complete
lease log immediately before and after each replay series. There is
no per-replay logging inside the captured production graph. The
independent host watchdog terminates a blocked pytest process with a
stack trace. Only debug device timeouts produce worker snapshots.

WP12 keeps the public length list in MoESpec and the unchanged
graph and tile dialects as required by §3. Their field names also
appear in tests and benchmark grids. The comparison worker adapts
older engines inside isolated installations. The schedule reader
rejects the old schema. The obsolete rule-only chooser argument
was removed from both drivers. Earlier decisions remain as historical
evidence. See the removal audit under Self-check.

WP11b uses a bounded menu and two register allocations. Only the
opening form, per-count strategy, width, S, entry partition and runtime
prices respond to calibration. The group count, depth, mode capacities,
prefix count, regulator gains and horizon remain policy inputs.
The aggregate model estimates one residual row at the lowest sampled
activity and uses a representative two-part merge. Bootstrap prices
are conservative projection maxima across the menu. The controller
count changes the estimated share but leaves the price coordinates
and cuts invariant. The compile report prices the resolved menu with
its minimum-cost strategies, so a forced runtime ablation does not
have an independent compile prediction. The initial collector uses
the pre-pricing chooser, as recorded below. The WP11a grid includes
a six-variant dispatch observation. Recalibration with the priced
chooser limits the sweep to the five handlers covered by unit.
The release measurement of production latency is deferred to WP14.

WP11a stages the schema 4 collector before switching the compiler
reader. Production measurement kernels use the preceding chooser and
its dispatch grid, so collecting a new grid does not depend on its own
output. The page pool curve uses the stream probe. Acquisition plus
release uses the production bitmap. The race sample contends two
lanes on a lease. The control sample uses one synthetic donor and
measures receipt through issue on a second CTA. The gather timing
includes completion, and the TMA timing measures the same transfer
shape in a separate dense source. The production unit fit includes
the actual chain waits. The estimate of the select publication hop
subtracts the last recorded select end from the earliest observation
of completion. This can be negative because select releases before
the trace is written.

WP10 uses the existing dispatch grid until WP11. Its compile report
contains code size and entry cost estimates. Layer predictions await
the new calibration. The merge price is an amortized fixed term per
row. The chooser requires the complete activation menu. Shared leases
use cyclic placement. The new W1–W5 v2 comparison files are controls,
one per route source and workload. No manual tuning result is implied.
The MMA opening uses a dedicated two-panel staging area, with a
warpgroup rendezvous per router panel. This does not affect the
expert chain retirement protocol.

WP9 supports zero or one controller, one CTA per cluster. Migration
requires a key greater than all keys already assigned to the recipient.
The controller considers original routed intervals only. A transferred
lease cannot migrate again. These restrictions preserve P1 with one
publisher, but may exclude an otherwise profitable move. The initial
rate and control thresholds come from policy until WP11. The progress
log samples on completion. Each transferred lease includes endpoints,
grant kind, CAS success time sampled before inbox publication and the
two forecast completion timestamps. The debug delay applies after
selection in the worker loop. It does not delay the opening.

WP8 keeps the same executor mask in both modes. The compute mode
uses the balanced allocation and the stream mode redistributes
registers. The current pipeline requires at least one independently
scheduling warpgroup to keep issuing activation pages, so a mode
with every group executing MMA is unavailable. All groups change
register budgets in the generated dual-mode configuration. Movement
during a switch by unaffected groups remains untested. Two-group
configurations without legal headroom have one balanced mode. The
forced stream override is rejected on those entries. The table uses
temporary signed benefits and a switch cost until WP11. Lookahead
is bounded by the current materialized local chunk. Switch timestamps
record the drained rendezvous. The E3 protocol probe measures
instruction latency separately.

WP7 uses temporary policy widths until the WP11 measurements. Each
strategy range explicitly records legal widths for forced outer and
resident tests. S=2 is limited to the up projection. The down projection
uses S=1 and TMA with a separate completion target derived from the
up-projection variant. The resident block has dedicated storage, so
changing its key requires retiring older frames. This avoids evicting
live data but may reduce overlap. E3 has yet to measure that cost.

WP6e replaces the original executable path, the v1 schedules and the
obsolete manual search. The comparison driver uses actual lengths for
v2 and only pads inputs to older isolated baselines. The new manual
files are due in WP10. The original calibration readers remain until WP11.
The graph and tile still carry the input length list for the maximum
workspace dimension. The worker compiler does not specialize by length.

WP6e starts shared work after selection. It charges the actual static
load in bootstrap, but cannot overlap the opening with shared computation
while opening and expert queues share storage. Only L2 prefetch is early.
The single-mode chooser uses GEMV with one split. MMA route, additional
modes and activation strategies are pending. The initial selector keeps
MMA groups intact between chains until the E3 comparison. Trace counts
unsuccessful control polls as idle and includes helper weight issues in
chain time. The first-row timestamp and last pre-release timestamp test
the hidden dependency. Neither measures propagation latency. The
debug timeout covers the selection loop, with per-SM control snapshots.
A warp stalled inside a barrier still needs the independent WP13 watchdog.
No latency inference is made from development runs.

The WP6d intermediate chooser is independently invocable in jq-opt.
It has the initial single-mode, streaming, GEMV-only scope and integer
policy prices. It is not the final cost model. The compiler driver and
runtime still consume the original schedule until the WP6 cutover.

WP2 measurements ran in parallel with independent WP3–WP5 gates.
The probe and reproduction commands shipped before WP3. The raw
reference files are published after those packages to keep each
already tested tree intact. This early collection cannot establish
same-window latency comparisons for WP14, which requires a fresh
matched reference run.

WP5 uses the same cuts across token blocks of an expert, restarting
shorter targets at each row. Carrying an arbitrary cost remainder across
blocks could change the FP32 association for a token assigned to a
different list position on replay. D08 records the rule. The active-load
calculation uses repeated elimination. Its worst-case number of rounds
is bounded by the number of work SMs. Linear worst-case work and the
first-page latency target were unconfirmed at WP5. E3 now measures the latter. The number of workers
must fit the CTA. Static placement and prefetch have device interfaces,
with their actual launch and ordering deferred to WP6.

Prompt 4 §16 stages the replacement of the existing execution path in
WP6. Rules 13 and 15 are the target contract for that replacement.
The M4.6 reference still contains fixed roles and per-size schedules.

## Test results

The fresh production worktree at dc7dd69 had no build directory.
[Full clean gate](check.log) recorded 23 lit, 33 CUDA and 352 Python
passes. Only test_qwen3_checkpoint skipped because
JQ_QWEN3_30B_A3B_PATH was unset. No numerical tolerance changed.
[Every schedule path](experiments/E6/results.md) appears in the
resolved launch observations.

**Width conclusion.** Confirmed bitwise equal for W1 external all-same
at B=64, uncut streams with S=1 and N=8, 16 and 32, with and without
a controller. test_width_only verifies the part counts before comparing
bytes. This is evidence for those shapes and inputs only. Strategies
that change N or S, entry subsets that restrict width, and changes to
lease targets or snapping can change FP32 grouping. The fixed-width
strategy test aligns row boundaries. Different cut configurations use
the numerical oracle. Modes use the same menu on this implementation.

The WP12 probe build found one stale registration after removal of
the contention measurement. Removing the registration restored the build.

The first WP11b gate stopped after the missing-calibration fixture hit
the earlier dtype rejection. The test now uses the supported synthetic
BF16 layer and still requires the full collection command in the error.

WP10 and WP11a passed 23 lit, 33 CUDA and 278 Python tests each,
with the optional checkpoint skipped. WP11b development surfaced
an obsolete controller-count expectation and a split round trip
whose compile report used the pre-import entry cost. The new test
checks one controller. Repricing the resolved menu fixed the round
trip. All 23 lit cases passed. An early prologue run overflowed
the finite trace on the long workload. The clean collector increased
the per-warp allocation and retained overflow detection. The resource
trials in D25 and D26 failed zero-spill assertions before the fixes.
A development test process that loaded the old decoder before a
rebuild then compiled a stress kernel with the new plan header.
It reported an invalid first record. Only a fresh consistent build
counts for acceptance.

WP10 passed 23 lit cases and the schedule field test during development.
The multi-entry and both split-router e2e cases passed. The independent
MMA test also passed. The first standalone WP9 stress invocation ran
past its 700 s shell limit. Two diagnostic runs with periodic progress
output were stopped after confirming repeated forward progress with
and without suppressing redundant debug snapshots. The original
snapshots remain enabled. Neither diagnostic run counts as a stress
pass. The full gate runs both routes without that shell limit.

WP8 passed 22 lit, 31 CUDA and 187 Python tests. Only the optional
checkpoint test was skipped. WP9 development runs of test_controller
checked the grant state, issue horizon, speed, hysteresis, move limit
and pool threshold. The five test_migration cases verified real moves
and unassigned grants, compared enabled and disabled migration on
the same table, and checked the output bytes against zero controllers.
The trace distinguishes migration from pool grants. Plan checks cover
key order, ownership, transfer before issue and inbox bounds.

WP8 development checks passed 12 consecutive repetitions of
`ctest --test-dir build/tests/lib -R test_expert --repeat until-fail:12`
with varying warp arrival delays. The graph test
`test_mode_transitions` observed both modes and a mode change
inside the same call. Both forced settings and table-driven replay
preserved the output bits. Two initial lit expectations described the
old loop invocation and a width no longer in the temporary default
menu. The tests now check the mode-aware executor and exercise the
same resident storage rejection with a compiled width. WP7 passed
22 lit, 31 CUDA and 186 Python tests. The optional checkpoint was skipped.

WP7 exercises the four strategies in test_expert for each issue layout
and target price. The first full artifact exposed C7510 when ptxas
outlined the 64-column chain lambda. Giving the chain visitor an
explicit force-inlined call operator eliminated the diagnostic. The
synthetic internal fixture then reported no stack or spill bytes.
The W1 plan matrix passed on both routing sources. The strategy test
fixes N at eight and snaps to row boundaries. It compares raw bytes
under graph replay and plan logging on all five routing patterns.
Changing width or split geometry still needs separate WP13 coverage.
WP6e passed 22 lit, 31 CUDA and 181 Python tests with the optional
checkpoint skipped.

WP6e migrated the e2e matrix to actual lengths and both routing sources.
The initial lit run still invoked removed passes in 14 tests. A second
run exposed workspace naming assumptions in the rename case. The
updated tests check typed operations and the emitted entry, with explicit
rejection on targets lacking WGMMA. A trace build initially missed the
warp size declaration. Adding the Derived header fixed the build.
The debug driver rejected C7510 as described in D15. The revised
debug and traced kernel tests passed. The synthetic, W1 and shared
smoke runs used a preliminary tolerance and are excluded from acceptance.
The formal tests use tests/checks.py without changing either tolerance.
The optional checkpoint import is skipped when JQ_QWEN3_30B_A3B_PATH
is unset.

A prototype built for both generic and architecture-specific CUDA targets
failed on the generic target because it lacks WGMMA. The probe now compiles
only for the architecture named by the target. A joined register path failed
the instruction check with C7507. A single-warp timing prototype included
the wait for the wider groups in the switch interval. D01 separates the
two intervals. None of those trials supplies a reported latency.

WP3's first lit run rejected the expected SMEM diagnostic. The test
miscomputed the total, and inspection showed that scratch for independent
warps must be reserved four times per group. The verifier now accounts for
that concurrency. The corrected fixture checks the entire byte count.
All 28 lit cases passed on the repeat. The previous IR remains in use
until WP6, as required by the execution cutover in §16.

WP4's first pool test build lacked the BF16 type include, then exposed
the mutable barrier pointer required by mbarrier helpers. Both compilation
errors were fixed. All six new GPU test binaries passed individually.
The first WP4 and WP5 gates passed the functional suites but failed
clang-format on Pool::ready. The method was reformatted for both repeats.
The controller response to stale telemetry belongs to WP9. The existing
transfer implementation remains a reader dependency until WP6.

WP5's initial test_select_lists launch reported a misaligned address.
The fixture placed vector logits directly after odd-length metadata.
The fixture now aligns the logits to 16 bytes as in the production layout.
Internal and external list properties and the bootstrap matrix passed.
The internal weights use the existing softmax tolerance.

WP6a test_worker passed 30 consecutive CTest repetitions with the
two mask assignments. The initial mask fixture used a stack allocation
and now reads a device table. The revised test reports zero stack and
spill bytes. D09 records the C7515 diagnostic. Reproduce with
`ninja -C build test_worker`, `ctest --test-dir build/tests/lib -R
"^test_worker$" --repeat until-fail:30` and
`cuobjdump -sass build/tests/lib/test_worker | grep DEPBAR`.
Only the integration build can establish production behavior.

WP6b test_dispatch passed 16 CTest repetitions with four target costs,
a partial final token block and one inactive expert. The test checks
issue, completion and coverage without computing assignments on the host.

WP6c test_expert passed 20 consecutive repeats. It uses a cooperative
launch, three target costs, two executor masks, compact BF16 hidden
rows and FP32 partials. Before every launch it poisons the output
and compares every resulting BF16 bit pattern with a host reference.
The initial standalone nvcc invocation also targeted generic SM90
without WGMMA support. Use the architecture-specific CMake target.
Before the D11 indexing change the kernel reported 88 bytes of stack.
Afterwards it reports no stack or spills. Inspect with
`ninja -C build test_expert` and
`cuobjdump -sass build/tests/lib/test_expert | grep DEPBAR`.
The compiler and Engine have yet to switch to this executor.

WP6d added a deterministic choice test and rejection cases for v1,
unassigned work without a controller, incomplete strategy coverage
and incomplete warpgroup masks. The first isolated lit invocation
lacked lib/ops.json because only the compiler targets had been built.
After building the registry, all 29 lit cases passed.

The final counts require the WP13 clean build. The optional checkpoint
test depends on a local checkpoint.

## Experiments

### Reproduce the final campaign

Use a clean dc7dd69 worktree with its own editable installation, submodule
headers and LLVM installation. Keep both supplied v4 originals in its
parent for the source audit. Use the absolute path to the published
experiments directory for EXP. Set JQ_RESULTS to a fresh directory
outside Git, JQ_CACHE to the shared input directory, JQ_M46_TREE to
the clean 0df8dd6 checkout and JQ_M46_ENV to its isolated Python
environment. Use one idle H800 per concurrent process. A serial run
with one device uses the same cases.

```sh
bash "$EXP/run.sh"
```

The archived run used device 1 for all reference and comparison
measurements, 0 for W1 and W5 diagnostics, 2 for W2 through W4
diagnostics and 3 for the empty-queue probe and clean build.
The test ran in a fresh checkout without a build directory. Its
byte comparison was run at the same revision in the main checkout
alongside the original documents. The profile and timing datasets
use the common seed and workload files. The results include the
[environment](env.txt) and [isolated package inventory](experiments/E1/current/env.json).
All measurements below use the unmodified production revision.
Earlier WP2 and WP11 measurements are labeled separately.

For an analysis-only replay from the repository root, run
`python reports/m5/experiments/results.py reports/m5/experiments`
and `python reports/m5/experiments/E2/packing_results.py reports/m5/experiments`.
The archive names the final reference directory matched to keep
the WP2 reference intact. The raw logs have terminal escapes and
trailing whitespace removed.

### E1. Default against reference and framework implementations

**Setup.** Run `bash "$EXP/E1/run.sh"`. The two revisions execute
sequentially on one GPU. Compare default graphs against admitted,
tuned graphs in forward and reverse order. Retain drift retries.
The historical M4.6 pass uses its own engine, supporting files and
input padding. Both use the same cached input and valid count.

**Results.** [All 300 points](experiments/E1/results.md) and
[raw M5 data](experiments/E1/current). The SoL denominator uses only
active weight bytes divided by the highest calibrated full-activity
stream rate times the queried SM count. The original comparison
harness also exports an I/O-inclusive metric for historical use.

![Speedup by workload](experiments/E1/summary.svg)

**Observations.** No manual schedule enters acceptance. Framework
configuration provenance is in each result. The sglang-triton-kernels backend failed compilation at W5 admission for both 8 and 64 tokens. The original diagnostic is in [W5 admission](experiments/E1/current/W5_experts.json). The event-only dynamic
shape implementations are excluded. Separate runs of each revision
do not cancel clock drift between revisions. The framework versus M5
comparisons use the same ABBA harness and same device within each case.

### E2. What each scheduling level contributes

**Setup.** Run `bash "$EXP/E2/run.sh"`. This is also the common
acquisition step for E3–E6. A0 comes from the final reference.
A1 disables the controller and fixes streaming and the balanced mode.
A2 adds the controller, A3 enables the strategy table and A4 enables
the mode table. F1 and F4 restrict the masks to a single control
executor, one weight issuer, two activation executors and two compute
groups. Opening, combination and packing remain covered. The default
unassigned fraction is zero. A3 also removes mode selection from A4.
The two other removals disable migration or fix streaming. The
no-controller setting isolates the cost of keeping the controller
resident from its ability to move work.

**Results.** [Matched ratios and individual observations](experiments/E2/results.md).
A ratio above one favors the second setting.

| Workload | Change | Points | Geometric ratio | Faster points |
|---|---|---:|---:|---:|
| W1 | A0 → A1 | 18 | 0.0890 | 0 |
| W1 | A1 → A2 | 18 | 1.0635 | 13 |
| W1 | A2 → A3 | 18 | 0.7608 | 12 |
| W1 | A3 → A4 | 18 | 0.9091 | 3 |
| W1 | F1 → A1 | 18 | 1.0380 | 9 |
| W1 | F4 → A4 | 18 | 0.9373 | 3 |
| W1 | no_strategy → A4 | 18 | 0.7972 | 13 |
| W1 | no_migration → A4 | 18 | 1.1378 | 15 |
| W1 | no_controller → A4 | 18 | 0.9939 | 9 |
| W5 | A0 → A1 | 18 | 0.1283 | 0 |
| W5 | A1 → A2 | 18 | 0.9012 | 4 |
| W5 | A2 → A3 | 18 | 0.8045 | 12 |
| W5 | A3 → A4 | 18 | 0.9968 | 13 |
| W5 | F1 → A1 | 18 | 0.9857 | 8 |
| W5 | F4 → A4 | 18 | 0.9323 | 6 |
| W5 | no_strategy → A4 | 18 | 0.7894 | 12 |
| W5 | no_migration → A4 | 18 | 1.1664 | 14 |
| W5 | no_controller → A4 | 18 | 0.9245 | 6 |

![Ablation medians](experiments/E2/summary.svg)

**Observations.** A0 to A1 changes the entire execution layer as well
as the opening. A1 to A2 also changes the number of work CTAs.
F1 to A1 and F4 to A4 compare masks using one worker implementation.
A forced strategy may change S or N. Uninstrumented ablation timings
use two graph passes over the rotating layers, with one series of
50 replays per point. The A0 measurement uses E1 ABBA. Diagnostic
calls use layer zero. Each recorded M5 wait fraction is a share of
observed executor cycles, weighted by participating warps. The
reference trace uses its original compute groups and active SM span.
These populations differ. The relative timing of a controller round
can affect both movement counts and trace spans.

On both workloads A1 loses to A0 at every tested point. The controller
helps W1 with streaming, while W5 pays more than it recovers. Removing
migration while retaining the controller worsens the geometric mean
for both. Disabling the entire controller frees a work SM and gives
a different comparison. A4 loses to fixed masks in geometric mean
on both workloads. The adaptive strategy wins at many small points,
but its largest losses dominate the geometric mean.

#### Packing at fixed geometry

Run `bash "$EXP/E2/packing.sh"` then
`python "$EXP/E2/packing_results.py" "$JQ_RESULTS"` on an idle
H800. The paired ABBA control was run on device 2. The only change
was replacing permute entries with stream, keeping all prices, N,
S, mode policy and lease targets fixed. The default measurements
in E1 remain the acceptance values.

| Route | B | Default µs | Without packing µs | Ratio | Median packed experts |
|---|---:|---:|---:|---:|---:|
| natural | 64 | 8068.86 | 7453.18 | 1.083 | 5.0 |
| natural | 1024 | 273582.34 | 25171.43 | 10.869 | 128.0 |
| zipf:1.2 | 64 | 10608.15 | 9703.98 | 1.093 | 14.0 |
| zipf:1.2 | 1024 | 192342.79 | 26202.92 | 7.341 | 115.0 |

The extra cost grows sharply at 1024. A3 keeps the balanced mode
and still shows the high latency. Disabling migration alone does
not remove it. Each expert's entire packing operation runs on one
warp. Other workers see an unmet prerequisite until publication.
The table prices packing per row but distributes work across SMs
in the aggregate forecast. It misses the effect of this dependency
on many later leases. The experiment isolates the strategy change,
not the exact share due to the copy, polling or issue order.

### E3. Mechanism costs

**Setup.** Run `bash "$EXP/E3/selection.sh"` and use the common E2
trace. The register, pool, control and dispatch calibration probes
are detailed below. The first weight marker is the start of a selected
weight item. Helper issues inside a chain have no separate marker.

**Results.** [Opening times, selection costs and direction-specific
switch observations](experiments/E3/results.md). The old reference
planning intervals appear in [the matched reference traces](experiments/E1/matched).
See D29 for the idle group experiment.

![Selector trials](experiments/E3/summary.svg)

**Observations.** The empty-queue test measures a missed chain followed
by four independent scans and a rendezvous. It does not model a useful
light task. The weight issue path checks ownership before posting.
Moved leases have no issued demand pages to invalidate. Speculative
L2 residency from prefetch cannot be inferred from this log.
Controller handoff on the production trace measures the ownership
publication sample to issue. The microbenchmark uses its own clock
boundaries. The last SM finishing and the median SM finishing refer to
the last useful work on each worker, excluding the controller. Tail
fractions divide their difference by the instrumented layer span.

The median selection times in [E3](experiments/E3/results.md) exceed
the M4.6 command dispatch range of 60–130 cycles. Successful work-item
selection includes scanning, readiness checks, synchronization and
any slot binding. The command dispatch figure uses a narrower boundary.
The large packing selection time includes time spent acquiring the
queues. It is not an isolated memory transfer measurement.

### E4. Timelines and unassigned loss

**Setup.** Run `bash "$EXP/E4/run.sh"` after the measurements.
Use W1 with natural and hot routing at 1, 64 and 1024 tokens.
Render one row per worker, retaining mode and transfer markers.

**Results.** [Six timelines and gap accounting](experiments/E4/results.md).

**Observations.** The host reports ERR_NVGPUCTRPERM. DRAM, L2
throughput and stall counters are unconfirmed. The table scales
opening and tail to uninstrumented latency. Remaining time is allocated
using worker cycle shares and observed combine occupancy. These are
estimates. The unassigned residual reconciles each row to the gap.
It includes concurrent waits, idle time and unavailable bandwidth
measurements. A unique causal attribution is unavailable.

### E5. Accuracy

**Setup.** Run `bash "$EXP/E5/run.sh"`. For whole layers use
the compiler prediction at B and route. For per-worker error use the
controller-free device forecast and the last lease completion of the
same logical worker. Summarize transferred work separately. Compare
the projection price against each logged chain's pages and elapsed
time. Use selection cycles to compare dispatch by kind.

**Results.** [Prediction errors, tail comparison and raw per-case table](experiments/E5/results.md)
and [initial calibration fits](experiments/E5/fits.md).

| Route | Median absolute layer error | Median worker error | Median tail without controller in µs | With controller in µs | Median w13 error | Median w2 error |
|---|---:|---:|---:|---:|---:|---:|
| natural | 43.09% | 40.48% | 8850.35 | 3622.14 | 28.33% | 4.56% |
| uniform | 45.78% | 51.96% | 9740.05 | 3751.23 | 30.85% | 11.73% |
| zipf:1.2 | 49.79% | 26.35% | 6966.46 | 5473.47 | 23.11% | 2.40% |
| hot:8 | 75.14% | 32.80% | 8689.54 | 5339.71 | 23.51% | 6.92% |

![Absolute relative error](experiments/E5/summary.svg)

**Observations.** Natural uses the internal opening with uniform
expert demand. The hot demand model concentrates all mass on eight
experts, while the generator shares mass with the remaining experts
when there are more than eight. The predicted residual row does
not capture the ordering of distant producer and consumer leases.
A chain measurement includes dispatch and waiting. A service price
for an isolated operation cannot independently explain dependency
stalls in a full layer.

### E6. Correctness and perturbation

**Setup.** Run `bash "$EXP/E6/run.sh"` in the clean production tree.
Use E2 single-layer graph timings for the ordinary entry, trace build
and device log. The last includes initialization of the diagnostic
tensor. It excludes copying to the CPU and Python decoding.

**Results.** [Test summary, coverage and overhead](experiments/E6/results.md).

![Single-layer diagnostic overhead](experiments/E6/summary.svg)

**Observations.** Separate invocations can observe different transfer
and queue timings. Individual differences can be negative.
No optional checkpoint was supplied.

### WP11 initial E5 calibration

**Setup.** Use a clean worktree at d4f3f7a with its own installed
environment. Set JQ_COLLECTOR to that tree, JQ_RESULTS to a fresh
directory and CUDA_VISIBLE_DEVICES to the idle calibration device.
Run `bash reports/m5/experiments/E5/calibrate.sh` from the M5 tree.
Install device.json under calibration using its device key and copy
raw into experiments/E5. Run `python reports/m5/experiments/E5/fits.py`.

**Results.** [All fit coefficients and R²](experiments/E5/fits.md)
are checked against [raw group observations](experiments/E5/raw).
The installed device file contains the cost tables and group stamps.

**Observations.** Unit includes waits and dispatch includes tracing.
The step probe uses two endpoints. A high fit score cannot establish
whole-layer accuracy. E5 above tests that separately.

### WP2 reference and feasibility

With the isolated 0df8dd6 Python installation active and the reference
worktree clean, set JQ_M46_TREE to that checkout, JQ_CACHE to the
comparison dataset and JQ_RESULTS to a fresh directory outside the
repository. Select the same GPU as E1 with CUDA_VISIBLE_DEVICES.
Run `bash reports/m5/experiments/E1/reference.sh` from the M5 checkout.
Copy the JSON and environment text to experiments/E1/reference and
the two JSONL files to experiments/E2. Run
`python reports/m5/experiments/E1/reference.py` to verify provenance,
admission, capture and grid completeness and regenerate both CSVs.

The 300 graph timings and 120 trace summaries cover the expected grids.
The A0 table joins the 36 requested cases on workload, route and length.
It uses the final attempt and retains all trials in raw JSON. W1 hot:8
at 256 and W3 natural at 128 and 512 still exceeded the round drift
threshold on repeat. The original harness measures bandwidth separately.
Use the stored weight bytes and the final calibrated stream rate for
acceptance. Trace wait fractions and the tail over active SMs come from
instrumented runs. Their span excludes work outside the recorded commands.
The environment probe reported ERR_NVGPUCTRPERM. Recheck at E4.

Run `bash reports/m5/experiments/E3/run.sh` with the M5 environment
and a clean checkout. The register probe used a separate idle GPU.
[Raw results](experiments/E3/reconf.json) include the build flags,
allocation instructions and both timing series. The protocol takes
less time than the arrival spread in every tested case. Charge the
drain separately when deciding to reconfigure. Production resource checks appear in the WP13 workload tests.

## Acceptance

| Prompt 4 §17.2 | Conclusion | Evidence and next measurement |
|---|---|---|
| W1 per point vs M4.6, small natural and Zipf, geometric speedup ≥1 | Missed | Summary and [all matched cases](experiments/E1/results.md). Compare the reduced queue cost and same-width packing control jointly. |
| W2–W5 geometric speedup ≥0.9 | Missed | Summary and E1. Repeat the W1 fixed-geometry control on each workload. |
| Median SoL ≤1.3 through 256 and ≤1.5 through 1024 | Missed | Summary. Even the small uninstrumented cases spend more than streaming time. Measure useful bytes concurrently with queue utilization when counters are available. |
| W1 first issue and count-to-issue thresholds | Missed | E3 below. The interval after bootstrap includes first expansion and queue acquisition. Separate prefix construction from first reservation using device stamps. |
| Worker tail ≤10% from B=16 | Missed | E3 below. Migration alone cannot prevent blocked prefixes. Compare exact readiness times to the order of initial grants. |
| Correctness, progress and determinism | Passed tested grid, partial stress logging | E6, plancheck, controller invariance, delay and rollover. Each stress replay compares bytes. Only the bracketing calls log all leases. |
| Removal | Qualified | Self-check 8 records surviving identifiers and their uses. No earlier command executor remains. |
| v2 fields and coverage | Partial | E6 includes the full schema. Single-value numeric fields listed in Deviations. |
| P1–P6 and determinism | Documented | [Progress argument](../../docs/design.md#progress-argument) and following section, under cooperative residency and eventual lock acquisition. |
| E1–E6 and three scheduling levels | Partial | E2 separates the three levels and fixed masks. E4 and E5 limitations are in Deviations. |
| Publication and audit | WP14 report and self-check | Commit list below. The final commit records its successful gate in its body. |

| W1 route | First wload at B=1 in µs | Worst count-to-issue through B=64 in µs | Count-to-issue at B=1024 in µs |
|---|---:|---:|---:|
| natural | 103.392 | 39.072 | 40.384 |
| uniform | 37.664 | 38.112 | 36.832 |
| zipf:1.2 | 38.208 | 37.408 | 37.024 |
| hot:8 | 38.784 | 37.120 | 37.344 |

At B ≥ 16, 10 of 200 traced tails meet 10%. Median 35.90%, maximum 61.97%.

The failed targets remain unchanged. The ordinary graph runs rule out
trace overhead as the sole cause. The packing control explains a
large part of the W1 large-batch regression. Its streaming case is
still slow. The next experiments should measure useful work per
successful selection and the propagation of packing readiness along
the lease key order before changing the price model.

## Self-check

Checks below use the last production revision. The final report commit records its own gate in its message.

### 1. Rules

```text
cmp AGENTS.md CLAUDE.md && sed -n '/^13\./,/^$/p' AGENTS.md
13. Schedules. Every scheduling parameter (capability set, register modes, pool sizes,
    controller count, runtime tables, thresholds and ablation switches) lives in the
    schedule. Runtime decisions are made only by the device scheduling functions in
    jq-lib (bootstrap, controller loop, worker selection) from those parameters.
    Passes, the emitter and all other jq-lib code read decisions and never choose.
    Only the capability chooser reads policy thresholds.
14. Baselines. Performance comparisons follow docs/benchmarking.md: same device, same
    data, CUDA graphs, tuned baseline configurations, recorded versions and an output
    check before timing.
15. No warp roles. Code never selects a kind of work by comparing a warp or warpgroup
    index. Work items carry capability requirements; executors take items through the
    worker selection function and capability masks. Index comparisons are allowed only
    to elect a leader or a lane within one item.

exit 0
```

The schedule and no-role rules agree byte for byte.

### 2. Identity and subjects

```text
git log 0df8dd6..HEAD --format='%h %an <%ae> %cn <%ce> %s'
dc7dd69 Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [tests] exercise controller invariance and graph rollover
a9c9935 Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [docs] document worker progress and remove obsolete role metadata
c7806ff Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [compiler] price capabilities from measured work and routing demand
d4f3f7a Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [bench] calibrate worker execution and control primitives
5cad2f0 Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [compiler] partition capability entries and validate schedule v2
0edc662 Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [lib] migrate unissued leases from a cooperative controller
f8dfd83 Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [lib] switch register budgets at drained lease boundaries
b192a7c Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [lib] dispatch activation strategies by expert count
dbb82be Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [compiler] lower worker capabilities to one persistent entry
0a7b604 Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [compiler] choose and validate a single capability set
6a5b3f4 Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [lib] run routed projections with the lease dispatcher
8b3b89b Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [lib] expand lease intervals into bounded local work
4c31798 Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [lib] select typed work and retire shared operand pages
f3f082d Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [reports] archive the clean reference and register probe results
a5fe4bf Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [lib] publish token lists and derive leases from route counts
3794277 Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [lib] add shared page pools, ready work and lease ownership
45a3077 Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [compiler] verify typed work and lease dependencies in warp IR
1818e41 Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [bench] verify persistent warpgroup register transitions
a05ee56 Junhui Peng <pengjh0111@hnu.edu.cn> Junhui Peng <pengjh0111@hnu.edu.cn> [docs] introduce the v4 design and M5 execution contract
exit 0
```

Every subject uses a scope and every author matches the committer.

### 3. Gates

```text
git log 0df8dd6..HEAD --format='%h %b'
dc7dd69 scripts/check.sh passed in 2667 seconds.

a9c9935 scripts/check.sh passed in 1560 seconds.

c7806ff scripts/check.sh passed in 1615 seconds.

d4f3f7a scripts/check.sh passed in 1960 seconds.

5cad2f0 scripts/check.sh passed in 1990 seconds.

0edc662 scripts/check.sh passed in 1869 seconds.

f8dfd83 scripts/check.sh passed in 907 seconds.

b192a7c scripts/check.sh passed in 538 seconds.

dbb82be scripts/check.sh passed in 321 seconds.

0a7b604 scripts/check.sh passed in 1680 seconds.

6a5b3f4 scripts/check.sh passed in 1613 seconds.

8b3b89b scripts/check.sh passed in 1548 seconds.

4c31798 scripts/check.sh passed in 1697 seconds.

f3f082d scripts/check.sh passed in 1594 seconds.

a5fe4bf scripts/check.sh passed in 1593 seconds.

3794277 scripts/check.sh passed in 1564 seconds.

45a3077 scripts/check.sh passed in 1598 seconds.

1818e41 scripts/check.sh passed in 1673 seconds.

a05ee56 scripts/check.sh passed in 1646 seconds.

exit 0
```

Each commit body records its gate. No co-author trailer occurs in the output.

### 4. Constants

```text
git grep -nE '\b(132|228|65536|2619|1980|3350|2619000|1980000)\b|H800|H100' -- compiler lib runtime python bench targets
bench/calibrate/jqcalibrate/production.py:221:                                "tables": {"strategy": table, "sigma": 65536},
compiler/config/policy.yaml:15:  mode_hysteresis: 65536
compiler/lib/Support/Specs.cpp:47:        return int64_t(v * 65536 + 0.5);
compiler/lib/Support/Specs.cpp:50:        return i.getInt() * 65536;
targets/sm120a.yaml:19:regs: {file_per_sm: 65536, max_per_thread: 255, alloc_step: 8, realloc: {min: 24, max: 256, step: 8}}
targets/sm90a.yaml:21:regs: {file_per_sm: 65536, max_per_thread: 255, alloc_step: 8, realloc: {min: 24, max: 256, step: 8}}
exit 0
```

The calibration input uses the full Q16 fraction. Policy uses a unit Q16 multiplier. Both Specs.cpp lines convert numbers to Q16. The two target descriptions specify architectural register limits. Specs checks the measured device attribute against the target. The chooser uses the smaller of those two inputs.

### 5. Executor identity

```text
git grep -nE 'if *\(.*(warp|group|threadIdx\.x */)' -- lib/jq compiler/lib/Emit runtime
compiler/lib/Emit/ObjectEmitter.cpp:240:      if (auto group = layout.getGroup())
compiler/lib/Emit/WorkerLoop.h:107:  if(threadIdx.x%warpSize==0)*reinterpret_cast<unsigned*>(trace.shard)=0;
compiler/lib/Emit/WorkerLoop.h:203:  if(C::mmaMask & (1u<<(threadIdx.x/threadsPerGroup))){
lib/jq/l2/ctrl/bootstrap.cuh:180:    if (lane == warpSize - 1)
lib/jq/l2/ctrl/bootstrap.cuh:186:      if (i < warp)
lib/jq/l2/ctrl/expert.cuh:287:          if (!(threadIdx.x % warpSize))
lib/jq/l2/ctrl/expert.cuh:308:          if (!(threadIdx.x % warpSize))
lib/jq/l2/ctrl/expert.cuh:313:          if (!(threadIdx.x % warpSize)) {
lib/jq/l2/ctrl/opening.cuh:45:      if (!(threadIdx.x % warpSize))
lib/jq/l2/route/topk_select.cuh:32:    if (!(threadIdx.x % warpSize))
exit 0
```

ObjectEmitter reads layout metadata. WorkerLoop elects trace writers and intersects masks for a scheduled group. Bootstrap elects a scan lane and sums preceding warp prefixes. Expert elects one issuing, finishing or logging lane. Opening and selection use warp leaders. No numeric warp ID assigns a work kind.

### 6. Policy and pricing

```text
git grep -nE 'CostModel::read|jq.policy|jq.calibration_path' -- compiler/lib compiler/test
compiler/lib/Support/CostModel.cpp:15:Expected<CostModel> CostModel::read(StringRef path, const DeviceInfo &device) {
compiler/lib/Transforms/AttachSpecs.cpp:60:    module->setAttr("jq.calibration_path", StringAttr::get(context, calibration.getValue()));
compiler/lib/Transforms/AttachSpecs.cpp:63:    module->setAttr("jq.policy", *policyAttrs);
compiler/lib/Transforms/ChooseCapabilities.cpp:40:    auto root = module->getAttrOfType<DictionaryAttr>("jq.policy");
compiler/lib/Transforms/ChooseCapabilities.cpp:109:    auto calibration = module->getAttrOfType<StringAttr>("jq.calibration_path");
compiler/lib/Transforms/ChooseCapabilities.cpp:112:    auto model = CostModel::read(calibration.getValue(), *device);
compiler/test/lib/TestCostModel.cpp:16:    auto calibration = module->getAttrOfType<StringAttr>("jq.calibration_path");
compiler/test/lib/TestCostModel.cpp:27:    auto model = CostModel::read(calibration, *device);
exit 0
```

AttachSpecs transports attributes. ChooseCapabilities reads policy and calls the model. TestCostModel is the synthetic lit harness. The model definition is in Support.

### 7. Device functions

```text
git grep -nE 'struct (Bootstrap|Controller)|Selection select\(|__device__ Lease (create|describe)' -- lib/jq/l2/ctrl
lib/jq/l2/ctrl/bootstrap.cuh:18:struct BootstrapParams {
lib/jq/l2/ctrl/bootstrap.cuh:107:struct Bootstrap {
lib/jq/l2/ctrl/bootstrap.cuh:119:  __device__ Lease create(unsigned id) const {
lib/jq/l2/ctrl/bootstrap.cuh:328:  __device__ Lease describe(unsigned id) const {
lib/jq/l2/ctrl/controller.cuh:36:template <unsigned Workers> struct Controller {
lib/jq/l2/ctrl/dispatch.cuh:229:  __device__ __forceinline__ Selection select(unsigned mask, unsigned scan, W &weights, A &act,
lib/jq/l2/ctrl/expert.cuh:75:  __device__ __forceinline__ Selection select(unsigned mask) {
lib/jq/l2/ctrl/worker.cuh:51:  __device__ __forceinline__ Selection select(unsigned mask, unsigned scan, Eligible eligible) {
exit 0
```

Bootstrap builds identical integer prefixes. Controller operates on device progress. Expert and dispatch bind frame-specific eligibility to the queue selector in worker.cuh. The Python checker consumes completed logs.

### 8. Removal audit

```text
git grep -nE 'RoleKind|QueueKind|Warp_Action|ActionAttr|RoleLoops|WarpRoles|jq-warp-roles|ChooseSchedule|jq-choose-schedule|PlanLines|plan_lines|waterfill|commands\.cuh|ring\.cuh|state_transfer|jq_moe_b|static_program|jq_warp\.(role|ring|queue|line)|\bclaim|\bbucket' -- . ':!reports' ':!docs/plan'
bench/README.md:12:The specification supplies the default mode and buckets. Use `--mode external` with
bench/README.md:14:Limit the measurement with `--buckets 1,64,256`. Repeat `--set KEY=VALUE` to override
bench/README.md:39:  "buckets": [1, 16, 64],
bench/calibrate/jqcalibrate/production.py:210:                            end=max(spec.buckets),
bench/compare/run.py:324:                            buckets=len(ranked),
bench/compare/tune.py:46:    for b in sorted(spec["buckets"] + [3, 24, 200, 700]):
bench/compare/worker.py:47:        b = jq.bucket_for(b, jq.MoESpec.from_json(Path(job["spec"])).buckets)
bench/compare/worker.py:60:        stride = max(manifest["buckets"]) * manifest["layer"]["experts"] * 4
bench/compare/worker.py:66:        # M4 exposes the split count in each generated bucket namespace.
bench/compare/worker.py:70:            raise ValueError(f"M4 kernel lacks bucket {b}")
bench/compare/worker.py:74:            raise ValueError(f"M4 kernel lacks Splits for bucket {b}")
bench/jqbench/ablate.py:72:    buckets = grid.get("buckets", list(spec.buckets))
bench/jqbench/ablate.py:74:        spec = replace(spec, buckets=tuple(buckets))
bench/jqbench/ablate.py:80:                result = latency.measure(spec, mode, buckets, dist, {}, bw, schedule=overrides)
bench/jqbench/ablate.py:83:                for b in buckets:
bench/jqbench/ablate.py:84:                    yield dict(config, bucket=b, status="invalid", error=str(exc))
bench/jqbench/ablate.py:88:                    b = row["bucket"]
bench/jqbench/ablate.py:125:            label = f"| {point['case']} | {point['routing']} | {point['bucket']} |"
bench/jqbench/latency.py:19:def _case(engine, spec, bucket, dist, bandwidth_bps, trace):
bench/jqbench/latency.py:20:    x, valid = engines.inputs(spec, bucket)
bench/jqbench/latency.py:28:            ids = routing.make_ids(dist, bucket, spec.num_experts, k, layer).cuda()
bench/jqbench/latency.py:42:        "bucket": bucket,
bench/jqbench/latency.py:43:        "valid": bucket,
bench/jqbench/latency.py:58:    buckets: list[int],
bench/jqbench/latency.py:89:    for bucket in buckets:
bench/jqbench/latency.py:94:                layers, row = _case(engine, spec, bucket, dist, bandwidth_bps, trace)
bench/jqbench/latency.py:98:                raise ValueError(f"unstable layer count for bucket {bucket}: {seen}")
bench/jqbench/latency.py:101:        config["layers"][str(bucket)] = layers
bench/jqbench/latency.py:121:    parser.add_argument("--buckets")
bench/jqbench/latency.py:132:    buckets = list(map(int, args.buckets.split(","))) if args.buckets else list(spec.buckets)
bench/jqbench/latency.py:154:        measure(spec, mode, buckets, dist, overrides, bw, args.trace, fused)
bench/jqbench/sweep.py:28:            run = latency.measure(spec, grid["mode"], grid["buckets"], dist, overrides, bw)
bench/jqbench/sweep.py:30:                bucket = row["bucket"]
bench/jqbench/sweep.py:31:                layers = run["config"]["layers"][str(bucket)]
bench/jqbench/sweep.py:33:                cases.setdefault((dist, bucket), {})[name] = row["latency_us"]["median"]
bench/jqbench/sweep.py:37:    for (dist, bucket), times in cases.items():
bench/jqbench/sweep.py:39:        best.append(dict(routing=dist, bucket=bucket, config=winner, median_us=times[winner]))
compiler/include/jq/Dialect/Tile/Tile.td:12:                       JqGraph_ModeAttr:$mode, DenseI64ArrayAttr:$buckets);
compiler/include/jq/Support/Derived.h:18:  llvm::ArrayRef<int64_t> buckets;
compiler/lib/Dialect/Tile/Tile.cpp:93:    return emitOpError("expected increasing positive buckets ending at Bmax");
compiler/lib/Support/Derived.cpp:20:  if (buckets.empty())
compiler/lib/Support/Derived.cpp:21:    return llvm::createStringError("jq.buckets is empty");
compiler/lib/Transforms/GraphToTile.cpp:50:                        num(schema::Bmax, shape.buckets.back())});
compiler/lib/Transforms/GraphToTile.cpp:58:                                        named("buckets", b.getDenseI64ArrayAttr(shape.buckets))},
compiler/lib/Transforms/GraphToTile.cpp:195:    auto buckets = module->getAttrOfType<DenseI64ArrayAttr>("jq.buckets");
compiler/lib/Transforms/GraphToTile.cpp:196:    if (!buckets || buckets.empty() || buckets[0] < 1 ||
compiler/lib/Transforms/GraphToTile.cpp:197:        std::adjacent_find(buckets.asArrayRef().begin(), buckets.asArrayRef().end(),
compiler/lib/Transforms/GraphToTile.cpp:198:                           std::greater_equal<>()) != buckets.asArrayRef().end())
compiler/lib/Transforms/GraphToTile.cpp:199:      return llvm::createStringError("jq.buckets must be positive and strictly increasing");
compiler/lib/Transforms/GraphToTile.cpp:213:          x.getElementType(), buckets.asArrayRef()};
docs/design.md:342:  - Where: §§7.2–7.4, lib/jq/l1/commands.cuh
docs/design.md:350:  - Where: §§7.4 and 7.6, lib/jq/l1/ring.cuh and counters.cuh
docs/design.md:406:  - Where: §8.1, lib/jq/l2/ctrl/plan_lines.cuh
docs/design.md:409:  - Evidence: test_plan_lines compares every rank with a host partition on both group sizes, two expert counts, five token counts and four distributions. ptxas reports zero stack bytes for this kernel. For 1024 tokens at top-8 the pair vector takes 32768 bytes.
docs/design.md:463:  - Options: One universal kernel or a separate configuration and function per bucket. Two or three compute groups.
docs/design.md:464:  - Choice: Specialize per bucket in M3. Use two compute groups by default and dedicate the fourth producer warp to selection. Keep the requested three-group choice for unpaired configurations.
docs/design.md:466:  - Impact: M4 can reuse per-bucket function selection. M5 must replace the policy thresholds.
docs/design.md:495:  - Options: Force split-K or bound scalar dots to the smallest buckets
docs/design.md:520:  - Choice: Use one by default. Accept a scalar or one value per bucket.
docs/design.md:528:  - Choice: Pair at a bucket width of at least 128. Require a legal paired menu on every contraction.
docs/design.md:537:  - Evidence: test_plan_lines checks actual intervals. The compiler rejects capacity beyond the fill index range.
docs/design.md:543:  - Options: Separate per-role arrays or rank offsets into a command stream. Per-bucket workspace or common high-water layout.
docs/design.md:544:  - Choice: Index an immutable table with grid plus one rank offsets. Store select owners separately. Allocate counters at offset zero and size the shared workspace for the largest bucket and largest split count.
docs/design.md:545:  - Evidence: sched/objects.mlir checks table bounds, shared counts, split tails and workspace ranges. Common offsets prevent stale counters after a bucket change.
docs/design.md:550:  - Where: §§7.7 and 8.2, ObjectEmitter.cpp and RoleLoops.h
docs/design.md:561:  - Evidence: test_tma_page checks both single and double boxes. Per-bucket state counts need not agree.
docs/design.md:566:  - Where: §7.7, RoleLoops.h and manifest
docs/design.md:573:- M3-D39 Per-bucket launch ABI
docs/design.md:575:  - Options: One function pointer for all buckets or a lookup table of functions
docs/design.md:576:  - Choice: Resolve one function and its PDL flag per bucket on engine creation. Upload a parallel address table for GEMV and prefetch at set_layer time.
docs/design.md:590:  - Where: §7.7, trace.cuh and RoleLoops.h
docs/design.md:593:  - Evidence: test_trace failed on the first integrated run with a wait exceeding the measured interval. It passes with unchanged assertions after moving the start. This limits compilations to 256 bucket entries.
docs/design.md:608:  - Choice: Run all cases at every commit. Reuse the benchmark distribution generator in tests, add missing whole blocks, repeated byte comparisons, dynamic non-bucket sizes and an empty package calibration search.
docs/design.md:614:  - Where: §§7.7 and 15.2, trace.cuh, RoleLoops.h, ObjectEmitter.cpp and trace.py
docs/design.md:624:  - Choice: Reject missing config, mismatched block size or bucket, malformed spans, overlaps and counter arrays outside the workspace allocation. Check offsets by division to avoid integer overflow.
docs/design.md:632:  - Choice: Rebuild 422210a separately and run the same jqbench latency cases. Add a separate single-call trace for each M3 bucket and routing, and use 30 calls per B=1 case to measure the producer lead on matching coordinates.
docs/design.md:646:  - Where: §15.2 E3, bench/probe/p6_signal.cu and e3_calibration/claims.py
docs/design.md:649:  - Evidence: The original M3 claim median differed by more than 10 percent from M2 P6. A sweep within a single allocation can bound address sensitivity. Historical physical addresses are unavailable.
docs/design.md:672:  - Where: §§9.2–9.3, lib/jq/l1/state_transfer.cuh and docs/plan/todo_v3.md
docs/design.md:675:  - Evidence: test_state_transfer repeated bit comparisons across all three scopes. No config requests other register allocations within a kernel.
docs/design.md:680:  - Where: §§9.2 and 11, plan_lines.cuh and partial.cuh
docs/design.md:683:  - Evidence: test_plan_lines compares page coverage on all distributions. test_partial uses a cancellation case that distinguishes the order. The scratch test initially misaligned its float4 slot and passed after 16-byte alignment.
docs/design.md:715:  - Evidence: M2 K11 includes 8 KiB. Forced trace and test_state_transfer distinguish the scopes. No optimality claim.
docs/design.md:723:  - Evidence: test_partial, test_plan_lines and forced trace on Qwen3. Sharing a ring across workers with unequal page intervals would release unconsumed slots.
docs/design.md:728:  - Where: §§9.2 and 10.2, plan_lines.cuh and partial.cuh
docs/design.md:731:  - Evidence: test_plan_lines reconstructs the compressed temporal order and inactive assignment. Static owners can be in cyclic order relative to consumers. A blocking send before regular commands could deadlock.
docs/design.md:736:  - Where: §10.1, policy.yaml and PlanLines
docs/design.md:737:  - Options: Spatial or temporal reuse per bucket.
docs/design.md:738:  - Choice: Default to spatial to preserve the original ordering. Accept one entry per bucket as well. Within paired activation groups, temporal order traverses token blocks within a row pair. Weight fills use evict_last for reused experts and the prefetched first row, otherwise evict_first.
docs/design.md:739:  - Evidence: test_plan_lines checks the temporal page order. M2 K17 measured L2 hints on weight streams. No measurement establishes a preferred activation hint, so activation gathers retain their default.
docs/design.md:744:  - Where: §10.2, policy.yaml and RoleLoops.h
docs/design.md:755:  - Evidence: Forced skew execution and test_plan_lines. Shared memory accounts for all slots including inactive assignments.
docs/design.md:770:  - Choice: Use five configurations for both synthetic internal distributions and the five external Qwen3 distributions. Include both large buckets. Require explicit move and DROP trace evidence at B=1. Check order and repeatability on every case. Keep the complete suite in check.sh.
docs/design.md:776:  - Where: §9.2 and §10.2, plan_lines.cuh, partial.cuh and RoleLoops.h
docs/design.md:779:  - Evidence: test_plan_lines compares seed recipients to observed owners. Scratch trace and reference checks passed for skewed Qwen3 with temporal order, ring prefixes and simultaneous cuts at valid counts 1, 7, 64 and 1000.
docs/design.md:787:  - Evidence: The all-same distribution guarantees repeated pages in both large buckets. Measurement-only scripts avoid checking product outputs.
docs/design.md:803:  - Evidence: M4 E1, results/e1_activation.json. The two-run means of graph medians, default/hinted microseconds at B=1,64,1024, were 56.15/55.64, 1177.19/1224.18, 2737.76/2770.51. The paired order controls some timing drift. This run uses two layers and three buckets.
docs/design.md:804:  - Impact: M5 may revisit per-bucket hints. Weight cache policy is independent.
docs/design.md:837:  - Evidence: The old trace format lacks separate activation and weight counters. M1.5 covers buckets through 256. No measurement yet.
docs/design.md:838:  - Impact: M5 can reuse the common graph boundary. Historical comparisons stop at the last supported bucket.
docs/design.md:842:  - Where: §3 and §18.1 WP3, RoleLoops.h and mma_step.cuh
docs/design.md:858:  - Where: §4.1, lib/jq/l2/mem/gather_rows.cuh and RoleLoops.h
docs/design.md:876:  - Choice: Create one bank per hidden matrix shared across all layers and buckets. Index by live rows. A partial transfer explicitly clears the suffix, with all lanes contributing to the full barrier. Keep hardware out-of-bounds fill at the matrix boundary.
docs/design.md:882:  - Where: §§4.4–4.5, plan_lines.cuh and RoleLoops.h
docs/design.md:922:  - Where: §4.2, RoleLoops.h and ObjectLowering.cpp
docs/design.md:930:  - Where: §6, plan_lines.cuh and RoleLoops.h
docs/design.md:933:  - Evidence: test_plan_lines checks stable CSR for four distributions. The second activation warp can also be a planner. One full extra ID array would double the largest CSR allocation. E2 and E3 measure planning time. The two-warp alternative was not benchmarked.
docs/design.md:938:  - Where: §6, commands.cuh and plan_lines.cuh
docs/design.md:946:  - Where: §7.1–7.2, Geometry.h and plan_lines.cuh
docs/design.md:986:  - Where: §8, plan_lines.cuh and partial.cuh
docs/design.md:996:  - Choice: First move selection into jq-choose-schedule. Preserve the existing per-config projection to keep emitted bytes comparable. Carry register allocations and layout parameters with each bucket.
docs/design.md:997:  - Evidence: WarpRoles previously recomputed register allocations and WarpToSched consulted the original prefix policy across buckets. The four-spec migration check covers both consumers.
docs/design.md:1013:  - Evidence: Both registry entries accept only a 128-byte panel. The layer has one combine op but schedules can request distinct combine sizes per bucket.
docs/design.md:1014:  - Impact: M5 sets combine.tokens and per-bucket registers directly. Panel alignment is a physical constraint.
docs/design.md:1020:  - Choice: Keep one byte tensor per engine. Use an ordered copy of the encoded bucket slice on the current stream. Reserve global partial storage for all runtime thresholds.
docs/design.md:1029:  - Evidence: The zero-spill gate exposed repeated boundary calculation in PlanLines and Partial. The B=256 handler also retained seed exchange code with a zero prefix. Both paths use the same worker endpoints.
docs/design.md:1132:ahead of this command. Static work cannot wait for a claim (I4).
docs/design.md:1133:Once static work drains, the least unissued ticket can be claimed.
docs/design.md:1157:  - Options: Recycle entries or use a statically bounded claim area
docs/design.md:1159:  - Evidence: Any stream can own the entire domain under explicit initial loads. Removing whole experts from the static domain frees at least one slot per claimed row. Lookahead changes publication time only.
docs/design.md:1160:  - Impact: M5 selects phi and lookahead. Initial claim legality uses unpaired streaming rows without ring seeds to preserve single-writer handoff.
docs/design.md:1164:The claim pool contains complete rows. Its W2 suffix starts at or before
docs/design.md:1176:wait command. Even if one worker claims every pooled row, its complete
docs/design.md:1189:  - Options: Infer command size from the bucket or record the issued command
docs/design.md:1191:  - Evidence: Cut fragments can have different lengths in one bucket. A separate finish interval makes the fixed and finish contributions observable on complete rows.
docs/design.md:1222:  - Choice: Retain per-bucket nanosecond estimates in derived, including the four planner cases. Encode the runtime table from the selected case with an integer scale that leaves room for rounding. Equal pages uses normalized prices. Cost mode uses measured estimates unless an explicit table overrides them.
docs/design.md:1238:  - Choice: Run natural input with internal routing and use the external entry for controlled distributions. Use the same compiled claims configuration for every runtime variation. Compare identical routes to the first uncut result. Use the seven nonzero linear forms on three bits for a pairwise array of eight compile and runtime configurations.
docs/design.md:1239:  - Evidence: Device snapshots include commands, fills and pool membership. Runtime updates preserve the compiled bucket geometry.
docs/design.md:1287:  - Evidence: M4.5 E3 shows that pairing helps on large W1 batches and that forcing resident mode has a cost. The planner requires independent workers for claims.
docs/design.md:1327:  - Evidence: The old sender waited on a larger page key. test_partial exercises two preceding fragments and test_state_transfer exercises all three scopes. See the single-writer proof in docs/design.md.
docs/design.md:1339:- M4.6-D36 Model the publication of claimed work
docs/design.md:1341:  - Options: Model completed rows only or introduce a ticket node before each claimed row
docs/design.md:1343:  - Evidence: RoleLoops.h issues the first ticket after static work, then conditionally publishes the next fill before the current event wait. test_plan_matrix exercises both lookahead settings.
docs/design.md:1355:- M4.6-D38 Read per-bucket router splits for M4
docs/design.md:1358:  - Choice: Read Splits from the exact M4 kernel.cu bucket namespace and fail if absent.
docs/design.md:1359:  - Evidence: ObjectEmitter emits Splits per bucket. The installed M4 artifact reports one at B=1,2,4 and 32 at B=8 and above. All eleven powers of two passed the router and output checks.
docs/design.md:1507:  - Evidence: Starting with the b192a7c worker and adding the WP8 switching protocol, the thread-only declaration gave C7508 and no transition instructions. The explicit count retained both allocation and both deallocation sites in cuobjdump. The original seven-variant trial had 52 bytes of spill stores and 320 bytes of loads. Restricting the menu to single-state widths through 32 and two-state widths through 16 removed both in the synthetic internal trial. Reproduce by compiling tests/lit/Inputs/internal.mlir with the four-SM lit fixture, changing the two width fields in policy and inspecting nvcc -Xptxas=-v and cuobjdump -sass on the generated kernel. This is a resource decision, with no latency claim.
docs/schedule.md:145:| claims fractions and lookahead | one unassigned fraction, controller horizon and inboxes |
python/jacquard/driver.py:81:    buckets: Sequence[int] | None = None,
python/jacquard/driver.py:91:        if buckets is None:
python/jacquard/driver.py:92:            raise SpecError("compile ExportedProgram requires explicit token buckets")
python/jacquard/driver.py:95:        if buckets is not None:
python/jacquard/driver.py:96:            raise SpecError("compile takes buckets from the MoESpec for a JqMoEBlock or MoESpec")
python/jacquard/driver.py:99:        buckets = block.spec.buckets
python/jacquard/driver.py:101:    ir = to_graph_ir(program, buckets)
python/jacquard/frontend/export.py:19:    tokens = torch.export.Dim("tokens", min=2, max=max(3, spec.buckets[-1]))
python/jacquard/frontend/hf.py:17:    block: "Qwen3MoeSparseMoeBlock", buckets: Sequence[int] | None = None
python/jacquard/frontend/hf.py:23:    args = {} if buckets is None else {"buckets": tuple(buckets)}
python/jacquard/frontend/importer.py:37:def to_graph_ir(ep: ExportedProgram, buckets: Sequence[int]) -> str:
python/jacquard/frontend/importer.py:138:    bucket_text = ", ".join(str(i) for i in buckets)
python/jacquard/frontend/importer.py:140:        f"module attributes {{jq.buckets = array<i64: {bucket_text}>}} {{",
python/jacquard/spec.py:66:    buckets: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256)
python/jacquard/spec.py:96:        if not self.buckets:
python/jacquard/spec.py:97:            raise SpecError(f"MoESpec.buckets must be nonempty, got {self.buckets!r}")
python/jacquard/spec.py:98:        for bucket in self.buckets:
python/jacquard/spec.py:99:            _positive("buckets entry", bucket)
python/jacquard/spec.py:100:        if any(left >= right for left, right in zip(self.buckets, self.buckets[1:], strict=False)):
python/jacquard/spec.py:101:            raise SpecError(f"MoESpec.buckets must be strictly increasing, got {self.buckets!r}")
python/jacquard/spec.py:125:            if "buckets" in data:
python/jacquard/spec.py:126:                data["buckets"] = tuple(data["buckets"])
specs/deepseek_v2_lite.json:17:  "buckets": [
specs/mixtral_8x7b.json:15:  "buckets": [
specs/olmoe_1b_7b.json:15:  "buckets": [
specs/qwen3_235b_a22b.json:15:  "buckets": [
specs/qwen3_30b_a3b.json:15:  "buckets": [
specs/shared_ext.json:17:  "buckets": [
specs/small_f16.json:15:  "buckets": [
specs/synthetic.json:15:  "buckets": [
tests/e2e/conftest.py:36:    def build(name, skew=False, *, buckets=None, overrides=None, debug=False, trace=False):
tests/e2e/conftest.py:37:        key = (name, skew, buckets, tuple(sorted((overrides or {}).items())), debug, trace)
tests/e2e/conftest.py:43:        if buckets is not None:
tests/e2e/conftest.py:46:            spec = replace(spec, buckets=buckets)
tests/e2e/conftest.py:50:        artifact_key = (name, buckets, key[3], debug, trace)
tests/e2e/conftest.py:55:                options["buckets"] = spec.buckets
tests/e2e/conftest.py:64:            if not (overrides or debug or trace or buckets):
tests/e2e/test_cuda_graph.py:7:        engine, block = build_engine("qwen3", buckets=(64,))
tests/e2e/test_entries.py:18:            "entries": [{"end": 8, "widths": [8]}, {"end": max(spec.buckets), "widths": [16, 32]}]
tests/e2e/test_entries.py:24:                        "end": max(spec.buckets),
tests/e2e/test_entries.py:32:                        "end": max(spec.buckets),
tests/e2e/test_entries.py:51:    assert [k["interval"] for k in artifact.manifest["kernels"]] == [[1, 8], [9, max(spec.buckets)]]
tests/e2e/test_moe_layer.py:83:        "qwen3", True, buckets=(64,), overrides={"capabilities.widths": (8, 16)}
tests/e2e/test_moe_layer.py:93:        buckets=(64,),
tests/lit/Inputs/external.mlir:1:module attributes {jq.buckets = array<i64: 1, 16, 128>} {
tests/lit/Inputs/internal.mlir:1:module attributes {jq.buckets = array<i64: 1, 2, 4, 8, 16, 32, 64, 128, 256>} {
tests/lit/Inputs/small_f16.mlir:1:module attributes {jq.buckets = array<i64: 1, 8, 64>} {
tests/lit/Inputs/synthetic.mlir:1:module attributes {jq.buckets = array<i64: 1, 3, 17, 64, 300>} {
tests/lit/tile/verify.mlir:13:// BUCKET: expected increasing positive buckets
tests/lit/warp/choose_capabilities.mlir:4:// RUN: echo '{"schema":1,"buckets":{}}' > %t.json
tests/lit/warp/choose_capabilities.mlir:15:// OLD: schedule v2 schema: unknown schema value, expected version 2, first unknown field buckets
tests/python/test_frontend.py:24:            buckets=(1,),
tests/python/test_frontend.py:30:    ir = to_graph_ir(export(jq.JqMoEBlock.meta(spec)), spec.buckets)
tests/python/test_frontend.py:40:    assert to_graph_ir(export(jq.JqMoEBlock.meta(spec)), spec.buckets) == expected.read_text()
tests/python/test_spec.py:22:        ({"buckets": ()}, "buckets"),
tests/python/test_spec.py:23:        ({"buckets": (0, 1)}, "buckets"),
tests/python/test_spec.py:24:        ({"buckets": (1, 4, 4)}, "buckets"),
exit 0
```

Public inputs, graph and tile metadata, grid labels, archived decisions and the historical baseline adapter account for the matches below.

All retained matches are covered by these groups.

* `specs/`, `python/jacquard/`, Derived, GraphToTile and Tile keep
  the public input lengths, graph metadata and tile attributes from
  §3. The obsolete trace index count limit was removed. The lit
  inputs, verification cases and frontend tests exercise this metadata.
* `tests/e2e/` varies input bounds and checks actual lengths within
  the same compiled entry. The capability lit cases test entry selection
  and old file rejection.
* `bench/compare/worker.py` inspects a historical engine in its own
  Python process. Other comparison, calibration and jqbench references
  are input lengths, grid arguments and output column labels. The bench
  README documents the same grid.
* `docs/design.md` retains earlier decisions verbatim under the
  supersession table. The migration table in `docs/schedule.md`
  identifies the former ticket parameter. Neither installs a handler.

### 9. Schedule

```text
git grep -n 'def test_schedule_fields' -- tests/python
tests/python/test_schedule.py:7:def test_schedule_fields():
exit 0
```

The test compares the complete path list with the driver schema. See the [E6 field table](experiments/E6/results.md).

### 10. Decision crosswalk

| Prompt 4 | M5 decisions |
|---|---|
| §3 attributes and regions | D02 |
| §4.1 free slots, §4.2 ready descriptors | D03, D04 |
| §4.4 ownership, §4.6 reset | D05, D06 |
| §5.1 group reuse | D29 |
| §6.4 bootstrap participation | D07 |
| §7.1 opening and controller division | D19, D22 |
| §8.1 permutation | D16 |
| §9.1 probe and §9.2 layout | D01, D17 |
| §10.1 candidate search and §12.1 aggregate forecast | D21, D24, D25 |
| §14.3 delay | D20 |
| Unmarked arithmetic, layout, diagnostics, experiments and audit choices | D08–D15, D18, D23, D26–D28, D30 |

### 11. Deviations

See Deviations for scope, measurements and remaining limitations.

### 12. Reproduction

The experiment commands and data paths appear in Experiments. Every comparison joins records by workload, distribution and actual token count. The analysis rejects incomplete grids and dirty collection stamps.

### 13. Scope

```text
git grep -inE 'expert.parallel|all.to.all|\bEP\b|nccl' -- lib/jq compiler runtime python
python/jacquard/frontend/importer.py:37:def to_graph_ir(ep: ExportedProgram, buckets: Sequence[int]) -> str:
python/jacquard/frontend/importer.py:39:    signature = {item.arg.name: item for item in ep.graph_signature.input_specs}
python/jacquard/frontend/importer.py:58:    for node in ep.graph.nodes:
exit 0
```

The three lowercase ep matches name a PyTorch ExportedProgram. No EP implementation was found. Bootstrap::create is the common entry for shared work and routed leases. Its routed helper reads the selected expert count.

### 14. Plans

```text
cmp docs/plan/technical_plan_v4.md ../Jacquard_technical_design_v4.md && cmp docs/plan/todo_v4.md ../Jacquard_TODO_v4.md && git diff --exit-code 0df8dd6 -- docs/plan/*v3.md
exit 0
```

Both supplied files compare equal. The v3 documents are unchanged.

### 15. Coverage of the task

Progress lists all 23 checklist rows. Acceptance records each target with evidence.

## Commits

| Package | Commit | scripts/check.sh |
|---|---|---|
| WP1 | [docs] introduce the v4 design and M5 execution contract | a05ee56 passed in 1646 s |
| WP2a | [bench] verify persistent warpgroup register transitions | 1818e41 passed in 1673 s |
| WP3 | [compiler] verify typed work and lease dependencies in warp IR | 45a3077 passed in 1598 s |
| WP4 | [lib] add shared page pools, ready work and lease ownership | 3794277 passed in 1564 s |
| WP5 | [lib] publish token lists and derive leases from route counts | a5fe4bf passed in 1593 s |
| WP2b | [reports] archive the clean reference and register probe results | f3f082d passed in 1594 s |
| WP6a | [lib] select typed work and retire shared operand pages | 4c31798 passed in 1697 s |
| WP6b | [lib] expand lease intervals into bounded local work | 8b3b89b passed in 1548 s |
| WP6c | [lib] run routed projections with the lease dispatcher | 6a5b3f4 passed in 1613 s |
| WP6d | [compiler] choose and validate a single capability set | 0a7b604 passed in 1680 s |
| WP6e | [compiler] lower worker capabilities to one persistent entry | dbb82be passed in 321 s |
| WP7 | [lib] dispatch activation strategies by expert count | b192a7c passed in 538 s |
| WP8 | [lib] switch register budgets at drained lease boundaries | f8dfd83 passed in 907 s |
| WP9 | [lib] migrate unissued leases from a cooperative controller | 0edc662 passed in 1869 s |
| WP10 | [compiler] partition capability entries and validate schedule v2 | 5cad2f0 passed in 1990 s |
| WP11a | [bench] calibrate worker execution and control primitives | d4f3f7a passed in 1960 s |
| WP11b | [compiler] price capabilities from measured work and routing demand | c7806ff passed in 1615 s |
| WP12 | [docs] document worker progress and remove obsolete role metadata | a9c9935 passed in 1560 s |
| WP13 | [tests] exercise controller invariance and graph rollover | dc7dd69 passed in 2667 s |
| WP14 | [reports] measure M5 scheduling and audit the worker runtime | Gate result and elapsed time in this commit body |
