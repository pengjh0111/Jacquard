# M5 runtime warp scheduling and control

## Summary

Work in progress on single-GPU BF16 execution. The reference revision is
0df8dd6. This report tracks [the v4 plan](../../docs/plan/technical_plan_v4.md)
and [its implementation checklist](../../docs/plan/todo_v4.md). The existing
M4.6 measurements describe the reference only.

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
| M5.21 | Remove displaced mechanisms | WP6, WP12 | Execution cutover WP6e, final audit pending |
| M5.22 | Correctness and robustness | WP13 | Pending |
| M5.23 | Measurements and acceptance | WP14 | Pending |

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

- M5-D04 Sort ready descriptors by global key
  - Where: Prompt 4 §4.2, lib/jq/l1/ready.cuh.
  - Options: 16 or 32 bytes, fixed capacity or a template size.
  - Choice: Store 32 bytes including the key, event target and lease coordinates. Use a capacity template for each queue, with a separate runtime scan bound. A busy queue yields immediately. Only a warp leader attempts a lock.
  - Evidence: test_ready concurrently publishes and removes twelve descriptors, then checks that a blocked head stays in place and that the scan bound is respected.
  - Impact: M6 can introduce another queue for new item kinds. M7 variants can share the descriptor via the variant index.

- M5-D05 Give one writer each inbox and serialize ownership by CAS
  - Where: Prompt 4 §§4.3–4.5, lib/jq/l1/leases.cuh, lease_table.cuh and progress.cuh.
  - Options: Pack the generation with the owner and state or publish an auxiliary word. Use one writer per destination or coordinate multiple writers.
  - Choice: Use the upper 32 bits for generation, two state bits and 30 owner bits. Compare against the bootstrap grant or unassigned state on a generation mismatch. Use a single publisher per destination and release/acquire head and tail. Treat telemetry as advisory.
  - Evidence: test_lease_table races issue against migration and checks old-generation grants. test_leases checks physical wrap, full refusal and key insertion. test_progress checks relaxed snapshots.
  - Impact: M6 must preserve one inbox publisher for each destination. M7 changes prices without changing ownership.

- M5-D06 Reset counters on final departure and clear lease words on wrap
  - Where: Prompt 4 §§4.4, 4.6 and 4.7, lib/jq/l1/counters.cuh and lib/jq/l2/xform/partial.cuh.
  - Options: Generation-tag each event or let the final observer reset events.
  - Choice: Reset the counter range in the last departing CTA. Advance the generation there, skip zero and invalidate all lease words at wrap, including unused words. Stripe partials by lane and add in part order with round-to-nearest FP32 additions. Broadcast the final-arrival decision within the participating group.
  - Evidence: test_lease_table captures a kernel and replays it 1,000 times across wrap. test_last_arrival permutes eight parts with cancellation and checks all lanes.
  - Impact: M6 will extend the departure condition. M7 can reuse FP32 merge when low-bit terms accumulate in FP32.


- M5-D07 Replicate bootstrap across all participating warps
  - Where: Prompt 4 §6.4, lib/jq/l2/ctrl/bootstrap.cuh.
  - Options: One group or all warps for the count prefix. Materialize leases or derive them by index.
  - Choice: All warps cooperate on the same inclusive prefixes. Inactive experts have empty intervals. One thread per worker contributes its static load. Remove workers above the current mean until the active set stops changing. A worker uses its two boundaries to enumerate only local leases. The controller reads the same index space, including the unassigned suffix. IDs in increasing order define the routed keys.
  - Evidence: test_bootstrap compares the complete device-produced records across three CTAs and checks exact coverage, part order, bounds and per-worker cost, including empty experts and empty work. No host partitioner is involved.
  - Impact: M6 can supply counts from another source to the same function. M7 can change variant prices while preserving integer prefixes.

- M5-D08 Keep the arithmetic of a routed token independent of arrival order
  - Where: Prompt 4 §§6.2, 6.4 and 14.4, token lists and BlockCuts. The layout and the treatment of short targets are implementation choices.
  - Options: Densely pack lists after selection or preallocate one range per expert. Carry the cost remainder between token blocks or restart it at each block.
  - Choice: Use expert-major ranges with a fixed stride for flat pair IDs and a compact count prefix for intermediate activations. Repeat one cut pattern for every block of an expert, including a short final block. For targets below one row, start the cost interval anew at the row and enumerate only strict interior cuts. A fixed term belongs to the last page. The snap comparison uses integer Q16 cost.
  - Evidence: test_select_lists checks both sources as multisets. test_bootstrap checks the numbering of the portions contributing to every cut row, including targets below the page price.
  - Impact: M6 must size the ranges for its maximum arrivals. M7 may change integer prices without introducing arrival-order-dependent grouping.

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

## Deviations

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
first-page latency target remain unconfirmed. The number of workers
must fit the CTA. Static placement and prefetch have device interfaces,
with their actual launch and ordering deferred to WP6.

Prompt 4 §16 stages the replacement of the existing execution path in
WP6. Rules 13 and 15 are the target contract for that replacement.
The M4.6 reference still contains fixed roles and per-size schedules.

## Test results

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

| Experiment | Setup | Results | Observations |
|---|---|---|---|
| E1 | Five workloads, four routes and 15 valid lengths | Pending | [M4.6 reference](experiments/E1/reference.csv) |
| E2 | A0–A4, F1, F4 and leave-one-out | Pending | [A0](experiments/E2/A0.csv). A1 also changes the execution layer |
| E3 | Bootstrap, selection, migration, register and page costs | Pending | [Register probe](experiments/E3/reconf.md) |
| E4 | W1 SM timelines and loss breakdown | Pending | Counter access unconfirmed |
| E5 | Whole-layer, per-SM and item forecasts | Pending | Requires WP11 calibration |
| E6 | Determinism, progress, trace and log overhead | Pending | Width-only comparison unconfirmed |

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
whole-layer accuracy. E5 on the final code must test that separately.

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
drain separately when deciding to reconfigure. Production resource
use remains unconfirmed.

## Acceptance

| Prompt 4 §17.2 | Status |
|---|---|
| W1 matched latency, small inputs and geometric mean | Unmeasured |
| W2–W5 geometric means | Unmeasured |
| Weight streaming ratios | Unmeasured |
| First weight issue and bootstrap | Unmeasured |
| Tail fraction | Unmeasured |
| Correctness, migration and progress | Pending |
| Removal audit | Pending |
| Schema and value coverage | Pending |
| P1–P6 and determinism | Pending |
| E1–E6 and ablation attribution | Pending |
| Publication and self-check | Pending |

## Self-check

1. `cmp AGENTS.md CLAUDE.md` checks the complete rule sets, including
   the schedule contract and the prohibition on fixed warp roles.
2. Items 2–13 and 15 await their corresponding work packages.
14. `cmp ../Jacquard_technical_design_v4.md docs/plan/technical_plan_v4.md`
    and `cmp ../Jacquard_TODO_v4.md docs/plan/todo_v4.md` compare the inputs.
    `git diff --exit-code 0df8dd6 -- docs/plan/*v3.md` checks the prior plan.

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
| WP11b | [compiler] price capabilities from measured work and routing demand | See commit body |
