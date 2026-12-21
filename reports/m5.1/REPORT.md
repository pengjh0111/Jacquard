# M5.1 data movement and work distribution

## Summary

M5.1 issues dependency-ready leases on two price axes, then reuses
a complete window for each fragment. The executable menu includes
token-major MMA, shared operands, self supply and delegation. The
compiler probes handlers and prices layouts using isolated measurements.
The [remediation plan](../../docs/plan/m5.1_plan.md) and
[design](../../docs/design.md) describe the intended and implemented paths.

On H800, the default schedule matched or beat the fastest admitted
external graph at **0 of 300 points**. Its geometric mean
speedup was **0.1880×** against that pointwise baseline and
**7.068×** against the isolated M5 reference.
[Every comparison](experiments/E1/latency.csv) includes the winning
method and version. [Slower cases](experiments/E4/slower.csv) include
the estimated sources of the gap and the next test for each point.

For W1 natural at one token, 131 of 131 workers owned work in
both projections. The ready-to-logits interval was
11.744 µs. Counts to first page still took
44.736 µs. Across W1 and W5 the three-group
layout beat the automatic two-group choice by 1.5055× and 1.4005×
respectively. The model ranks these two layouts incorrectly. The [ablation](experiments/E2/results.md) changes the
compiled menu too, so it cannot isolate concurrency on its own.

The [clean gate](check.log) passed at 2115e37. All 10 default
entries had zero stack and spills. The [field audit](experiments/E6/results.md)
records 56 paths. [Exceptions](#final-exceptions) include bounded
search, explicit pairing, a fairness assumption for repeated migration
and unavailable hardware counters.

### Pipeline at the starting revision

1. The Python compile driver imports the graph, queries the device and
   passes the target, registry, policy and calibration to jq-compile.
   Graph normalization and layout establish routing, gate/up interleaving
   and tensor bindings. Tile lowering materializes the contractions,
   dependencies, activation strategies and legal MMA shapes.
2. ChooseCapabilities prices that menu. TileToWarp binds work types,
   modes, pools and lease lines. WarpWorkers binds the handlers.
   WarpToSched allocates events, tensor buffers and launch metadata.
   The emitter instantiates jq-lib, exports the schedule and runtime
   tables, and the driver builds and inspects the cubin.
3. Engine checks cooperative residency, binds tensor maps and launches
   a persistent CTA per SM. Opening distributes route and select through
   local queues. All CTAs acquire the expert counts. Bootstrap orders
   both projections on a single cost axis. The controller can transfer
   unissued work by CAS.
4. Dispatch expands bounded frames. Each page needs separate weight and
   activation tickets. A chain can reenter selection between MMA steps.
   Down projection readiness is checked after issue. Last arrivals merge
   FP32 partials, publish hidden rows and combine weighted outputs.
5. The existing price fit uses production chain intervals that include
   stalls. The new measurements must separate isolated service, ordinary
   graph latency, trace and lease diagnostics. The comparison protocol is
   in [benchmarking.md](../../docs/benchmarking.md).

## Progress

| Package | Scope | Status |
|---|---|---|
| WP1 | Archive, executor rule and tracking | Included in this revision |
| WP2 | Isolated reference and route attribution | Measured on c24225e, D01 |
| WP3 | Fragment primitives and numerical tests | CUDA tests passed, D02–D04 |
| WP4 | E0 and assembler probe | Isolated sweep recorded, D05 and D08–D16, [production menu](results/menu.md) in D32 |
| WP5 | Opening and phase bootstrap | Static opening and timestamps integrated, phase lines live, D06–D07, D21 and D24. [E3](experiments/E3/results.md) |
| WP6 | Worker cutover | Per-phase ready issue integrated, D17–D22, D24 and D26. Both supply paths integrated |
| WP7 | Modes, families and activation | Shared context, all-MMA and mixed modes, D25 and D29. Token-major production path, D30. Both forms of pairing executable, D31. Uniform-cap token menu competes with the mixed menu, D37. Pair selection by explicit schedule |
| WP8 | Parallel controller | Price suffixes, repeated migration and receipt history integrated, D27–D28 and D39. Eager and graph stress logs checked by D41 |
| WP9 | Chooser and schedule v3 | Handler probes and legality integrated, D32. Schedule v3, per-projection page sizes, variable slots, D33. Sparse layout search and policy cleanup, D34. Weighted phase search integrated, D36–D38 |
| WP10 | Isolated calibration and cost model | Schema 5 and phase predictions integrated, D35–D38. [Prediction errors](experiments/E5/results.md) |
| WP11 | Removal and design audit | Audited headers, queue order and progress argument, D40 |
| WP12 | Coverage and clean verification | Stress ledger and debug state, D41. [Clean gate](check.log) passed |
| WP13 | Final campaign and audit | [E1–E6](#experiments), [acceptance](#acceptance) and [self-check](#self-check). See D42 and D43 |

### Prompt 5 issue ledger

| # | M5 issue | Implementation area | Required evidence | Status |
|---|---|---|---|---|
| 1 | Page overhead | lib/jq/l2/mma/fragment.cuh | [E0](experiments/E0/results.md), [E3](experiments/E3/service.csv), [E1](experiments/E1/results.md) | Fragment windows and both suppliers integrated. Remaining boundary costs are substantial |
| 2 | Disjoint phase owners | ctrl/bootstrap.cuh and issue.cuh | [E4](experiments/E4/workers.csv) | Independent phase intervals, hidden readiness at issue and optional L2 prefetch. Coverage varies with available work |
| 3 | Width and weight reuse | ctrl/expert.cuh and ChooseCapabilities | [Menu](results/menu.md), [E1](experiments/E1/latency.csv), [E4](experiments/E4/results.md) | Partial. Token-major 128 and row-first key order in use. Both sharing forms require overrides. Traffic unconfirmed |
| 4 | Serial packing | ctrl/expert.cuh packSelected and mem/pack_rows.cuh | [E0](experiments/E0/results.md), [E2](experiments/E2/results.md) | Parallel compact row publication and per-page gather. Default always packs routed rows on this grid |
| 5 | Router and first issue | ctrl/opening.cuh and dispatch.cuh | [Reference](experiments/E3/reference.md), [E3](experiments/E3/opening.csv) | Partial. Static opening and direct preissue. Long bootstrap and packing still delay the first routed fragment |
| 6 | Global polling | ctrl/dispatch.cuh and issue.cuh | [Audit](#8-page-loop), [E3](experiments/E3/results.md) | Timed global completion poll only on empty workers. Dependency reads at grant selection |
| 7 | Serial controller | ctrl/controller.cuh and l1/leases.cuh | [E3](experiments/E3/results.md), [E2](experiments/E2/ablation.csv) | Parallel FP32 forecasts, ordered insertion, repeated movement and capacity checks. Pair transfers serialize |
| 8 | Waiting in prices | CostModel and RuntimeTables | [E5](experiments/E5/results.md) | Isolated services and phase estimates integrated. Layout ranking needs improvement |
| 9 | Few leases | ctrl/bootstrap.cuh | [E3](experiments/E3/opening.csv), [E2](experiments/E2/ablation.csv) | Adaptive target using grid size to retain identical cuts across controller counts |
| 10 | Identical executors | ctrl/modes.cuh and WorkerLoop.h | [E2](experiments/E2/results.md), [caps](results/resources.csv) | Distinct mode shapes exercised. Selected default entries all have a single mode |
| 11 | Fixed masks | ctrl/worker.cuh | [E2 fixed](experiments/E2/ablation.csv) | Fixed collective assignment compared with open masks |
| 12 | Observation cost | common/trace.cuh and Engine.observe | [E6](experiments/E6/overhead.csv) | Optional timestamps and fragment intervals. Logging still perturbs execution |
| 13 | Shared work | ctrl/dispatch.cuh and WorkerLoop.h | [W5](experiments/E3/results.md) | Early static issue measured before counts and internal logits |
| 14 | Stream grid | bench/probe/p15_service.cu | [E0](experiments/E0/results.md), [E1](experiments/E1/stream.csv) | Depth grows to the shared memory limit. Compare effective and cold stream rates with care |
| 15 | Combine bytes | xform/epi_weighted_slot.cuh and route/combine_unit.cuh | [E6](experiments/E6/combine.log), [traffic](experiments/E1/latency.csv) | BF16 slot storage with ordered FP32 addition. Traffic is calculated from dimensions |

## Decisions

- M5.1-D01 Attribute the W1 opening before changing the router
  - Where: Prompt 5 §3.3, c24225e Opening::stage and RouterMma::run.
  - Options: Queue and publication costs, or a long K traversal in the selected handler. Compare the two forms and change only the split count within each form.
  - Choice: Treat the unsplit MMA handler as the dominant source at one token. Measure form and split count together in the new prologue grid. Retain the arithmetic oracle and ascending split reduction.
  - Evidence: reports/m5.1/experiments/E3/reference.md and reference.json, clean c24225e. With the same 12 jobs per CTA, the median logits marker relative to input readiness was 57.056 µs for default MMA, 14.272 µs for eight MMA splits and 12.640 µs for one GEMV split. The median maximum handler duration fell from 81,183 to 11,833 cycles with eight MMA splits. Only two of the default jobs in the entire grid process live tiles. Each traverses 32 K panels with a group rendezvous per panel. Empty jobs still consume queue operations. These timestamps do not separate individual memory stalls from arithmetic.
  - Impact: M6 can keep the static internal router before any transport. M7 must remeasure the opening if the router input format changes.
  - Commit: [reports] isolate the M5 router critical path on W1

- M5.1-D02 Reserve contiguous storage and account for all readers
  - Where: Prompt 5 §§5.2–5.4, page_pool.cuh and fragment.cuh. Window representation is unmarked.
  - Options: Reserve a count or protect a contiguous run. Reinitialize barriers between users or keep fixed arrival counts.
  - Choice: Protect a contiguous prefix. One mask CAS acquires the whole run. The stride counts units per slot. Each slot keeps its phase across releases. Full counts one weight transaction arrival and 32 activation arrivals. Dense loads count their own transaction bytes. A resident page supplies the missing arrivals at once. Empty counts eight arrivals, two per warp for a single group and one per warp for a pair. The elected supplier refills a retired slot directly.
  - Evidence: test_page_pool races twelve warps and checks cancellation and reservation. test_fragment uses partial initial fills, three page sizes, both sharing directions and both suppliers on the H800. E0 will compare slot sizes and depths.
  - Impact: M6 must acquire transport storage without pinning a partial window. M7 must count the actual transaction bytes of its packed operands.
  - Commit: [lib] pipeline complete fragment windows and combine BF16 slots

- M5.1-D03 Preserve token order freedom for the transposed product
  - Where: Prompt 5 §6.2, token_m.cuh and test_fragment.cu.
  - Options: Sort each expert list or leave atomic append order unconstrained after testing token placement.
  - Choice: Exchange the operand descriptors in the existing MMA step. Pair gate and up columns eight apart within each lane. Keep atomic list order.
  - Evidence: The CUDA test puts the same token at three positions, changes the other rows and compares every FP32 result and BF16 tail to the host. N=128 and 256 matched bitwise for the tested token across permutations and suppliers. Other shapes and arithmetic groupings need separate evidence.
  - Impact: M6 can supply arbitrary list order under the same arithmetic assumptions. M7 must retest formats with shared scaling.
  - Commit: [lib] pipeline complete fragment windows and combine BF16 slots

- M5.1-D04 Keep combination separate from the last matrix step
  - Where: Prompt 5 §5.7, CombineUnit and EpiWeightedSlot.
  - Options: Inline combination into the matrix tail or enqueue a combine item at the last partial arrival.
  - Choice: Keep one combine item per completed output tile. Use the same store for routed and shared rows. Round once at slot publication, load eight BF16 elements together, add choices in order in FP32 and add the shared output last.
  - Evidence: test_combine_unit varies contributor timing, uses nonexact weights and checks the exact rounded answer. test_expert exercises split reductions. The unchanged layer oracle passed all 53 cases in test_moe_layer.py. E4 and E6 will measure the traffic and error.
  - Impact: M6 must preserve choice order across arrivals. M7 can retain the BF16 combination interface after dequantization.
  - Commit: [lib] pipeline complete fragment windows and combine BF16 slots

- M5.1-D05 Isolate assembler diagnostics by recompiling affected batches
  - Where: Prompt 5 §9.2. Diagnostic attribution within a batch is unmarked.
  - Options: Compile one symbol per process, associate diagnostics by order, or bisect suspect batches.
  - Choice: Emit small batches with jq-compile and use the same nvcc invocation as production. Bisect when a disqualifying code occurs. Check each symbol for frame bytes, spills and register use. Do not persist a probe cache during initial collection.
  - Evidence: Some warnings precede the symbol name. test_probe_isolates_diagnostics checks that a warning affects only the offending candidate and frame bytes independently prevent acceptance. emit/probe.mlir checks region generation and rejects a malformed transposed shape.
  - Impact: M6 can rerun the test with a different register context. M7 must probe its own operand types.
  - Commit: [bench] measure fragment service and probe register regions

- M5.1-D06 Keep phase and expert prefixes together
  - Where: Prompt 5 §3.4. The handling of short snapped edge pieces is unmarked.
  - Options: Allocate one thread per phase or scan a pair of phase totals per expert.
  - Choice: Partition experts and workers into contiguous thread ranges. Store paired inclusive costs and counts plus the token end in an E+1 array. Use a separate paired capacity prefix. Number units by row first, then token block. When a short edge would snap to the boundary, decrease the number of equal page pieces until both edges meet the threshold.
  - Evidence: test_phase_line checks three independently computed CTA plans, including W and E greater than the thread count. It verifies complete coverage, price conservation, uniform cuts, zero counts, skew and pool suffixes. Five paired scans and two publication barriers give twelve block barriers independent of E and W.
  - Impact: M6 may change the source of counts. M7 must validate integer price bounds for its own page shapes.
  - Commit: [lib] distribute opening work statically and build phase prefixes

- M5.1-D07 Capture production timestamps in a caller-owned tensor
  - Where: Prompt 5 §§3.2, 3.6 and 11.1. The indexing of GEMV splits is unmarked.
  - Options: Extend the registered inference operators or expose a separate diagnostic method.
  - Choice: Engine.observe uses the same launch with a contiguous int64 CUDA array of nine columns per CTA. The ordinary ABI passes a null pointer. Allocate router panels per participating group for MMA. Assign global warp ranks to vector GEMV and select. MMA uses a global group rank for its collective step.
  - Evidence: test_opening_timestamps replays a graph twice, checks progress of the production clock and compares the result to an ordinary launch. test_router_rows covers a partial warp of aligned vectors.
  - Impact: M6 can expose transport times separately. M7 needs new vector widths if it changes the router input type.
  - Commit: [lib] distribute opening work statically and build phase prefixes

- M5.1-D08 PageK by projection
  - Where: Prompt 5 §§5.2 and 14.2, initial E0 candidates.
  - Options: 64, 128 or 256 elements.
  - Choice: Keep all three candidates where the two-window footprint fits. Rank shapes by weight bytes per ns.
  - Evidence: reports/m5.1/experiments/E0/results.md, Best gathered weight rate by shape shows different winning page sizes for narrow rows, two-state rows and token M.
  - Impact: M6 must retest this choice with concurrent transport. M7 must retest it with the new operand size.
  - Commit: [reports] record isolated fragment and stream measurements

- M5.1-D09 Window depth
  - Where: Prompt 5 §§5.3 and 14.2, initial E0 candidates.
  - Options: Tie depth to MMA retirement or fit it to the stream curve.
  - Choice: Start at the first depth reaching 95% of peak at the intended SM count, enforce D above the retirement distance and compare feasible fragment samples.
  - Evidence: reports/m5.1/experiments/E0/results.md, Cold weight stream and Best gathered weight rate by shape. Saturation depends on SM count. The 95% knee is an unmarked analysis convention.
  - Impact: M6 must retest this choice with concurrent transport. M7 must retest it with the new operand size.
  - Commit: [reports] record isolated fragment and stream measurements

- M5.1-D10 Prime a successor
  - Where: Prompt 5 §§5.3 and 14.2, initial E0 candidates.
  - Options: Disable, issue part of a window or fill it.
  - Choice: Start with one fully primed successor when space allows. Keep partial priming available for narrow shapes.
  - Evidence: reports/m5.1/experiments/E0/results.md, Matched time ratios for pre full/off and pre 1/off. The best narrow all-SM row uses one page. Multiple successors were not measured.
  - Impact: M6 must retest this choice with concurrent transport. M7 must retest it with the new operand size.
  - Commit: [reports] record isolated fragment and stream measurements

- M5.1-D11 Size slots in units
  - Where: Prompt 5 §§5.2 and 14.2, initial E0 candidates.
  - Options: Largest-page slots or contiguous allocation units.
  - Choice: Use units. A small page need not consume the largest menu footprint. Preserve a contiguous reserved run.
  - Evidence: reports/m5.1/experiments/E0/results.md, Four-slot acquire and return gives the same median across tested strides. Best gathered weight rate by shape requires different depths. Fragmentation under concurrent load is unconfirmed.
  - Impact: M6 must retest this choice with concurrent transport. M7 must retest it with the new operand size.
  - Commit: [reports] record isolated fragment and stream measurements

- M5.1-D12 Parallel activation packing
  - Where: Prompt 5 §§6.4 and 14.2, initial E0 candidates.
  - Options: Drop packing or retain ranges with measured wins.
  - Choice: Retain parallel packing as a candidate for widths 32 and 64. Start smaller widths with gather. Use the pack completion count before issue.
  - Evidence: reports/m5.1/experiments/E0/results.md, Matched time ratios for pack+dense/gather. Width 16 is close at full occupancy and the majority of full-SM pairs favor gathering. Isolated pack excludes count publication.
  - Impact: M6 must retest this choice with concurrent transport. M7 must retest it with the new operand size.
  - Commit: [reports] record isolated fragment and stream measurements

- M5.1-D13 Supply per shape
  - Where: Prompt 5 §§5.5 and 14.2, initial E0 candidates.
  - Options: Self or delegated.
  - Choice: Prefer delegated supply initially and keep self supply where it wins or there is no lightweight executor.
  - Evidence: reports/m5.1/experiments/E0/results.md, Matched time ratios and Best gathered weight rate by shape. Token M at N=192 wins with self supply at full occupancy.
  - Impact: M6 must retest this choice with concurrent transport. M7 must retest it with the new operand size.
  - Commit: [reports] record isolated fragment and stream measurements

- M5.1-D14 Pair candidates
  - Where: Prompt 5 §§6.2 and 14.2, initial E0 candidates.
  - Options: Share weights, share activation or run two independent tiles.
  - Choice: Take both sharing directions to end-to-end ablation.
  - Evidence: reports/m5.1/experiments/E0/results.md, Matched time ratios against two solo durations favor both. The comparison does not measure simultaneous independent chains.
  - Impact: M6 must retest this choice with concurrent transport. M7 must retest it with the new operand size.
  - Commit: [reports] record isolated fragment and stream measurements

- M5.1-D15 Group candidates
  - Where: Prompt 5 §§6.3 and 14.2, initial E0 candidates.
  - Options: Two through four groups with equal or redistributed caps.
  - Choice: Evaluate balanced, all-MMA and paired shapes. Retain a wide cap where the narrow launch cannot fit the accumulator.
  - Evidence: reports/m5.1/experiments/E0/results.md, Assembler menu shows cap-dependent token widths. The fragment harness launches three groups for a solo tile and four for a pair. The production composition comparison remains open.
  - Impact: M6 must retest this choice with concurrent transport. M7 must retest it with the new operand size.
  - Commit: [reports] record isolated fragment and stream measurements

- M5.1-D16 Transposed width candidates
  - Where: Prompt 5 §§6.2 and 14.2, initial E0 candidates.
  - Options: Token M with N of 128, 192 or 256.
  - Choice: Keep these three shapes for compatible matrix heights, subject to the full region probe.
  - Evidence: reports/m5.1/experiments/E0/results.md, Assembler menu and Best gathered weight rate by shape. The largest N needs a higher cap and is slower in isolation than N=192. No token-count crossover is inferred from one tile.
  - Impact: M6 must retest this choice with concurrent transport. M7 must retest it with the new operand size.
  - Commit: [reports] record isolated fragment and stream measurements

- M5.1-D17 Keep holes and prefetch flags beside implicit lease ranges
  - Where: Prompt 5 §§4.4–4.5, LocalSet and issue.
  - Options: Materialize entire intervals or use bounded lookahead with a sorted incoming set.
  - Choice: Keep two implicit ranges per phase. Each range uses one bit per position in a 32-entry lookahead for holes and one for prefetch. Merge incoming keys in order. A returning key still present in a range needs no extra entry. Acquire a whole window before attempting issue. A lost CAS releases the untouched window.
  - Evidence: test_local_set checks skipped keys, an earlier arrival, lookahead across a long interval and prefetch suppression. test_issue checks a token block wrap, a denied allocation, CAS loss and successful return migration.
  - Impact: M6 can grant imported keys through the same bounded interface. M7 must account for the storage stride of each new page format.
  - Commit: [lib] order incoming leases and reserve windows before issue

- M5.1-D18 Run the self-supplied chain on the live expert path
  - Where: Prompt 5 §§5.1–5.4 and 9.5. Intermediate cutover order is unmarked.
  - Options: Replace page movement together with distribution or validate the same arithmetic and modes before switching the lease representation.
  - Choice: Use one complete window per live fragment. The control item reclaims windows in completion order at the head. The selected group owns the entire page loop. The first supplier to claim a resident key fills it. Validate opening and operand operations in the registry without emitting page work types.
  - Evidence: test_worker, test_dispatch and test_expert passed. test_moe_layer and test_mechanisms passed all 61 cases during cutover. The registry rejection test checks the weight implementation attached to the chain.
  - Impact: M6 must keep external work out of this page loop. M7 must supply byte counts and shape-specific layouts for its own page types.
  - Commit: [lib] replace operand tickets with self-supplied expert chains

- M5.1-D19 Publish compact rows from the whole grid
  - Where: Prompt 5 §6.4. Row ownership and publication granularity are unmarked.
  - Options: Split the vectors of each row across CTAs or use a whole CTA for each selected row.
  - Choice: Use a grid-stride loop over compact row ordinals. Find the expert by binary search in token prefixes. Each participating CTA copies one row with aligned vectors and publishes it with one release after the proxy fence. Require the full expert count on consumption.
  - Evidence: D12 motivates keeping packing. The expert test exercises all four strategies. The activation invariance matrix passed both controller counts and all five distributions. E1 and E2 must establish the end-to-end crossover.
  - Impact: M6 must preserve the row-ready publication when tokens arrive remotely. M7 must change the vector layout and transaction accounting for packed types.
  - Commit: [lib] distribute activation packing across the grid

- M5.1-D20 Separate the first wait from the inclusive wait total
  - Where: Prompt 5 §§3.7 and 11.3. Trace packing is unmarked.
  - Options: Grow the trace record or use the upper byte of the variant field for the projection.
  - Choice: Keep a 64-byte record. The variant is an eight-bit item field. Record the projection beside it. Count the first full-barrier wait and total full-barrier waits separately. The first is included in the total. When a timestamp buffer is present, reduce first issue, first chain and last completion locally before writing them at exit.
  - Evidence: test_item_trace checks the projection totals and the wait inequality. test_opening_timestamps replays the observed kernel with the same device buffer twice.
  - Impact: M6 requires a distinct source for transport timing. M7 may require more variant codes.
  - Commit: [runtime] record fragment phases and production timing endpoints

- M5.1-D21 Keep cut coordinates invariant across controller counts
  - Where: Prompt 5 §§3.4, 4.3 and 8.3. The conflict is unmarked.
  - Options: Change the divisor with the number of workers or keep the number of partitions used for arithmetic fixed.
  - Choice: Use grid size in the minimum-grain divisor and worker count for actual water filling. A controller removes one compute CTA. The smaller grain still satisfies the requested lower bound when page and part limits permit it. Compute each capacity relative to the selected breakpoint so a large common static load cannot overflow the absolute level. Saturate rejected candidates at UINT32_MAX. Require each price total to leave headroom for rounding up every worker.
  - Evidence: Reducing W by one in ceil(C/(W m)) can change ceil(u/G) at a boundary, which changes FP32 rounding. test_bootstrap checks prefixes and cuts on device. choose_capabilities.mlir rejects zero minimum and a price large enough to overflow a projection.
  - Impact: M6 will need a stable partition count across transport configurations. M7 will need independent bounds for its panel cost and dimensions.
  - Commit: [lib] issue ready leases from two projection intervals

- M5.1-D22 Observe issue eligibility separately from execution
  - Where: Prompt 5 §§4.4, 11.2 and 13.6. The log encoding is unmarked.
  - Options: Use the first chain timestamp, or log each issue decision and each dependency publication separately.
  - Choice: Keep one hidden publication maximum per compact token block and one packing maximum per expert. Log the start of selection, negative acquire observations, inbox receipt, issue and the first fragment. Use the key and the local eligibility interval for P1. Check all covered blocks against issue time. Keep the interval scan and the actual CAS separate in diagnostics.
  - Evidence: The first checker used a timestamp taken after the issue CAS as its snapshot. W1 natural B=1 and shared_ext reported inversions when a producer published during selection. Recording both ends of the scan permits checking which smaller keys were already ready. test_reject_corrupt_log retains all four corruption cases.
  - Impact: M6 needs arrival events for remote dependencies. M7 needs an extent for each page format.
  - Commit: [lib] issue ready leases from two projection intervals

- M5.1-D23 Reduce worker estimates in parallel
  - Where: Prompt 5 §7.2, intermediate controller representation.
  - Options: Keep a single interval across both phases or maintain two routed ranges and a pool cursor per phase.
  - Choice: Reduce FP32 durations, destinations with mailbox space and eligible pool recipients with warp shuffles and a second reduction over warp results. Clip each original range from its high end. Give each phase a reusable ring. Reserve an incoming position for a prerequisite so blocked down work cannot prevent its delivery. Check space against the live read position. Ignore stale idle samples. Compute durations relative to a common round start.
  - Evidence: test_controller uses synthetic progress with an issued suffix, a stale sample, slow receivers, a protected horizon and disabled transfers. test_leases exercises physical ring reuse. The full repeated-transfer index and log are pending.
  - Impact: M6 may extend the recipient set. M7 can reuse the reduction with different service estimates.
  - Commit: [lib] issue ready leases from two projection intervals

- M5.1-D24 Preissue directly into a worker's first windows
  - Where: Prompt 5 §§3.5–3.6 and 5.3. The descriptor handoff is unmarked.
  - Options: Allocate by a fixed worker role or let data-parallel warp iterations claim and prime fragments before publishing them to the worker loop.
  - Choice: Keep opening scratch separate from the worker pool. An MMA router owns a pair of panels per group. Vector routing needs no panels. A short block lock serializes ordered descriptor allocation. Each opening warp then supplies its own window in parallel. For a static up projection the descriptor requires only the valid count and can be issued before select. Bind its hidden event offset after the routed count scan. The regular control warp also primes a window before exposing it. The oldest fragment can use the reserved window.
  - Evidence: test_static_leases checks the first static issue between PDL release and the route marker, exact output with depths zero and one and the disabled case after chain start. test_opening_timestamps checks routed issue at or before chain start on graph replay. test_expert uses the same opening and steady supply functions.
  - Impact: M6 can retain early local work if transport preserves the static input. M7 must recalculate the number of bytes per window.
  - Commit: [lib] prime static and routed windows before worker selection

- M5.1-D25 Keep the price table out of live fragment descriptors
  - Where: Prompt 5 §6.1. Code region boundaries are unmarked.
  - Options: Carry prices by value or read them during decode and retain only the tile shape and strategy. Inline the controller or outline the control-only branch.
  - Choice: Store the immutable context and data descriptors in shared memory, use a grid-constant argument and separate the bootstrap scan from the MMA region. Pass variant prices by reference. Keep the executor's tile choice in one word. Outline the controller for external routing. Both instantiations execute the same controller implementation. The call boundaries contain no MMA.
  - Evidence: During cutover ptxas showed spills for the synthetic internal case and external W3. Outlining the controller on both routes also spilled for the internal synthetic layer. Separate compilations of the selected layout on synthetic, W1 internal, W2 external, W3 internal and external and both W5 routes reported zero stack and spills. The test_workloads fixture checks production spills again.
  - Impact: M6 and M7 must repeat the production probes when either the context or the variant layout changes.
  - Commit: [lib] prime static and routed windows before worker selection

- M5.1-D26 Acquire a delegated feed after its consumer starts
  - Where: Prompt 5 §§5.5–5.6 and 11.3.
  - Options: Let an idle warp take a feed before any MMA executor has claimed its chain, or publish both and restrict feed eligibility to started chains.
  - Choice: Publish a feed for each delegated variant. A block release from the chain makes the feed eligible. A lightweight executor prioritizes eligible feeds over combine and then control. The feed can wait on empty only for its own active chain. The chain does not need another selection or another SM to consume its window. Release a frame only after its supplier and consumer are finished, even when preissue covers all pages. The feed trace records publication-to-pickup time. The chain trace carries the supply bit beside the projection. Keep the self and delegated page loops as distinct template instantiations.
  - Evidence: E0 results in D13, test_worker priority, test_supply_invariance, test_item_trace and the missing feed capability rejection in choose_capabilities.mlir. End-to-end E2 is pending.
  - Impact: M6 still needs its input published before issue. M7 can reuse the handoff if one supplier covers the new operand layout.
  - Commit: [lib] delegate fragment supply to an eligible warp

- M5.1-D27 Index received grants beside the shrinking intervals
  - Where: Prompt 5 §7.2, controller.cuh and leases.cuh. Supersedes the single-transfer and append-only restrictions in M5-D19 and the temporary donor in M5.1-D23.
  - Options: Expand every worker interval, or keep interval endpoints and a sorted price prefix for the received keys in each phase.
  - Choice: Keep the implicit interval and an ordered array per phase in workspace. Received keys lie outside the remaining interval because only its suffix can move. Search each run by cumulative price, visiting the down phase first. The mailbox, local incoming set and a pending insertion bound each array. Compact issued entries at capacity. Only a successful ownership CAS debits the sender and publishes to the receiver. Reserve the horizon using the issued sample and grant balance. Charge a static issue against the horizon conservatively. A worker without an issued lease in flight reports idle so the pool can release a prerequisite even if every down interval is blocked.
  - Evidence: test_controller exercises a stale issued suffix, a protected horizon, full mailboxes, repeated transfer to the first donor, two transfers per round and a pool grant. test_migration uses all five W1 distributions. E2 and E3 timing remain pending.
  - Impact: M6 can retain the lease index if grants still originate at one controller. M7 needs new prices for the same prefix queries.
  - Commit: [lib] migrate priced suffixes and audit repeated transfers

- M5.1-D28 Give every ownership change a separate receipt
  - Where: Prompt 5 §§7.3, 11.2 and 13.6. Diagnostic encoding is unmarked.
  - Options: Store the last destination on each lease or use a single-writer event stream and a diagnostic ticket in each ring entry.
  - Choice: Append the successful CAS events in controller order after the actual lease rows. Sample the clock immediately before CAS and retain both predicted finish times. The receiver uses the ticket to mark the corresponding event. A later CAS can make an undelivered message stale. Check the owner chain, event chronology and eligibility during each period of local ownership. The event budget equals the maximum compiled lease count. Report overflow explicitly. Ordinary launches never write the ticket array or the event stream.
  - Evidence: The migration test checks controller invariance and rejects corrupt source and receipt data. The CUDA controller test forces a second move of the same ID.
  - Impact: M6 would need a controller identifier for multiple writers. M7 does not affect the log layout.
  - Commit: [lib] migrate priced suffixes and audit repeated transfers

- M5.1-D29 Admit warp-sized items between MMA fragments
  - Where: Prompt 5 §§5.6 and 6.3. Capability priority and the eligibility check for delegated supply.
  - Options: Make a group unavailable until a chain appears, or allow one election for any eligible item and use the leading warp of that item for scalar-width work.
  - Choice: Compute mode has an MMA executor at each launch cap. In the redistributed mode the lower cap has independent warp executors. The remaining groups still take warp items. Use the intersection of each group's masks for collective elections. Order eligible feed, chain, combine and control. A delegated mode requires an independent supplier or more feed-capable executors than the maximum number of live frames. Store the schedule's cap vector in constant memory. Only the cap lookup depends on the group index.
  - Evidence: test_expert, test_mode_transitions, test_item_trace and choose_capabilities.mlir. A local cap array caused a stack allocation on production entries. Recompilation with the emitted constant array eliminated it. The production resource assertions cover the workload grid. The full candidate search and E2 comparisons remain pending.
  - Impact: M6 will need to account for any additional blocking item. M7 can reuse the election if the selected caps cover the new handlers.
  - Commit: [lib] let MMA executors claim warp work between fragments

- M5.1-D30 Keep 64-row completion events for token-major tiles
  - Where: Prompt 5 §§4.2, 5.7, 6.2 and 9.5. Encoding and event granularity are unmarked.
  - Options: Require one common weight height throughout the layer, or let the token-major tail publish multiple aligned combine contributions.
  - Choice: An optional token_rows in an expert range selects a token-major shape compiled in the entry. Derive unit count, price coverage, partial footprints, first row, hidden target and prefetch extent from its true height. Handle a tail covering several combine events with the existing 64-row vector reduction. This keeps events compatible with row-major experts and a shared contribution. Store the height in the lease log. Use a separate variant index for mode and feed tables. The two-group test requests the token-major variant explicitly.
  - Evidence: test_token_m compares both orders with identical cuts, checks forced splits with the reference and exercises both orders in one plan. test_fragment exercises token positions independently. The full production menu still needs preselection probing.
  - Impact: M6 can consume a compact list with the same addressing. M7 must supply both operand orders and corresponding weight alignment.
  - Commit: [lib] execute token-major leases through both expert projections

- M5.1-D31 Use one lease and one completion for a cooperating pair
  - Where: Prompt 5 §§5.6, 6.2 and 8.2. The representation of paired units is unmarked. D14 covers the measured candidate set.
  - Options: Link two independent lease descriptors before issue or describe the joint rectangle directly.
  - Choice: For shared weights the unit spans two adjacent N-token blocks. For shared activations the up unit covers two 64-row blocks and the down projection uses the matching single group. One selection, one 256-thread broadcast and one partial counter cover both halves. Reconfigure after draining and use self supply for the two-group mode. Reject unmatched shapes and delegated pairs without a separate supplier.
  - Evidence: test_pairs covers both forms, incomplete last blocks, repeated graph replay, forced cuts, ordinary cuts, and switching back to one group. The PAIR lit case rejects a three-member configuration.
  - Impact: M6 must retain both halves when assigning a rectangle. M7 must size the shared operand for the joint extent.
  - Commit: [lib] execute shared operands with a coupled warpgroup pair

- M5.1-D32 Cache the assembler evidence outside the project
  - Where: Prompt 5 §9.2. This extends D05 for production selection.
  - Options: Assemble every candidate for each layer, cache in memory or persist under the user cache directory.
  - Choice: Store JSON atomically in ~/.cache/jacquard/probes. Include the target, register budget, complete driver and generator, installed headers, compiler and assembler versions, invocation flags and nvcc environment flags in the key. Copy the input into each artifact. Reject missing or dirty resource records in the chooser and check the complete production assembly separately. Compile one real handler at a time with a synthetic context. Isolate C7602 by bisection alongside the earlier diagnostics.
  - Evidence: test_probe_cache_key checks reuse, option, version and header changes. The STACK lit case rejects a synthetic record even with legal set. A four-group token tile caused a fatal insufficient-register diagnostic during the first batch trial. Isolation retained the other results. The previous minimal MMA probe missed production spills in D30.
  - Impact: M6 must include any additional handler in the generator. M7 will need separate handler instantiations and their element types in the key.
  - Commit: [compiler] validate executor menus with assembled handler probes

- M5.1-D33 Store projection pairs in variant order
  - Where: Prompt 5 §§4.1, 5.2–5.3 and 9.3. The representation of projection pairs and units is unmarked.
  - Options: Separate projection maps, interleaved arrays, or stride-specific allocation classes.
  - Choice: Use w13 then w2 in each pair. Store one price pair per compiled variant and one static load pair per CTA. Resolve each projection against the actual variant, including the unpaired down tile of an outer variant. Dispatch the K extent before entering a page loop. Size one allocation bitmap by the maximum window and round each actual page to whole KiB units. Protect a full maximum window at the lowest addresses. Reject an unrepresentable layout or any non-v3 document. Order lease lines by projection then source.
  - Evidence: The v2, PAGE, UNIT and RESERVE lit cases exercise invalid changes. test_phase_pages runs unequal K extents and checks the decoded plan on the GPU. test_schedule_fields compares the schema against the documentation.
  - Impact: M6 can account for a different fixed load in each projection. M7 needs a different byte extent and alignment per operand.
  - Commit: [compiler] encode projection costs and fragment windows in schedule v3

- M5.1-D34 Rank feasible layouts using a sparse service grid
  - Where: Prompt 5 §§5.2–5.5 and 9.1–9.4. The initial search order is an implementation choice.
  - Options: Interpolate across unmeasured shapes or enumerate only cells with complete service records and mode coverage.
  - Choice: Import E0's isolated medians with the source stamp. Enumerate compatible K dimensions, window sizes, positive preissue counts and both supply methods. Account for opening, resident, metadata and page bytes before scoring. Weight expert block counts by expected occupancy across uniform, Zipf and hot samples. Require an all-MMA mode and a mixed mode by default. Explicit schedules can constrain the launch to compute or paired configurations. Publish the feasible candidates, service scores and isolated handler menu.
  - Evidence: The synthetic chooser test checks deterministic generation and overrides. test_phase_pages and test_worker_configuration exercise schedule constraints. The input is experiments/E0/p14_fragments.json. Larger windows on the internal route are limited by concurrent router scratch. The full service model follows in WP10.
  - Impact: M6 can supply a different distribution of local counts. M7 needs the service grid and page geometry for its operand types.
  - Commit: [compiler] search calibrated windows and remove structural policy

- M5.1-D35 Separate service measurements from queue residence
  - Where: Prompt 5 §§10.1–10.4, bench/calibrate and probes 10, 13–15. Fit representation is unmarked.
  - Options: Use direct grid medians or a regression across different resource regimes. Use a third length to test a linear MMA fit.
  - Choice: Keep sparse fragment medians for exact shape, source, supplier and occupancy coordinates. Measure stream depth through the device limit. Fit resident MMA cost using eight and 64 pages and evaluate R² across all repetitions including a held-out 36-page run. Time insertion, repeated transfer, delivery, pickup, gather, packing and BF16 reduction independently. Only opening and entry use production timestamps. For static preissue the exposed issue term ends at bootstrap if the first transfer is earlier.
  - Evidence: experiments/E5/calibrate.sh collects schema 5 and fits.py produces the fit table. This collector precedes the schema switch so the clean data can be generated by a checked revision. Decisions from final data follow in the reader change.
  - Impact: M6 will need independent communication measurements. M7 must remeasure fragment service and packing for its formats.
  - Commit: [bench] collect isolated fragment and phase service times

- M5.1-D36 Rank complete layouts by predicted layer time
  - Where: Prompt 5 §§9.1 and 10.3, ChooseCapabilities and RuntimeTables. The dependency estimator is unmarked.
  - Options: Rank fragment traversal alone or include opening, dependent phases and indivisible work in the weighted score. Bound prices using independent maxima or each actually selected shape.
  - Choice: Rank the weighted batch and routing samples by layer time. Use the full-grid sparse service cell, resident MMA bound and stream curve per phase. Add an upstream unit and active-set dispersion in quadrature for the dependency term, capped by upstream duration. Charge the last down unit as residue. Use the smallest affine upper bound over integer slopes for the per-count phase cost. For F(0)=0 and total assignments at most kB, any slope a gives a safe bound a·kB + E·max(F(n)−an). Search by convexity. Price cuts independently of the controller count.
  - Evidence: tests/lit/specs/costs.mlir, calibration.mlir, warp/choose_capabilities.mlir and emit/entries.mlir cover service interpolation, malformed input, overflow and deterministic import. E5 collects prediction errors separately from the service fits.
  - Impact: M6 can change the sample distribution without a host scheduler. M7 requires byte counts for its storage formats and new services.
  - Commit: [compiler] price phase layouts with isolated service measurements

- M5.1-D37 Separate wide and mixed register menus
  - Where: Prompt 5 §§6.2–6.3 and 9.1–9.2, measured family and register choice.
  - Options: Combine token-major handlers with the mixed register regions or use a uniform-cap entry for wide handlers.
  - Choice: Compare a mixed-cap row menu against a uniform-cap menu with a token-major tile that fits the existing maximum row height. Use the measured grid to choose a supply path. Keep the complete cubin check in addition to the individual handler probes. Explicit row menus remain available for controlled comparisons.
  - Evidence: E0 fragment and probe tables and the production check in driver.py. Integration trials rejected mixed entries containing token-major handlers for spills despite isolated probe success. Both operand orders passed the two-group test. The experiment scripts collect resource records for final entries.
  - Impact: M6 can still bind compact input rows. M7 needs combined-region validation for its wider operands.
  - Commit: [compiler] price phase layouts with isolated service measurements

- M5.1-D38 Link scheduling intervals to service costs
  - Where: Prompt 5 §§3.3, 4.3–4.4, 5.6 and 7.2. The default formulas are unmarked.
  - Options: Use layout counts as proxies or derive the defaults from the measured operations.
  - Choice: Minimize summed opening time across forms and legal split counts. Balance an indivisible row divided by the number of leases against their total issue service. Set migration limit by round time divided by handoff service. Set the polling interval from GPU signal time. Prefetch enough down pages to cover one signal, limited by the window and reduction extent.
  - Evidence: E5 groups prologue, lease, control, sync and fragment. E2 must separately test sensitivity to these choices.
  - Impact: M6 needs a separate cost for remote readiness. M7 changes row and page service.
  - Commit: [compiler] price phase layouts with isolated service measurements

- M5.1-D39 Check transfer bookkeeping before changing ownership
  - Where: Prompt 5 §§4.5 and 7.2–7.3, unmarked capacity invariant in controller.cuh.
  - Options: Size the transfer index for every possible returned grant or impose backpressure when its live entries fill the bound.
  - Choice: Check both the ring and the destination price index during reduction. Each controller thread compacts expired credits of its own worker. The single writer checks capacity again inside a suffix before migration CAS. A pool grant uses the checked slot in the elected phase. A skipped transfer leaves ownership unchanged.
  - Evidence: CUDA-GDB stopped at the controller trap in W4 external. A returning key can be absorbed in an implicit range after the inbox read, while the controller still needs its price. test_controller cases 8 and 9 saturate credits with an empty ring, free one credit and check suffix and pool admission.
  - Impact: M6 must budget metadata separately from transport. M7 changes prices without changing admission.
  - Commit: [compiler] price phase layouts with isolated service measurements

- M5.1-D40 Order ready fragments after an earlier grant arrives
  - Where: Prompt 5 §§5.1, 5.5, 5.6 and 12. The secondary key and feed scan are unmarked.
  - Options: Sort by publication sequence alone or order by lease and use the sequence to distinguish fragments of that lease.
  - Choice: Compare lease IDs first. Search all bounded feed slots so that an unstarted consumer cannot hide a supplier required by a running chain. Allocate queues for the four live work kinds only.
  - Evidence: tests/lib/test_worker.cu enqueues a later lease first, then tests a one-item scan with a blocked supplier ahead of an eligible one. Both checks run on the device. Header reachability removed the retired l1/pool.cuh and its private test_pool.cu.
  - Impact: M6 must maintain ordered local keys. M7 can use the same ordering with a different slot size.
  - Commit: [lib] order ready fragments by lease and remove retired pool storage

- M5.1-D41 Audit every stress invocation and retain worker state
  - Where: Prompt 5 §§13.3–13.7, unmarked choice of stress instrumentation.
  - Options: Check only the terminal log or inspect issue and completion on each invocation.
  - Choice: Run full plancheck at both endpoints. For every intervening eager call and graph replay, validate count, lease IDs, one issue, completion and exact output on device tensors. Debug control records the four pending ranges, incoming IDs, frame descriptors, free bitmap and counters before yielding its item.
  - Evidence: test_stress checks both extreme external routes through counter rollover. test_debug checks all worker snapshots. test_force_resident covers a single-block entry. runtime_ranges.mlir checks ten invalid settings.
  - Impact: M6 needs remote wait diagnostics. M7 needs its own slot rounding measurements.
  - Commit: [tests] audit every stress launch and snapshot pending worker state

- M5.1-D42 Evaluate the phase grain and controller defaults
  - Where: Prompt 5 §§4.3, 4.4, 5.6 and 7.2. The estimates in D38 precede these sensitivity tests.
  - Options: Alter the phase minimum, readiness prefetch, idle poll, migration, horizon, speed average, hysteresis, spin, batch, threshold or initial pool.
  - Choice: Keep the calibrated schedules as the reported default. Halving the minimum or removing migration helps some inputs and hurts others. A shorter batch is worth testing with concurrent frames. The threshold experiment has little effect with an empty initial pool.
  - Evidence: E2 ablation.csv, W1 then W5, 18 points each. half_min gives 0.8895× and 1.0269×, double_min 0.9405× and 0.8901×, prefetch_off 1.0030× and 1.0035×, double_poll 0.9998× and 1.0030×, migration_off 0.8749× and 1.0063× and move_limit_1 1.0152× and 1.0231×. See horizon_0, horizon_2, H_0, H_2, alpha_16384, spin_1210, move_limit_8, pool_threshold_double and pool_fraction for the other single-field trials.
  - Impact: M6 needs separate remote dependency delays. M7 needs fresh price tables.
  - Commit: [reports] compare M5.1 graphs and audit scheduling claims

- M5.1-D43 Assess supply, shape, activation and mode selection
  - Where: Prompt 5 §§5.3, 5.5 and 6.2–6.4. D08–D16 give the provisional E0 choices.
  - Options: Restrict the menu, supply, activation, caps or preissue. Compare each sharing direction with its own single-group geometry.
  - Choice: Keep both supply methods and parallel packing. Retain both pair handlers for explicit schedules given pointwise wins, with the selection and pruning exception in Deviations. Report the automatically selected schedule and identify its ranking error. The mixed layout is the highest priority for new concurrent service measurements.
  - Evidence: E2 ablation.csv, W1 then W5. self gives 1.0130× and 0.9871×, delegate 1.0020× and 1.0021×, stream 0.9781× and 0.9177×, outer 1.1479× and 1.0558×, row_only 1.0265× and 0.9962×, preissue_off 1.0106× and 1.0158×, share_activation 1.0061× and 1.0118×, share_weight 0.9958× and 0.9897× and mixed_auto 1.5055× and 1.4005×. The single-layout compute and stream comparisons isolate register modes within the mixed layout. The default uses one mode.
  - Impact: M6 needs to price contention during communication. M7 must repeat family and supply measurements for the new panel sizes.
  - Commit: [reports] compare M5.1 graphs and audit scheduling claims

## Deviations

### Final exceptions

These conclusions describe 2115e37. The dated work-package notes
below preserve earlier failures and temporary states. Later commits
replaced the old live scheduler, the interim prices and the initial
probe. The historical notes are kept for the decision trail.

- **Opening and phase geometry (§§3–4).** The initial descriptor
  transaction uses a short lock. Warps issue transfers outside that
  lock. Parallel packing after bootstrap can delay routed issue.
  D21 uses the grid size for the cut denominator to preserve bits
  across controller counts. Water filling still uses actual workers.
  D06 changes snapped piece counts uniformly. The local search is
  bounded, so a ready key beyond its view can wait for a later scan.
  A prefetch bit is local and can be lost across ownership changes.
- **Supply and modes (§§5–6).** A delegated supplier is eligible once
  its chain starts. This constrains producer ordering and can add a
  handoff delay. The default menu consistently picked token-major 128
  with one active frame and one cap class on the measured profiles.
  The ablation shows that the chooser missed a better mixed layout.
  Both sharing forms have pointwise wins on the explicit paired layout.
  Neither participates in the automatic search. Keeping both for the
  measured schedules departs from the automatic pruning requirement.
  This leaves the best sharing range unconfirmed. A shared-activation
  pair covers only the up projection. Full handlers and the combined
  assembly constrain the supported cap and shape lattice.
- **Control (§§7–8).** Destination credits and ring space are checked
  independently. The suffix search handles consecutive runs, retrying
  on holes. A single controller thread performs transfers after each
  parallel election. Horizon protection uses reported progress.
  With zero horizon an adversarial sequence of repeated transfers
  needs eventual grant stability. Testing covers aggressive migration
  but cannot prove unconditional liveness in that case.
- **Search and model (§§9–10).** The production probe uses a
  representative geometry. A complete build remains necessary. The
  search varies both phase page sizes and a sparse set of windows.
  Group count constrains capacity. Controller count, inflight, entry
  partition, control parameters and cap deltas are not jointly
  optimized. Pricing uses one active chain per SM, a representative
  merge and a dispersion estimate for dependencies. The shared expert
  uses a scaled service proxy. Natural demand uses uniform occupancy
  in the prediction. The initial price lookup can charge gather to a
  packed tile. E5 reports the ranking miss without refitting prices to
  production waits. Further isolated measurements with concurrent
  frames and actual merge sizes are outstanding. The WP10 profile
  predates D39. E3 measures the final controller separately.
- **Validation (§§11–13).** Diagnostic times include the probe and
  logging perturbations described in E3 and E6. Plancheck observes
  failed acquires and publications, with limited evidence of readiness
  between probes. The stress ledger checks every issue and completion.
  Full plancheck brackets repeated calls. Watchdog state is available
  on debug control handoff. Production hangs have only host traceback.
  Nested array coverage and arbitrary combinations of shape changes
  are not exhaustively established. A missing local checkpoint skipped
  the optional model test. The tolerance oracle is unchanged.
- **Measurements (§14).** E1 uses the M5 comparison protocol with
  archived tuned settings. The old code ran separately on the same
  device before the current ABBA rounds. This does not control drift
  across the two complete runs. W5 excluded the SGLang Triton kernels
  backend after a compiler error at admission. DeepGEMM reported no
  package version and recommended a newer CUDA toolkit. The baseline
  inventory and E1 observations retain both limitations. The current Jacquard and baseline
  graphs are interleaved. E2, E3 and E6 diagnostics used separate
  H800s, and E2 compares different compiled layouts in separate
  rounds. E4 has no permission for device performance counters.
  Its signed proxies reconcile the gap but cannot establish a unique
  cause. Measurements of the default schedules remain the primary
  results throughout.

### Work-package history

Prompt 5 §9.3 supersedes the schedule v2 reference in the plan.
The replacement format is v3. Sections 3.5 and 4.4 require parallel
first issue and complete window acquisition before CAS. They supersede
the single-thread, CAS-first description in plan §3.4. The phase key
in §4.2 also places shared work first within each projection. Sections
14–15 reserve the full comparison for the final revision. The earlier
M5 performance thresholds do not apply.

The initial WP4 probe covers the chain region for 64-element pages,
depth three and the candidate shapes in driver.py. The token-M sweep
uses whole 64-row weight boxes. Final worker capabilities, including
control, feed and combine, need fresh probes when the handlers exist.
The fragment sweep samples legal shape combinations. It reserves space
for one successor, includes the reduction sink and fragment handoff in
the timed span and measures resident reuse after the initial gather.
The dense alternative uses a separate parallel pack measurement.
The stream probe measures cold disjoint weight rows. Fragment activation
rows may be reused across SMs. Neither experiment measures graph latency.

WP5 stages the two-phase decoder separately until the worker consumes
its intervals. The live executor still has a single interval. Direct
issue, the distinct shared pool, early shared fragments and timestamp
columns 5–7 must land with that executor. D06 reduces the piece count
and redistributes pages when snapping, instead of deleting a single
boundary. Integer overflow checks remain a schedule validation task.

E0 uses an isolated pack without completion notification and a
single successor. It does not establish the end-to-end crossover,
the effect of multiple simultaneous successors, or the best production
mode. The matched graph baseline campaign is still pending. The service
grid covers the historical rate. Whether it covers the new baseline
rate is unconfirmed. D08–D16 describe candidates for the selector.
The region probe is narrower than the eventual production dispatcher.

WP6 currently tests the new lease set and grant transaction in isolation.
The production executor and its tests still use the M5 grant path.
The schedule must restrict lookahead to the bitmap length.

WP6b removes per-page jobs from the live executor. This intermediate
revision still binds a window after the old lease CAS, checks hidden
dependencies at fragment selection, polls global completion in selection,
and uses the previous packing path. The pooled reservation, phase
intervals and direct preissue still require integration. Trace fields
for weight and activation now hold total and first-page wait cycles.
Trace consumers still need updated labels.

WP6c removes the single-warp reordering op and uses CTA row
publication. The old strategy spelling still occurs in the schedule
and calibration pending their format changes. The final dependency
check must move from selection to lease issue.

WP6d timestamps the current first chain and the first page it supplies.
Direct issue before chain entry is still pending. The first page stamp
follows the supplier call. The last fragment stamp includes the combine
handler if one is required. Empty CTAs and controllers have zeros for
the three worker-only events. The per-fragment feed field is pending
production delegation.

WP6e replaces the single-axis decoder and controller ranges. The
temporary schedule broadcasts one static load to both phases and
uses the calibrated stream and step rates per 64-row panel. This
does not yet account for the second panel of S=2. The old unit fit
still ranks strategies until WP10. The validation uses an affine
upper bound on the number of blocks for each width table. For any
divisor d, d times the number of blocks is at most B times top-k
plus E times the maximum residual over counts. Use the smallest
valid upper bound. D21 documents the fixed grid divisor in the
grain formula. Mode lookahead prices only the current lease's
remaining fragments. At WP6e the controller moved one suffix key at a
time and still lacks a repeatable transfer index. Incoming keys
are inserted in order. A full incoming set can defer receipt.
The log records one transfer per key. Direct worker preissue,
distinct opening storage, production delegation and a production
zero-stack menu are pending. The log's publication marks precede
the release counter operations. P1 uses the last observed failed
acquire as additional evidence that a dependency was still blocked.

WP6f separates the opening panels from expert storage. The two
structural preissue parameters are exposed through runtime fields
pending the complete schema update. The first descriptor lock is
shorter than the data movement and covers the issue transaction.
Parallel row packing still precedes the routed preissue attempt.
The old mode attributes count the reserve within the frame capacity.
The one-frame stress configuration retains one extra physical page
in its schedule. Production preissue still needs performance and
mode ablations.

WP6g uses a runtime supply vector in compiled variant order. The
provisional chooser uses delegation for all entries, following D13.
Ablation and per-variant selection are pending E2 and the final model.
The active consumer condition prevents a feed from blocking on a
fragment that cannot be selected. The assembler menu for individual
low-capability handlers remains incomplete.

WP8 removes the WP6e single-transfer restriction. A grant can
be transferred repeatedly before issue, including after a pool grant.
The controller visits the phases in descending order and uses
binary search within each contiguous price run. Stale grants can
require another search after a lost CAS. Static issues make the
horizon conservative. The completion poll also treats a worker
with only blocked leases as idle for pool assignment. A diagnostic
ticket maps each message to its transfer, including stale messages.
The CAS time is the sample immediately preceding the atomic operation.
The controller still estimates speed from progress samples.

WP7a removes the fixed group mask and enforces one token block
for resident activations. The compiler still classifies register
capacities relative to the launch cap pending the full production
probe. The two layouts have different executor sets. The third,
paired shape and the full selection search are pending. A collective
executor claims a warp-sized item by consensus, which restricts
asymmetric mask experiments to modes that retain coverage.

WP7b wires token-major expert tiles into runtime tables and
the production path. The current tiled loads require a multiple
of 64 weight rows. Token-major tiles are opt-in until probe-driven
selection. Three-group trial assemblies of the full N=128 handler
spilled despite legal isolated MMA probes. Wider two-group trials
also spilled. These configurations cannot establish a legal
production menu. Current predictions still use the row-major
isolated dispatch model and M5 strategy ranking. They do not
price an explicitly requested token-major variant.

WP7c currently supports paired execution in a two-group entry
with equal caps and self supply. Sharing weights treats two
token blocks as one unit. Sharing the activation applies to w13,
with one group for w2. Selection of these variants and their
end-to-end benefit still require WP9 and E2. They currently
require explicit schedule selection.

WP9a replaces the initial isolated math probe with the actual
chain, feed, combine and control handlers, including two-group
cooperation. Trial geometry uses a minimal layer, one window
geometry and a representative variant for warp operations.
Compile-time capability checks currently reject an entire mode
if an assigned operation lacks a probe. They do not search all
possible register allocations or all target widths. The chooser
still needs to price the legal candidates. The current E0 menu
describes its collection revision, not the new full handlers.

WP9b exposes per-variant and per-projection costs, page sizes,
preissue, unit allocation and fragment limits. The interim selector
still seeds equal prices across variants from the old measurements.
It requires the previous calibration file until WP10. The schedule
name for parallel packing is packed. The spelling of the input key
for the previous measurement is unchanged.

WP9c uses E0 to rank layouts for a bounded set of row widths.
Automatic selection still requires a dual mode and one spare group
for supply. Frame count, register delta, in-flight MMA count, static
prefetch, controller count and control defaults use structural rules
pending WP10. Groups without a dual mode, wider families and pairs
are available by schedule. Widths are selected in increasing order
within the search budget. The interim score omits dependency waits
and does not yet vary the entry partition, expert strategies or
controller settings jointly. The estimator charges internal routing
for the larger router scratch even if GEMV wins. Calibration schema
4 is temporarily extended with fragment data until the replacement
of the old unit and pool groups. The previous calibration entry
points still refer to removed policy fields until WP10.

WP10a adds a schema 5 writer. Until the calibration campaign and
reader land, the installed compiler consumes the previous schema.
The opening observes select and the one-hop wait together. Its
static first-page sample cannot identify a later routed issue.
The control probe uses one synthetic progress record read by
all lanes and times one transfer to an idle receiver.

WP10b searches a bounded subset. Uniform-cap token menus use
the row height already reserved for outer products. Paired menus
need an explicit schedule. The default search does not vary controller
count, MMA inflight, register delta, prefix pages, entry partition
or every control field jointly. It uses the mixed layout for the
row-only default candidate and accounts for internal MMA scratch
before choosing the router. The first pricing pass uses gathered
w13 service for the bootstrap table even when the activation
chooser favors packing. The final assembly check can reject a
combined menu even if each independent probe passed. The model
uses two-part merge costs capped at the largest calibrated partial
size, an eight-page segment and one active chain per SM. Predictions
for manual strategy overrides still describe the cost-selected
strategy for that compiled menu.

WP11 removed l1/pool.cuh and tests/lib/test_pool.cu. No other
unreferenced jq-lib header was found. The corrected design explicitly
states a liveness assumption for repeated migration. With a zero
horizon and no bound on the number of rounds, the least outstanding
grant must eventually remain with an owner until issue. A per-round
move limit alone cannot prove this property. A positive horizon and
the stress tests address separate cases. The issue scan selects the
smallest ready key within its bounded view.

WP12 emits full local snapshots only in debug builds. A production
timeout has the independent process traceback. A debug snapshot is
the last control handoff and can be missing if opening stalls. Host
monitoring also depends on Python being able to run before the hard
timeout. Stress verifies every lease ID and completion in the compact
ledger and checks the full dependency history on the surrounding
plans. The coverage collector records values at observed launches.
The launch cluster, static placement and strategy list are singletons.

## Test results

The [clean build](check.log) started without a build directory at
2115e37. All 25 lit cases, 36 CUDA tests and 371 Python cases passed.
The log strips trailing spaces and ANSI formatting. The only skip was
the optional local checkpoint test because
JQ_QWEN3_30B_A3B_PATH was unset. Ruff and clang-format passed.
See [E6](experiments/E6/results.md) for per-field counts, the width
classification, BF16 slot error and instrumentation deltas. The
[raw values](experiments/coverage.json) retain the actual tables.

### Earlier checks and failures

The three final package gates after the credit fix passed separately.
WP10b and WP11 each passed 370 Python cases. WP12 passed 371.
They skipped the same optional checkpoint. A preliminary diagnostic
script treated a trace dispatch code as a dense menu index. The
measurement driver now reads the generated visitor and checks that
the production and trace menus agree. Trial outputs were discarded.

The first WP10b gate failed in test_workload external W4, one
controller, B=256. CUDA-GDB caught a controller trap and nvdisasm
mapped the preceding instruction to Incoming::insert. B=1024 also
failed after the context fault. The next 45 parameterizations failed
during setup on that context. The first run had 323 passes and one
optional checkpoint skip. D39 fixes credit admission and adds a
reproducer to the CUDA suite. The unpublished WP11 and WP12 trees
also received the correction and had their prior gate results discarded.

A first draft of runtime_ranges.mlir expected move_limit=0 to be
invalid. Zero is a legal ablation. The test now rejects a negative
limit. The updated 25-test lit suite passed.


WP10a passed 24 lit, 37 CUDA and 370 pytest tests. The checkpoint
test skipped because the local checkpoint path was unset.

The initial collector trial could not price a sixth row handler in
the preceding profile. The collector now measures six handlers with
two paired variants. An early trace test relied on delegation being
chosen automatically and failed when no feed records were produced.
It now requests delegation explicitly. The transition test requests
a mixed menu on devices where the selected menu is uniform.


WP9c passed 24 lit cases, 37 CUDA tests and 370 pytest cases.
The optional checkpoint was skipped.


WP7b passed 24 lit, 37 CUDA and 367 pytest cases. WP7c passed
24 lit, 37 CUDA and 368 pytest cases. Both skipped only the
optional checkpoint. WP9c passed 24 lit cases and the ten selected
W1–W5 entries assembled with zero spill and zero stack.


WP7a passed 24 lit, 37 CUDA and 366 pytest cases with the optional
checkpoint skipped. WP9b initially failed eight lit cases after
renaming the activation strategy without separating the cost key.
One test also used the new valid spelling as an invalid example.
After correcting the input lookup and rejection fixture all 24
lit cases passed. test_schedule_fields and test_phase_pages passed.


WP9a initially encountered C7602 in a four-group token trial.
Recompilation by subdivision isolated this candidate. The two
probe tests passed, including cache invalidation. Synthetic lit
checks reject an invalid stack record independently of its
reported legality.


WP7c test_pairs passed both forms on W1 external with 7, 17, 65
and 200 tokens. Both matched single-group output bitwise with
the same unsplit intervals. Forced splits passed the unchanged
numerical check. Twenty replays and ordinary launches per case
matched the corresponding log run. All ten default W1–W5 entries
assembled without spills or stack allocations.


WP8 passed 24 lit, 37 CUDA and 356 pytest cases with the optional
checkpoint skipped. The WP7a targeted run passed 27 activation,
migration and mode cases and the forced all-MMA trace test. The
WP7b token-major test passed both operand orders for identical cuts
on W1 external at 7, 65, 200 and 1024 tokens. The split version
passed the unchanged oracle. Its mixed plan exercised both families.


WP6g passed 24 lit, 37 CUDA and 356 pytest cases with the optional
checkpoint skipped. WP8 passed the isolated five migration and one
stress cases after adding receipts. W3 internal, W4 external and W5
both sources passed all 20 targeted cases with the same log decoder.
WP7a first failed to build after accidentally dropping the mode
table reads. Restoring the four reads resolved that failure.


WP6f passed 24 lit, 37 CUDA and 354 pytest cases with the optional
checkpoint test skipped. The first WP8 transfer-format change passed
the five migration cases. An intermediate W4 run mixed a loaded
Python decoder with the newly built receipt layout and failed at
the layout check. The gate rebuilds and loads a single revision.


WP6e completed the full gate including migration, stress and W2–W5.
WP6f initially subtracted a reserve twice in the emitted pool layout.
After fixing the layout all lit cases passed. The first compiled
preissue revision spilled registers on shared_ext. The shared context
resolved that case. Synthetic and W3 exposed additional pressure.
D25 records the changes. Experimental outlining of a warp control
handler produced a rejected C7507 diagnostic. No diagnostic has
been suppressed. The earlier W1 non-stress grid passed 169 cases
before the final register changes. Rely on the commit gate for the
complete revision.


Two quiet targeted pytest runs ended before their summaries, during
the migration and secondary workload grids. The exact stalled device
states were not captured. The single ring allowed blocked w2 grants
to exclude a migrated w13 prerequisite. With phase-specific queues,
all five aggressive migration cases passed in a verbose rerun.

During WP6e the old lease decoder rejected the enlarged rows and the
first P1 oracle failed two cases as described in D22. The 61 layer
and mechanism cases passed on rerun. Forced stream initially logged
a spurious initial transition. Initialize the requested mode before
entering the executor. The controller test caught a stale idle update.
An absent optional shared dimension caused the compiler to fault
during overflow validation. Read that dimension as optional, as in
the chooser's pricing input. The emit test now checks the count
pointer passed to bootstrap. All 24 lit and 37 CUDA tests passed
on the targeted rerun.


WP6c passed the ten forced-activation comparisons, including both
controller counts. All 61 layer and mechanism cases also passed.

During WP6b a transitive include removal broke p13_workers. It now
includes its pool header directly. The first IR cleanup lost the
registry rejection for an invalid weight transfer. Binding it as a
chain parameter restored all 24 lit tests.

The initial WP4 and WP5 snapshots passed their test suites and failed
Ruff I001 on test_probe.py. After correcting the import group, both
passed the full gate. WP4 had 24 lit, 35 CUDA and 353 pytest passes.
WP5 had 24 lit, 36 CUDA and 354 pytest passes. Both skipped only the
checkpoint test for the same unset path.

WP1 and WP2 each passed 23 lit tests, 33 CUDA tests and 352 pytest
cases. The checkpoint test skipped because JQ_QWEN3_30B_A3B_PATH was
unset.

The initial E0 fragment sink discarded most of the accumulator and
ptxas reported C7511. Consuming all results removed that diagnostic
from the full sweep. The final probe allocates enough shared memory
to restrict residency to one CTA per SM.

WP3 development caught an implicit float assignment to the BF16 test
buffer and a FileCheck diagnostic missing MLIR type quotes. Both were
corrected. A preliminary ordering test exposed a precedence error in
an experimental packed key. That unused representation was discarded.
The live scheduler still uses the M5 queues until WP6. WP3 changes
only the live combine path and introduces the fragment primitives.

No tolerances changed.

## Experiments

| Study | Setup | Results | Observations |
|---|---|---|---|
| E0 | Controlled fragment and stream sweeps | [Tables](experiments/E0/results.md) | Service only |
| E1 | Same-device ABBA comparison | [Results](experiments/E1/results.md), [tuned configurations](experiments/E1/tuning.csv) | Independent reference run, per-case drift flags |
| E2 | Schedule changes on W1 and W5 | [Results](experiments/E2/results.md) | Paired controls use matched shapes. Mixed layout changes capacity |
| E3 | Production timestamp graphs and service probes | [Results](experiments/E3/results.md) | The first W5 page belongs to static work |
| E4 | Worker timelines and accounting | [Results](experiments/E4/results.md) | Signed residual retained. Hardware counters unavailable |
| E5 | Cost estimates against E1 and worker logs | [Results](experiments/E5/results.md), [step fits](experiments/E5/fits.md) | Uniform sample used for natural demand |
| E6 | Clean verification and graph diagnostics | [Results](experiments/E6/results.md) | Logging changes scheduling |

### Reproduction

Use the [benchmark protocol](../../docs/benchmarking.md). Keep the
report checkout separate. Run the commands below with a clean checkout
of 2115e37 as the working directory and its installed environment
active. Each worktree needs the pinned build dependencies and its own
Python environment. Use the same baseline interpreters and archived
Triton configurations. Assign absolute paths as shown, substituting
local roots. The empty verification worktree starts without build/.

```bash
export REPORT=/path/to/report-checkout/reports/m5.1
export JQ_RESULTS=/path/to/empty-results
export JQ_CACHE=/path/to/common-input-cache
export JQ_M5_TREE=/path/to/c24225e
export JQ_M5_ENV=/path/to/m5-venv
export JQ_VERIFY=/path/to/fresh-2115e37
export JQ_VERIFY_ENV=/path/to/verification-venv
export JQ_PLAN=/path/to/Jacquard_M5.1_remediation_plan.md
export OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=1
bash "$REPORT/experiments/run.sh"
python "$REPORT/experiments/audit.py" "$JQ_PLAN" "$JQ_RESULTS"
python "$REPORT/experiments/summary.py" "$JQ_RESULTS"
```

The driver runs sequentially on the selected device. During collection
the E1 comparison used device 1, the E2 diagnostics device 2, and the
fresh check, E3 control probe and counter permission check device 0.
The result files record device identities and source revisions.

| Study | Command relative to the report experiments directory | Inputs and output |
|---|---|---|
| E0 | bash E0/run.sh /tmp/m51 | See E0 below for the original collection revision |
| E1 | bash E1/run.sh | M5 and current admission, per-method rounds and clocks |
| E2 | bash E2/run.sh --workloads W1 W5 W2 W3 W4 | Graph interventions, trace and log observations shared with E3 through E6 |
| E3 | bash E3/service.sh and bash E3/run.sh | Final controller and cap probe, opening timestamps, plus separate WP2 reference below |
| E4 | bash E4/counters.sh and bash E4/run.sh | Permission probe, timelines and matched gaps |
| E5 | bash E5/calibrate.sh /tmp/m51cal and bash E5/run.sh | Collect the isolated profile in the WP10a environment, analyze the final predictions at 2115e37 |
| E6 | bash E6/run.sh | Fresh verification worktree and E2 cubin for disassembly |

The shared analysis scripts for E3 through E5 require the full set of
E1, E2, E3 service and E6 inputs. For offline analysis, copy experiments/
to a writable directory outside the repository. Copy check.log into that
directory and place the sibling results/ directory there as results/.
Use that directory as JQ_RESULTS. Run registers.py, results.py and
summary.py in order with JQ_RESULTS as their sole argument. This reads
the archived handler probes without requiring the cubins. The E0 table
in the measured checkout supplies the isolated fragment observations.
The summary script prints the two numerical sections and decisions
D42 and D43 separated by double at signs.
The [environment](env.txt), [probe menu](results/menu.md) and
[resource records](results/resources.csv) identify what was built.

### E0 service measurements

**Setup.** Build fd50fc4 with scripts/build.sh in an isolated environment.
Run `bash reports/m5.1/experiments/E0/run.sh /tmp/m51` at that clean
revision. Run the [analysis](experiments/E0/analyze.py) from the report
revision on /tmp/m51 with matplotlib installed. Each probe uses three
warmups and eleven measured cold launches per point. Each SM receives
one CTA. Rates use the latest end minus earliest start across CTAs.

**Results.** [Stream and packing](experiments/E0/p15_service.json),
[fragment samples](experiments/E0/p14_fragments.json),
[probe records](experiments/E0/menu.json) and [generated tables](experiments/E0/results.md).

![Cold stream saturation](experiments/E0/stream.png)

**Observations.** The all-SM stream exceeds the historical calibration.
The narrowest rows favor gather after charging one full pack, wider
rows can amortize it. Pairing and delegation warrant end-to-end tests.
Resource exclusions are recorded in the coverage table. See Deviations
for the limits of the measurements.

### E3 reference diagnosis

**Setup.** Install the clean c24225e worktree separately with
`scripts/build.sh`. In that environment, set `JQ_M5` to its root and
run `bash reports/m5.1/experiments/E3/reference.sh /tmp/m5-opening`
from the M5.1 tree. Use W1 internal routing, B=1, one random layer,
five warmups and fifteen traced invocations per configuration.

**Results.** [Generated table](experiments/E3/reference.md) and
[device timestamps](experiments/E3/reference.json). The three time
columns are in µs from the first x-ready marker. Last route uses the
latest handler end across all CTAs. The logits marker uses the first
observation after publication. Each timeline tuple holds start and end
in ns, dispatch cycles and total cycles.

**Observations.** D01 isolates a long unsplit MMA handler. Eight K
splits reduce its critical path while the number of queue jobs stays
fixed. These eager diagnostic invocations use a shorter trace buffer.
They cannot establish graph latency, nor the benefit of removing queues.

### E5 calibration

**Setup.** Use the clean WP10a checkout at 84a3b91, build with
`scripts/build.sh` and follow [the collection command](../../docs/calibration.md).
The first idle check rejected a busy device before any measurement.
All fifteen groups were then collected together on an idle H800.

**Results.** The [raw group records](experiments/E5/raw) contain their
commands and revision. The [step fits](experiments/E5/fits.md) include
the midpoint validation samples. Every step fit exceeds R² of 0.9.
All other groups report direct samples or quantiles. Interpolation
between table entries has no regression R².

**Observations.** Fragment measurements include the P14 reduction
sink. The opening grid uses repeated external choices and includes
worker waiting for the opening publications. These elapsed times
are used only for the opening. Isolated service prices use no
production chain intervals.

## Gap analysis

| Workload | Best graph / M5.1 | M5 / M5.1 | Slower points | Layer error | Worker error | Largest estimate most often |
|---|---:|---:|---:|---:|---:|---|
| W1 | 0.1361× | 5.295× | 60 | 72.6% | 67.1% | residual |
| W2 | 0.2609× | 9.387× | 60 | 58.7% | 43.2% | residual |
| W3 | 0.1299× | 6.722× | 60 | 72.8% | 69.5% | residual |
| W4 | 0.3051× | 10.004× | 60 | 38.1% | 41.7% | residual |
| W5 | 0.1670× | 5.279× | 60 | 71.5% | 51.7% | residual |

Speedups are geometric means. Layer error is median absolute relative
error across all 60 points. Worker error is the median of case medians
without a controller. The last column covers slower points only.

![Latency comparison](experiments/E1/summary.svg)

For W1 uniform at B=1, the bootstrap took
22.912 µs within a CTA. The first page
followed the earliest bootstrap by 23.232 µs.
There were 448 leases.
For W5 natural at B=1, the first static page was issued at
9.856 µs, 15.072 µs before counts.
[Opening data](experiments/E3/opening.csv) include all input sizes.

The calibrated choice put a single active frame on the default layout
and used the same packed token-major strategy across counts. A mixed
layout allows two frames and multiple row strategies. Holding the
mixed layout fixed, forcing its compute mode gives 1.0327× and 1.0744×
on W1 and W5. The layout comparison is much larger. This suggests
measuring concurrent fragment service and the cost of switching frames
before changing any individual controller threshold.

The [worker timelines](experiments/E4/results.md) and
[gap ledger](experiments/E4/gap.csv) distinguish the pricing error
from the baseline latency difference. The signed residual was the largest of the eight terms at
235 of 300 slower points. It includes intervals that the trace cannot attribute. A residual-dominated row
has an unresolved cause. Counter access failed with
[ERR_NVGPUCTRPERM](experiments/E4/counters.log). No DRAM or L2
traffic ratio is inferred from timestamps.

## Open issues

1. Calibrate concurrent frames, include launch and handoff costs in
   the candidate ranking, then repeat E5 and E1 with a new seed.
2. Separate packing latency from direct issue and measure the
   distributed scan and the descriptor transaction independently.
3. Extend automatic enumeration to paired entries. Compare at the same
   active capacity and measure each sharing direction at matched cuts.
4. Bound repeated movement of the oldest grant without losing the
   ability to move a later grant more than once. Test the resulting
   progress invariant under adversarial delivery.
5. Measure HBM reads and cache reuse by projection on a machine with
   counter access. Replace residual estimates only where the data
   support a more specific attribution.

## Acceptance

| Prompt §16.2 | Conclusion |
|---|---|
| Fifteen original issues | All have status and evidence above. Partial implementation is recorded under Final exceptions |
| Tests, determinism and deadlock stress | Clean gate passed with one optional checkpoint skip. No duplicate or missing leases in checked logs. The aggressive run is empirical evidence |
| Page loop | Source contract checked. The W1 external production instruction list is attached. Other cubins have no separate SASS audit |
| Retired mechanisms | Removed from the live path. See the exact grep output and explained matches in item 9 |
| Schedule | All paths documented and observed. Three singleton domains. Exhaustive nested coverage is unconfirmed |
| Progress and determinism | [Design](../../docs/design.md#progress-argument) covers P1–P6, ordered reduction and the fairness limitation |
| Evidence for choices | Cross-reference in item 12. Concurrent capacity and automatic pair selection remain incomplete |
| E0–E6 and reporting | All studies are included with setup, results and limitations. The gap ledger includes every slower point. This report is submitted after the checks below |

## Self-check

### 1. Guide identity

```console
$ cmp AGENTS.md CLAUDE.md
$ grep -A2 'A register mode may' AGENTS.md
    A register mode may assign per-warpgroup register caps by warpgroup index; the work
    a group executes is still determined only by its capabilities and the selection
    function.
```

The guides compare equal. Rule 15 includes all three added lines.

### 2. History through the measured revision

```console
$ git log --reverse --format='%h %an <%ae> | %cn <%ce> | %s' c24225e..HEAD
0cddf26 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [docs] archive the M5.1 plan and clarify register cap lookup
932208a Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [reports] isolate the M5 router critical path on W1
f81d245 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [lib] pipeline complete fragment windows and combine BF16 slots
fd50fc4 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [bench] measure fragment service and probe register regions
b0eddf7 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [lib] distribute opening work statically and build phase prefixes
6e14849 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [reports] record isolated fragment and stream measurements
3e73f3d Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [lib] order incoming leases and reserve windows before issue
e3803e9 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [lib] replace operand tickets with self-supplied expert chains
d525086 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [lib] distribute activation packing across the grid
c4c9691 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [runtime] record fragment phases and production timing endpoints
76bd325 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [lib] issue ready leases from two projection intervals
67d8dcc Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [lib] prime static and routed windows before worker selection
967d8b4 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [lib] delegate fragment supply to an eligible warp
311480b Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [lib] migrate priced suffixes and audit repeated transfers
77fcf41 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [lib] let MMA executors claim warp work between fragments
4996350 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [lib] execute token-major leases through both expert projections
06c5244 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [lib] execute shared operands with a coupled warpgroup pair
8d48950 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [compiler] validate executor menus with assembled handler probes
fe94188 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [compiler] encode projection costs and fragment windows in schedule v3
adcfd87 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [compiler] search calibrated windows and remove structural policy
84a3b91 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [bench] collect isolated fragment and phase service times
88db93f Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [compiler] price phase layouts with isolated service measurements
94599a5 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [lib] order ready fragments by lease and remove retired pool storage
2115e37 Junhui Peng <pengjh0111@hnu.edu.cn> | Junhui Peng <pengjh0111@hnu.edu.cn> | [tests] audit every stress launch and snapshot pending worker state
$ git log --format='%B' c24225e..HEAD | grep -i '^Co-authored-by:'
$ git log --format='%s' c24225e..HEAD | grep -vE '^\[[a-z]+\] [^.]+'
```

Both identity columns match the owner of c24225e. Both filters are empty. The enclosing report commit necessarily follows this transcript.

### 3. Per-commit gates

```console
$ git log --reverse --format='%h %b' c24225e..HEAD | grep -v '^$'
0cddf26 scripts/check.sh passed in 2724 seconds.
932208a scripts/check.sh passed in 2731 seconds.
f81d245 scripts/check.sh passed in 2716 seconds.
fd50fc4 scripts/check.sh passed in 2789 seconds.
b0eddf7 scripts/check.sh passed in 2726 seconds.
6e14849 scripts/check.sh passed in 2726 seconds.
3e73f3d scripts/check.sh passed in 2414 seconds.
e3803e9 scripts/check.sh passed in 1453 seconds.
d525086 scripts/check.sh passed in 1206 seconds.
c4c9691 scripts/check.sh passed in 1254 seconds.
76bd325 scripts/check.sh passed in 1391 seconds.
67d8dcc scripts/check.sh passed in 880 seconds.
967d8b4 scripts/check.sh passed in 1041 seconds.
311480b scripts/check.sh passed in 1348 seconds.
77fcf41 scripts/check.sh passed in 1783 seconds.
4996350 scripts/check.sh passed in 1797 seconds.
06c5244 scripts/check.sh passed in 1909 seconds.
8d48950 scripts/check.sh passed in 2207 seconds.
fe94188 scripts/check.sh passed in 2231 seconds.
adcfd87 scripts/check.sh passed in 1946 seconds.
84a3b91 scripts/check.sh passed in 1943 seconds.
88db93f scripts/check.sh passed in 1513 seconds.
94599a5 scripts/check.sh passed in 1537 seconds.
2115e37 scripts/check.sh passed in 1569 seconds.
```

The [commit ledger](#commits) includes the early gates and the enclosing report. The final source gate starts with the measured revision in [check.log](check.log).

### 4. Device constants

```console
$ git grep -nEi '\b(132|228|232448|65536|2619|1980|1830|3350|2039|3000|2[.]63e12|3[.]35e12|3[.]0e12)\b' -- compiler lib python runtime bench tests/lib tests/python tests/e2e ':!*.json' ':!*.csv'
compiler/lib/Support/Specs.cpp:47:        return int64_t(v * 65536 + 0.5);
compiler/lib/Support/Specs.cpp:50:        return i.getInt() * 65536;
tests/e2e/test_plan_matrix.py:189:        engine.set_runtime_schedule({"tables": {"strategy": table, "sigma": 65536}})
tests/e2e/test_plan_matrix.py:348:            engine.set_runtime_schedule({"tables": {"strategy": [entry], "sigma": 65536}})
tests/lib/test_expert.cu:47:  unsigned mode[132], changes;
```

The two Specs.cpp expressions convert to Q16 and the two sigma tests supply Q16 unity. The 132-word mode array is a four-word header and two 64-entry banks indexed by variant code in test_expert. Synthetic target documents, calibration records and lit fixtures are data inputs.

### 5. Warp indexing

```console
$ git grep -nE '(if|while) *\(.*(\b(warp|warpId|wg|groupId|warpgroup|warpGroup|group|wid)\b|threadIdx.x */ *(32|128|warpSize))|\b(warp|warpId|wg|groupId|warpgroup|warpGroup|wid) *(==|!=|<|>|\?)|threadIdx.x */ *(32|128)' -- compiler/lib/Emit lib/jq
compiler/lib/Emit/ObjectEmitter.cpp:262:      if (auto group = layout.getGroup())
lib/jq/common/debug.cuh:19:      out->warp = threadIdx.x / 32;
lib/jq/common/trace.cuh:46:                           uint16_t(threadIdx.x / 32),
lib/jq/l2/ctrl/bootstrap.cuh:161:        if (i < warp)
lib/jq/l2/ctrl/controller.cuh:164:    if (!warp) {
$ git grep -nE 'streamCaps\[group\]|groupMask&=|auto mask=rt' -- compiler/lib/Emit/WorkerLoop.h
compiler/lib/Emit/WorkerLoop.h:145:  auto mask=rt[C::masks+threadIdx.x/warpSize];
compiler/lib/Emit/WorkerLoop.h:258:    groupMask&=rt[C::masks+group*warpsPerGroup+w];
compiler/lib/Emit/WorkerLoop.h:259:  executor.execute(streamCaps[group],groupMask,mask,rt[C::spin],log);
```

ObjectEmitter reads a layout attribute. Debug and trace emit the current warp number. Bootstrap adds only the preceding warps' partial sums. The first warp finishes the CTA reduction of controller candidates. WorkerLoop looks up the cap and intersects the warp masks of a collective. Fragment supply elects the leading warp inside one selected item. None of these tests selects a job kind by warp number.

### 6. Prices, probes and policy

```console
$ git grep -nE 'CostModel::read|jq\.(calibration|policy|probes)"' -- compiler/lib
compiler/lib/Support/CostModel.cpp:15:Expected<CostModel> CostModel::read(StringRef path, const DeviceInfo &device) {
compiler/lib/Transforms/AttachSpecs.cpp:61:      module->setAttr("jq.probes", StringAttr::get(context, probes.getValue()));
compiler/lib/Transforms/AttachSpecs.cpp:65:    module->setAttr("jq.policy", *policyAttrs);
compiler/lib/Transforms/ChooseCapabilities.cpp:27:    auto path = module->getAttrOfType<StringAttr>("jq.probes");
compiler/lib/Transforms/ChooseCapabilities.cpp:294:    auto root = module->getAttrOfType<DictionaryAttr>("jq.policy");
compiler/lib/Transforms/ChooseCapabilities.cpp:354:    auto model = CostModel::read(calibration.getValue(), *device);
```

AttachSpecs stages YAML and paths. ChooseCapabilities is the only pass that consumes the policy values, requests CostModel::read and interprets register admissibility. The driver assembles the probes and checks the final cubin. The other passes lower the selected values.

### 7. One device scheduler

```console
$ git grep -nE '(struct (Bootstrap|Controller|LocalSet)|[[:space:]](create|select|decide|issue|build)\()' -- lib/jq/l2/ctrl lib/jq/l1
lib/jq/l1/lease_table.cuh:35:  __device__ bool issue(unsigned id, Word initial, unsigned owner) const {
lib/jq/l1/local_set.cuh:25:template <unsigned Capacity> struct LocalSet {
lib/jq/l1/local_set.cuh:74:  __device__ PendingLease select(unsigned limit, Ready ready, Prefetch prepare) {
lib/jq/l2/ctrl/bootstrap.cuh:99:struct Bootstrap {
lib/jq/l2/ctrl/bootstrap.cuh:112:    __device__ void issue() const {
lib/jq/l2/ctrl/bootstrap.cuh:196:  __device__ __noinline__ void build(const PhaseConfig &c, const unsigned *routeCounts) {
lib/jq/l2/ctrl/bootstrap.cuh:367:  __device__ Lease create(unsigned id) const {
lib/jq/l2/ctrl/controller.cuh:93:template <unsigned Workers> struct Controller {
lib/jq/l2/ctrl/controller.cuh:257:  __device__ unsigned decide(const Bootstrap &b, l1::LeaseTable table, Mailboxes mail,
lib/jq/l2/ctrl/controller.cuh:323:      decide(b, table, mail, params, hysteresis, log);
lib/jq/l2/ctrl/expert.cuh:130:  __device__ __forceinline__ Selection select(unsigned mask) {
lib/jq/l2/ctrl/expert.cuh:483:  // select(). One election covers the whole decision including shutdown.
lib/jq/l2/ctrl/expert.cuh:496:      return select(Threads >= threadsPerGroup ? mask : mask & ~chainMask);
lib/jq/l2/ctrl/issue.cuh:26:__device__ l1::PageWindow issue(l1::PagePool<Units> &pool, l1::LocalSet<Capacity> &pending,
lib/jq/l2/ctrl/worker.cuh:48:  __device__ __forceinline__ Selection select(unsigned mask, unsigned scan, Eligible ready) {
$ git grep -nE '^def (bootstrap|select|issue|decide|schedule)\(|^class (Bootstrap|LocalSet|Controller)\b' -- tests python bench
```

Bootstrap builds prefixes and decodes grants. The controller decides by CTA. Dispatch calls issue and LocalSet, then the executor uses the bounded queues. The property checks inspect device outputs. RuntimeTables estimates demand without reconstructing ownership.

### 8. Page loop

```console
$ nl -ba lib/jq/l2/mma/fragment.cuh | sed -n '109,147p'
   109	    static_assert(Depth > Inflight);
   110	    const bool leader = !half && threadIdx.x % threadsPerGroup < warpSize;
   111	    math.zero();
   112	    math.fence();
   113	    l0::wgmma_fence();
   114	    if constexpr (!Delegated)
   115	      if (leader)
   116	        prime(s, preissued, Depth);
   117	#pragma unroll 1
   118	    for (unsigned i = 0; i < pages; ++i) {
   119	      unsigned start;
   120	      if constexpr (Trace)
   121	        start = clock();
   122	      l0::mbar_wait_parity(full + slot(i), window.template phase<Depth>(i));
   123	      if constexpr (Trace) {
   124	        unsigned elapsed = clock() - start;
   125	        wait->total += elapsed;
   126	        if (!i)
   127	          wait->first = elapsed;
   128	      }
   129	      auto *w = address(i);
   130	      auto *a = resident ? resident + (first + i) * Shape::actBytes : w + Shape::weightBytes;
   131	      l0::fence_proxy_async_shared();
   132	      Shape::step(math, w, a, half);
   133	      l0::wgmma_wait<Inflight>();
   134	      math.fence();
   135	      if (i >= Inflight) {
   136	        retire<Shape::groups>(i - Inflight);
   137	        if constexpr (!Delegated)
   138	          if (leader && i - Inflight + Depth < pages)
   139	            refill(s, i - Inflight);
   140	      }
   141	    }
   142	    l0::wgmma_wait<0>();
   143	    math.fence();
   144	#pragma unroll
   145	    for (unsigned i = 1; i <= Inflight; ++i)
   146	      if (i <= pages)
   147	        retire<Shape::groups>(pages - i);
$ grep '^Interval ' "$JQ_RESULTS/E6/loops.sass"
Interval 0, 147 instructions
Interval 1, 619 instructions
Interval 2, 148 instructions
Interval 3, 525 instructions
Interval 4, 143 instructions
Interval 5, 716 instructions
Interval 6, 222 instructions
Interval 7, 680 instructions
Interval 8, 148 instructions
Interval 9, 636 instructions
$ grep -Ec '\b(ATOM|REDG|CALL|STG|LDG)(\.| )' "$JQ_RESULTS/E6/loops.sass"
0
```

[Instruction listing](experiments/E6/loops.sass) from the external W1 production cubin. [Extraction](experiments/E6/sass.py) finds the innermost backward branch enclosing each nonzero wait. A branch interval may contain code from alternate control-flow paths. Other entries and instrumented builds have not been individually disassembled.

| Lines | Operation in §5.4 |
|---|---|
| 109–113 | Assert depth, elect supplier, zero accumulators and fence once |
| 114–116 | Self supply fills remaining initial slots |
| 117–118 | Iterate relative page coordinates without unrolling |
| 119–121 | Start a local clock sample only for trace |
| 122 | Wait for combined full at the current parity |
| 123–128 | Accumulate local first and total waits in trace |
| 129–130 | Address weight and activation panels |
| 131 | Fence shared memory across the async proxy |
| 132 | Select the compile-time operand order and issue WGMMA. mma_step.cuh line 62 commits |
| 133–134 | Bound outstanding groups and fence the accumulator |
| 135–136 | Retire a consumed slot with one leader per warp |
| 137–141 | Refill in self mode after the empty phase, with a bounds check on the next page |
| 142–147 | Drain and retire the final slots |

Refill at lines 89–91 issues only the operand transfers at lines 36–48. Gather can read token indices to address input data. The inner loop has no scheduler read, queue, selection or lock. Dispatch checks global completion only after the local lease set and frame ring are empty (dispatch.cuh lines 161–169).

### 9. Retirement checks

```console
$ X='--exclude-dir=reports --exclude-dir=plan --exclude-dir=third_party --exclude-dir=build --exclude-dir=.git'
$ grep -rnE $X 'WorkKind::(wload|aload|permute)|\b(wload|aload)\b|Operands<|struct Window|\bhelp\(\)|ChainJob' .
./bench/probe/p7_l2.cu:47:struct Window {
$ grep -rnE $X 'permuteDone|packedMap|Strategy::permute' .
./compiler/lib/Emit/WorkerLoop.h:198:  data.packedMap=p.tmaps+C::maxWidth*(1+(C::sharedIntermediate>0));
./lib/jq/l2/ctrl/expert.cuh:55:  const CUtensorMap *packedMap = nullptr;
./lib/jq/l2/ctrl/expert.cuh:151:    auto dense = l.projection ? (isShared ? data.sharedHidden : data.hidden) : data.packedMap;
./tests/lib/test_expert.cu:96:  data.packedMap = s->maps + 2 + N;
$ grep -nE '\bdouble\b' lib/jq/l2/ctrl/*.cuh
$ grep -nE 'unsigned long long' lib/jq/l2/ctrl/bootstrap.cuh
$ grep -nE '\bunion\b' compiler/lib/Emit/WorkerLoop.h
113:  union {
```

P7 Window is an L2 retention probe argument. D12 kept parallel packing. The optional second grep finds the tensor map binding, its storage, the dense input lookup and the expert test binding. The only union overlaps the controller with expert state. The opening has independent storage. WP11 removed the unused pool header and its test.

### 10. Schema and actual values

```console
$ grep -nE 'def test_schedule_fields|compiled = schema|sorted\(fields' tests/python/test_schedule.py
7:def test_schedule_fields():
10:    compiled = schema()
12:    assert sorted(fields) == sorted(compiled["fields"])
```

test_schedule_fields compares every documented path with --print-schedule-schema. The [field table](experiments/E6/results.md#field-coverage) and [observed values](experiments/coverage.json) show whole-object coverage. Two observed objects need not exercise every possible nested scalar value.

### 11. Policy

```console
$ cat compiler/config/policy.yaml
debug: {timeout_ms: 2000, delay_ns: 0}
capabilities:
  trace_records: 8192
  code_budget: 2097152
  variant_budget: 4
  uniform_weight: 1
  zipf_weight: 1
  hot_weight: 1
```

timeout_ms and delay_ns control debugging. trace_records caps diagnostics. code_budget bounds estimated instruction bytes. variant_budget bounds the candidate count. uniform_weight, zipf_weight and hot_weight weight the three workload models. No policy key sets a device resource limit or a chosen tile shape.

### 12. Decision cross-reference

| Prompt clause | Measurement or choice | Decisions |
|---|---|---|
| 3.3 | Route attribution, form and reduction splits | D01, D38 |
| 3.4, 3.6 | Thread layout, prefixes and opening storage | D06, D07, D24 |
| 4.3, 4.4 | Lease minimum and down prefetch | D21, D38, D42 |
| 4.5 | Local set and order | D17, D40 |
| 5.2 | Page size, slot layout and barrier counts | D08, D11, D02 |
| 5.3 | Depth, preissue and number of successors | D09, D10, D24 |
| 5.5 | Supply technique | D13, D26, D43 |
| 5.6 | Item priority and idle polling | D29, D38, D40, D42 |
| 5.7 | Combine placement | D04 |
| 6.2 | Token position, width and both sharing forms | D03, D14, D16, D30, D31, D37, D43 |
| 6.3 | Group count and modes | D15, D29, D37, D43 |
| 6.4 | Pack crossover | D12, D19, D43 |
| 7.2 | Controller representation and settings | D23, D27, D38, D39, D42 |
| 9.1 | Search | D34, D36 |
| 9.2 | Probe cache | D32 |
| 11.1 | Timestamps | D07 |
| 14.2 | Eight provisional choices | D08–D15 |
| Unmarked implementation details | Probe attribution, intermediate cutover, trace, issue evidence, register liveness, receipts, table encoding, service samples and test instrumentation | D05, D18, D20, D22, D25, D28, D33, D35, D41 |

The Where lines identify unmarked subchoices within those entries.

### 13. Scope of deviations

The [final exceptions](#final-exceptions) supersede the status of intermediate experiments. Source, tests and experiment coverage were checked against the issue ledger. Completeness beyond those checks remains unconfirmed.

### 14. Reproduction

See [reproduction](#reproduction) for each revision and command. The joins check clean stamps, identical seeds, the device UUID, matching layers and compulsory traffic. Timing tables can be regenerated from the archived inputs. New runs will include hardware variation.

### 15. Boundary

```console
$ git grep -nEi '\b(ep|expert.parallel(ism)?|nccl|nvshmem|all.to.all)\b' -- compiler lib python runtime bench ':!*.json'
python/jacquard/frontend/importer.py:37:def to_graph_ir(ep: ExportedProgram, buckets: Sequence[int]) -> str:
python/jacquard/frontend/importer.py:39:    signature = {item.arg.name: item for item in ep.graph_signature.input_specs}
python/jacquard/frontend/importer.py:58:    for node in ep.graph.nodes:
$ grep -nE 'void build\(|Lease create\(' lib/jq/l2/ctrl/bootstrap.cuh
196:  __device__ __noinline__ void build(const PhaseConfig &c, const unsigned *routeCounts) {
367:  __device__ Lease create(unsigned id) const {
```

The three importer matches refer to the PyTorch ExportedProgram. The sole lease decoder uses the prefixes built from routeCounts. No inter-device path was found.

### 16. Plans

```console
$ git diff --exit-code c24225e HEAD -- 'docs/plan/*_v3.md' 'docs/plan/*_v4.md'
$ cmp "$JQ_PLAN" docs/plan/m5.1_plan.md
```

Both checks returned zero.

### 17. Issue and acceptance ledgers

See the [15 issues](#prompt-5-issue-ledger) and [§16.2 conclusions](#acceptance).

## Commits

| Package | Subject | Gate |
|---|---|---|
| WP1 | [docs] archive the M5.1 plan and clarify register cap lookup | Passed 0cddf26 in 2724 s |
| WP2 | [reports] isolate the M5 router critical path on W1 | Passed 932208a in 2731 s |
| WP3 | [lib] pipeline complete fragment windows and combine BF16 slots | Passed f81d245 in 2716 s |
| WP4a | [bench] measure fragment service and probe register regions | Passed fd50fc4 in 2789 s |
| WP5a | [lib] distribute opening work statically and build phase prefixes | Passed b0eddf7 in 2726 s |
| WP4b | [reports] record isolated fragment and stream measurements | Passed 6e14849 in 2726 s |
| WP6a | [lib] order incoming leases and reserve windows before issue | Passed 3e73f3d in 2414 s |
| WP6b | [lib] replace operand tickets with self-supplied expert chains | Passed e3803e9 in 1453 s |
| WP6c | [lib] distribute activation packing across the grid | Passed d525086 in 1206 s |
| WP6d | [runtime] record fragment phases and production timing endpoints | Passed c4c9691 in 1254 s |
| WP6e | [lib] issue ready leases from two projection intervals | Passed 76bd325 in 1391 s |
| WP6f | [lib] prime static and routed windows before worker selection | Passed 67d8dcc in 880 s |
| WP6g | [lib] delegate fragment supply to an eligible warp | Passed 967d8b4 in 1041 s |
| WP8 | [lib] migrate priced suffixes and audit repeated transfers | Passed 311480b in 1348 s |
| WP7a | [lib] let MMA executors claim warp work between fragments | Passed 77fcf41 in 1783 s |
| WP7b | [lib] execute token-major leases through both expert projections | Passed 4996350 in 1797 s |
| WP7c | [lib] execute shared operands with a coupled warpgroup pair | Passed 06c5244 in 1909 s |
| WP9a | [compiler] validate executor menus with assembled handler probes | Passed 8d48950 in 2207 s |
| WP9b | [compiler] encode projection costs and fragment windows in schedule v3 | Passed fe94188 in 2231 s |
| WP9c | [compiler] search calibrated windows and remove structural policy | Passed adcfd87 in 1946 s |
| WP10a | [bench] collect isolated fragment and phase service times | Passed 84a3b91 in 1943 s |
| WP10b | [compiler] price phase layouts with isolated service measurements | Passed 88db93f in 1513 s |
| WP11 | [lib] order ready fragments by lease and remove retired pool storage | Passed 94599a5 in 1537 s |
| WP12 | [tests] audit every stress launch and snapshot pending worker state | Passed 2115e37 in 1569 s |
| WP13 | [reports] compare M5.1 graphs and audit scheduling claims | Gate passed before commit. Duration in the commit body |
