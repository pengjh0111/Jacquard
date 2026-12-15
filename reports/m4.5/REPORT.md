# M4.5 execution framework report

## Summary

Work in progress from M4 at `27c3cf2`. This milestone covers the operand
pipeline, routing, planning, widths, spills and resource isolation.

## Implemented items

| Work package | Prompt section | Implementation | Status |
|---|---|---|---|
| 1 | 0, 1.2, 16 | Agent rules, evidence and [comparison protocol](../../docs/benchmarking.md) | partial |
| 2 | 14.1, 14.4, 19.1 | Split operand waits, ablations and release measurement | in progress |

## Decisions

- M4.5-D01 Source evidence
  - Where: Prompt 3 §0 and WP1, reports/m4.5/REPORT.md
  - Options: Wait for original reviews or proceed from the supplied prompt and audited releases with owner approval
  - Choice: Use the second option. Leave the missing originals unmodified and unrepresented.
  - Evidence: The owner confirmed this scope. The baseline is 27c3cf2. No measurement.
  - Impact: M5 can use the implementation and measurements. References to the reviews rely on the excerpts in Prompt 3.
  - Commit: 73d932b

- M4.5-D02 Comparison admission
  - Where: Prompt 3 §§1.2 and 16.7, docs/benchmarking.md
  - Options: Interpret rule 4 as excluding all checks or apply the specific comparison requirement
  - Choice: Apply rule 14 to compared methods and keep independent calibration and ablations free of extra reference checks.
  - Evidence: The comparison requires the same input layout and an admission result. No measurement.
  - Impact: M5 can reuse the same admission and timing procedure for synthesized schedules.
  - Commit: 73d932b

- M4.5-D03 Operand wait and fill denominators
  - Where: §§14.1, 18.1 WP2, bench/jqbench/trace.py and lib/jq/common/trace.cuh
  - Options: Use only the leader or pool the four warp cycle counts within a group
  - Choice: Sum elapsed command cycles across all four warps of each busy group, excluding nested move records and END. Divide the combined weight and activation waits by that sum before taking the median. Count useful positions on routed step records. Timestamp entry before barrier initialization.
  - Evidence: test_trace checks both wait classes and the cycle bound. Including a nested handoff twice inflates the denominator.
  - Impact: M5 can reuse per-group fractions and routed fill. The sum of separate medians can differ from the median of sums.
  - Commit: 37c412b

- M4.5-D04 Historical comparisons
  - Where: §§14.4, 16, 19.1, experiments/e1_latency and bench/jqbench/ablate.py
  - Options: Modify the historical kernels or use isolated unmodified worktrees
  - Choice: Use the tagged commit in each clean tree with the common timing driver. Generate identical inputs by the same deterministic seeds in each release. Check output at 8 and 64 tokens before measurements.
  - Evidence: The old trace format lacks separate activation and weight counters. M1.5 covers buckets through 256. No measurement yet.
  - Impact: M5 can reuse the common graph boundary. Historical comparisons stop at the last supported bucket.
  - Commit: 37c412b

- M4.5-D05 Page retirement
  - Where: §3 and §18.1 WP3, RoleLoops.h and mma_step.cuh
  - Options: Track outstanding descriptors or use an independent release cursor per ring
  - Choice: Use one group per page and FIFO release cursors. Start E3 with one in flight and two activation slots. Reject a streaming depth that cannot issue the next page.
  - Evidence: test_ring and test_mma_step passed on device. The two-group alternative requires three slots. E3 compares the feasible depths.
  - Impact: M5 sets kernel.mma_inflight and the two depths. Overlapping epilogues would need another accumulator bank and remains an M6 candidate.
  - Commit: 37fb679

- M4.5-D06 Step measurement
  - Where: §§3 and 13.1, bench/probe/p10_step.cu
  - Options: Time one long run or estimate the slope and intercept of two different lengths
  - Choice: Use 8 and 64 resident pages and retain signed intercepts and both raw duration summaries for each group count.
  - Evidence: A single length conflates command setup and steady state. E5 compares this fit with the M4 measurement.
  - Impact: M5 can use separate command and per-page estimates. A production fit still needs actual memory traffic.
  - Commit: 37fb679

- M4.5-D07 Activation completion
  - Where: §4.1, lib/jq/l2/mem/gather_rows.cuh and RoleLoops.h
  - Options: A producer fence or a consumer fence after observing all arrivals
  - Choice: Each issuing lane contributes one deferred arrival. After the full wait, every consumer fences the async proxy before its first matrix access.
  - Evidence: The PTX proxy and arrive-on ordering rules in Operand retirement and test_gather_rows. Producer return does not establish completion.
  - Impact: M5 can vary the number of activation slots without changing visibility or adding waits on the issuer.
  - Commit: 6c4e5d6

- M4.5-D08 Joint ring choice
  - Where: §4.2, ObjectLowering.cpp and CostModel.cpp
  - Options: Pick the depths separately or score feasible tuples in the shared budget
  - Choice: Enumerate activation depths two and three alongside all admissible page widths and weight depths. Prefer higher calibrated stream rate, breaking ties by smaller total storage.
  - Evidence: E3 WP3 showed over 77 percent median operand wait at 256 tokens with natural routing. The stream table measures weight bandwidth only. TestCostModel checks the selection.
  - Impact: M5 replaces the score and supplies both depths independently. E3 compares forced activation depths before freezing defaults.
  - Commit: 6c4e5d6

- M4.5-D09 Workspace tensor maps
  - Where: §4.3, runtime/csrc/tma.cpp, ObjectEmitter.cpp and lib/jq/l2/mem/tma_rows.cuh
  - Options: Read a fixed full width across adjacent experts, or bound each transfer by its live CSR span
  - Choice: Create one bank per hidden matrix shared across all layers and buckets. Index by live rows. A partial transfer explicitly clears the suffix, with all lanes contributing to the full barrier. Keep hardware out-of-bounds fill at the matrix boundary.
  - Evidence: [CUDA tensor map encoding](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html) fixes boxDim in the descriptor. Arbitrary interior tails have no tensor boundary, and the next expert can still be writing. test_tma_rows exercises both boundaries.
  - Impact: M5 can use any supported N without changing descriptor ownership. The storage cost is one map per possible live length per matrix.
  - Commit: 9e7c534

- M4.5-D10 Resident activation lifetime
  - Where: §§4.4–4.5, plan_lines.cuh and RoleLoops.h
  - Options: Keep per-page credits or use one full and one empty barrier per resident block
  - Choice: Publish one deferred arrival per issuing lane per page. Alternate parity between adjacent spans. Set ActReuse on following commands for the same CSR offset and ActRelease on the final consumer. Keep independent storage per projection and activation group.
  - Evidence: test_ring exercises paired phase reuse. test_resident_activation compares both resident projections to streaming at matching geometry. E3 WP4 motivates testing reuse at fixed depth.
  - Impact: M5 can choose kernel.act.mode separately for both lines. The block allocation never shrinks streaming rings.
  - Commit: 1c53cd5

- M4.5-D11 Explicit geometry overrides
  - Where: §§4.5 and 18, policy.yaml and ObjectLowering.cpp
  - Options: Force one geometry from multiple thresholds or expose direct overrides
  - Choice: Use zero for automatic kernel.pair and kernel.depth in this transitional policy. Preserve per-line streaming until E3. Validate the total after selection.
  - Evidence: test_resident_activation holds both depths and pairing fixed. No measured default decision yet.
  - Impact: WP14 moves explicit settings to the schedule. M5 replaces the automatic rules.
  - Commit: 1c53cd5

- M4.5-D12 Router error envelope
  - Where: §§5.1–5.2, python/jacquard/reference.py and tests/checks.py
  - Options: Use the worst legal FP32 depth or specialize by actual split count
  - Choice: Support both via one expression for the longest contribution path. Use the common H upper bound for cross-schedule tests and specify the actual count for the D42 replay. Compute extremal probabilities and include conservative FP32 arithmetic slack.
  - Evidence: test_router_rounding_boundary and test_internal. The path and softmax bounds are derived in Router arithmetic and conformance.
  - Impact: M5 may change splits with a consistent set and weight test. It must keep the fixed order inside a schedule.
  - Commit: c5d809c

- M4.5-D13 Router splits after page selection
  - Where: §5.3, ObjectLowering.cpp and WarpToSched.cpp
  - Options: Pick a fixed panel count or the largest legal split factor under a ceiling
  - Choice: Choose the largest divisor of H / page_k up to eight unless overridden. Use one for GEMV. Bound queue storage before selecting the page and allocate logits from the actual maximum.
  - Evidence: The original forced single panel excludes wider expert pages. E3 measures this change. The production prologue calibration follows in WP22.
  - Impact: M5 replaces prologue.router.form and splits. The divisor check still applies.
  - Commit: c5d809c

- M4.5-D14 Select ownership and ordering
  - Where: §§5.4 and 12.1, WarpToSched.cpp and topk_select.cuh
  - Options: Alternate compute groups or place the units on group zero in each owner CTA
  - Choice: Schedule the router before selection and shared work. Put selection on group zero. Assign one warp to each token in strides of four. Only rank zero exports replica outputs. Load four adjacent experts when aligned.
  - Evidence: test_topk_select checks ordered cancellation, ties and both placements. A single group can publish the completion of a multi-unit replica with no extra join. E2 measures the resulting IDs timeline.
  - Impact: M5 can change the owner table. In particular the router and SELECT must precede any shared command that needs planning.
  - Commit: ede1fde

- M4.5-D15 Activation warp ownership
  - Where: §4.2, RoleLoops.h and ObjectLowering.cpp
  - Options: Partition rings or split K panels within every page
  - Choice: Assign whole rings modulo the number of activation warps. Keep one issuing warp per ring. Pairing can leave a second warp with no independent ring.
  - Evidence: test_pipeline_depth forces two warps. This preserves the per-slot arrival count and supports a one-panel page. E3 tests forced counts.
  - Impact: M5 sets kernel.act.warps. The assignment never needs a cross-warp barrier inside a page.
  - Commit: ede1fde

- M4.5-D16 Planning participants and ID storage
  - Where: §6, plan_lines.cuh and RoleLoops.h
  - Options: Use control plus auxiliary or all four producer warps. Allocate a second pair array or reuse its two half words.
  - Choice: Use four warps after router fills. Barrier 5 joins only producers. The CTA barrier is 0 and compute groups use 1 through 3. Stage each global int4 once with zero padding. Each staged ID and scattered CSR index occupy distinct half words until expansion after the scatter barrier. Reject an expert or pair domain beyond 16 bits.
  - Evidence: test_plan_lines checks stable CSR for four distributions. The second activation warp can also be a planner. One full extra ID array would double the largest CSR allocation. E2 and E3 measure planning time. The two-warp alternative was not benchmarked.
  - Impact: M5 can reuse four-way scans and O(E) active block prefixes for cost prefix sums. Static shared fills wait until planning returns.
  - Commit: e1e3f7a

- M4.5-D17 Parallel command publication
  - Where: §6, commands.cuh and plan_lines.cuh
  - Options: Use an expert per lane for writes or a warp per compute group with concurrent writes within expert ranges
  - Choice: Use one warp per group. Intersect expert ranges by ballot, then use lane prefixes to publish consecutive commands and matching fills. A single release advances each tail after a warp rendezvous.
  - Evidence: The detached comparison uses the unmodified 27c3cf2 planner and compares full command and fill arrays. Consecutive writes distribute a single hot expert across lanes.
  - Impact: M5 can replace interval boundaries independently of publication and CSR. No host partition function is retained.
  - Commit: e1e3f7a

- M4.5-D18 Width representation and final blocks
  - Where: §7.1–7.2, Geometry.h and plan_lines.cuh
  - Options: One width set per kernel or per contract. Spread the remainder evenly or leave it last.
  - Choice: Share a sorted set per kernel. Tag commands with N/8 and encode membership in a 32-bit mask. Keep the final short block and use its own width for fit. M5 replaces the initial power-of-two set and uniform default.
  - Evidence: test_tail_width runs widths 8, 24 and 40 and checks identical output on 47 tokens. A common set keeps both lines and their paired readers aligned.
  - Impact: M5 chooses widths and blocks without changing CSR order or the event target.
  - Commit: 2d66a7e

- M4.5-D19 Dispatch measurement
  - Where: §13.1, jqcalibrate.dispatch and trace.cuh
  - Options: Subtract two whole command costs or time the production dispatch directly
  - Choice: Measure cycles from command start to the selected RUN handler, with the same active width on a fixed all-same distribution. Include trace entry instrumentation, exclude queue acquisition. Measure code bytes from cuobjdump.
  - Evidence: The old independent handler estimates missed actual inlined code. E5 measures the new interval with one through six compiled widths.
  - Impact: M5 can use the measured entry penalty. The grid does not isolate the effect of occupancy or instruction fetch.
  - Commit: 2d66a7e

- M4.5-D20 Production calibration boundary
  - Where: §§3 and 13, calibration and docs/calibration.md
  - Options: Reuse the old schema number or require a new version
  - Choice: Use schema 2 for the new step and dispatch fields. Preserve the other seven groups pending WP27. The dispatch observation fixes the maximum and active width to avoid changing the work in each sample.
  - Evidence: E5 and tests/lit/specs/calibration.mlir check the change to the step and dispatch grids and schema rejection.
  - Impact: M5 will consume per-width and command costs. There is no extrapolated handler budget.
  - Commit: b802b69

- M4.5-D21 Producer register budget
  - Where: §7.3, policy.yaml, driver.py
  - Options: Restructure the command path at 40 producer registers or shift the warpgroup register boundary while preserving the accumulator limit
  - Choice: The rule reserves 128 registers per producer thread. Round the initial allocation down to a whole register quantum per thread before redistributing it, giving 184 compute registers with two groups. Keep all widths and both state counts. Parse each entry's assembler report into the manifest and check all unmodified builds.
  - Evidence: E4 register sweep and test_internal, test_external. With the four-warp planner each producer executes both queue management and planning. An initial 128/192 test stalled despite zero spills. It requested 512 registers across three threads with an initial allocation of 168 each. The corrected 128/184 split retains the full accumulator and a reserve of 56.
  - Impact: M5 sets both register budgets. It can check spills without relying on a source-level estimate.
  - Commit: d3ba38b

- M4.5-D22 Shared storage after geometry selection
  - Where: §8, ObjectLowering.cpp and Geometry.h
  - Options: Reserve before ring selection or charge optional objects to the residual budget
  - Choice: Keep the selected geometry. Charge resident activations, seeds and receivers together. Default to no reservation. A local or remote transfer needs one receive slot per group. Other cuts can send directly through the global workspace.
  - Evidence: The cuts lit test rejects a missing slot and an overcommitted ring prefix. The paired external test exercises global exchange without a receiver allocation.
  - Impact: M5 assigns available bytes among these three uses. It must request storage for local delivery explicitly.
  - Commit: this change

- M4.5-D23 Paired cut coordinates
  - Where: §8, plan_lines.cuh and partial.cuh
  - Options: Make each row a separate partition or move a pair together across each boundary
  - Choice: Partition the common activation page interval once. Both partners use the same K slice and distinct weight rows, seed slots and transfer indices. One logical worker owns both rows.
  - Evidence: test_forced_external and test_forced_internal cover paired ring prefixes and drops. They retain the configured widths and depth.
  - Impact: M5 can use the same worker coordinate for cost partitioning. The paired seed charges both rows.
  - Commit: this change

## Deviations

- §0 and WP1. The workspace supplied Jacquard_prompt_3.md without the two
  original acceptance and lowering reviews. The owner explicitly authorized
  proceeding from Prompt 3 and the existing [M3](../m3/REPORT.md) and
  [M4](../m4/REPORT.md) reports. There are no reconstructed copies in
  docs/reviews. See M4.5-D01.
- §§0, 1.1, 18. The prompt moves execution of scheduling decisions ahead of
  the synthesis algorithm described in plan v3 §§6–8 and TODO v3 §5. WP14
  introduces the schedule after this milestone. Until then Geometry and
  policy carry its fields. M5 replaces the rules for choosing them.

- §§14.1 and 19.1. The M4 clock origin available before WP2 is the first
  x_ready marker. Only new traces include an entry marker. Historical records
  cannot split operand waits. M1.5 lacks buckets 512 and 1024. See M4.5-D03
  and M4.5-D04. WP2 uses the existing release routing checks before the new
  oracle in WP7. Comparison runs use identical seeded generators in isolated
  trees. The cross-framework comparison in M4.6 uses shared input files.

- §§3, 4.2 and 9.2. WP3 raises the activation depth one package early.
  A one-slot streaming ring cannot issue the second page before the first
  slot retires. The cumulative E3 change includes that resource difference.
  The K comparison must hold activation depth at three or more. See M4.5-D05.

- §4.3. A single immutable tiled descriptor cannot encode every N or
  zero-fill at an interior expert boundary. The activation bank in
  KernelParams.tmaps is shared across layers and buckets. Transfers use
  box height len for partial blocks with explicit shared zero fill. One
  map per length also covers shared hidden states. See M4.5-D09.

- §5.2. Internal checks now use the membership and probability intervals
  described in M4.5-D12. Expert tolerances and the external path are intact.
  The final prologue calibration is ordered after this temporary rule in
  §18. The split ceiling uses the explicit option in §5.3 pending E3.

- §6. The two passes use an expert overlap ballot and per-batch publication prefixes instead of materializing a count per expert. Static router fills finish before planning. Shared work follows the rendezvous to avoid waiting for a combine target that the planner has not published. The two-warp alternative and its pause time were not measured. See M4.5-D16 and M4.5-D17.

- WP11. The initial gate stopped during pytest. The 128/192 smoke launch timed out. The corrected allocation is recorded in the producer budget decision.

- §8. The prior forced tests implicitly narrowed the maximum width and changed pairing. They now specify a fitting geometry and request one receive slot where needed. The original routing distributions and numerical assertions remain. Paired prefixes store one page per partner and use two weight rows for one activation stream. See M4.5-D22 and M4.5-D23.

## Process

The gate for each commit is `scripts/check.sh`. The commit body retains the
elapsed time. Each work package ends with a push to main.

## Test results

The previous internal route check allowed two threshold ulps and a weight
tolerance of 1% relative plus 0.0001 absolute. The new check uses the
extremal rounded logits, stable set membership and per-weight intervals in
M4.5-D12. Both versions feed the returned routes to the expert reference.
BF16 and FP16 expert relative tolerances remain 0.01 and 0.002 with the
same absolute scale based on the maximum reference magnitude.

## Experiments

### E1. Default latency

### E2. Prologue and planning

### E3. Cumulative and single changes

### E4. Code and resources

### E5. Calibration changes

## Open issues

- The source reviews remain unavailable. Their status is recorded under Deviations.
