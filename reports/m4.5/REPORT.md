# M4.5 execution framework report

## Summary

From M4 at 27c3cf2 to WP12 at 3c2223f the natural median improves in
every W1 bucket. Four of six comparable buckets at B≥8 beat M1.5.
The B=1, planning and operand wait targets remain open. All default
entries have zero spills. The migration comparison found no mismatches.

## Implemented items

| Work package | Prompt section | Implementation | Status |
|---|---|---|---|
| 1 | 0, 1.2, 16 | Agent rules, evidence and [comparison protocol](../../docs/benchmarking.md) | partial |
| 2 | 14.1, 14.4, 19.1 | Split operand waits, ablations and release measurement | E1–E3 |
| 3 | 3 | FIFO retirement and pipelined P10 | tested |
| 4–6 | 4 | Async gather, CSR TMA, resident and paired streams | tested |
| 7–8 | 5 | Router oracle, split selection, compute SELECT | latency missed |
| 9 | 6 | Producer group planning and migration | latency missed |
| 10 | 7.1–2, 13 | Width table, fit, production dispatch | tested |
| 11 | 7.3 | Register allocation and driver evidence | zero spills |
| 12 | 8 | Residual storage and paired ownership | tested |
| 13 | 19.1 | Experiments and acceptance audit | partial |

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
  - Commit: 3c2223f

- M4.5-D23 Paired cut coordinates
  - Where: §8, plan_lines.cuh and partial.cuh
  - Options: Make each row a separate partition or move a pair together across each boundary
  - Choice: Partition the common activation page interval once. Both partners use the same K slice and distinct weight rows, seed slots and transfer indices. One logical worker owns both rows.
  - Evidence: test_forced_external and test_forced_internal cover paired ring prefixes and drops. They retain the configured widths and depth.
  - Impact: M5 can use the same worker coordinate for cost partitioning. The paired seed charges both rows.
  - Commit: 3c2223f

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

- §§3–8, 19.1. The E1 and E2 latency and wait misses are itemized below.
  The original M1.5 does not cover 512 or 1024. E1 rounds were separated
  in time. E3 uses cumulative revisions for irreversible changes and
  separately fitted geometry for optional storage. The default multi-bucket
  build rejects the ring and local receive allocations in mechanisms.jsonl.
  Separate credit and ownership timing remains unavailable. SELECT owner
  alternatives were not timed separately. E4 dispatch uses the width-count
  calibration. Register sweeps are compile-only.

## Process

The gate for each commit is `scripts/check.sh`. The commit body retains the
elapsed time. Each work package ends with a push to main.

| WP | Commit | Gate | Seconds |
|---|---|---|---|
| 01 | 73d932b | pass | 245 |
| 02 | 37c412b | pass | 234 |
| 03 | 37fb679 | pass | 271 |
| 04 | 6c4e5d6 | pass | 282 |
| 05 | 9e7c534 | pass | 246 |
| 06 | 1c53cd5 | pass | 257 |
| 07 | c5d809c | pass | 266 |
| 08 | ede1fde | pass | 308 |
| 09 | e1e3f7a | pass | 296 |
| 10 | 2d66a7e | pass | 442 |
| 10b | b802b69 | pass | 365 |
| 11 | d3ba38b | pass | 355 |
| 12 | 3c2223f | pass | 388 |
| 13 | [reports] document M4.5 execution results and acceptance gaps | pass required before commit | see commit body |

The two WP10 commits were pushed together. See `git log --format='%h %s %b' 27c3cf2..HEAD`
for the report commit's own gate. The separate clean WP12 check took 435 s.

## Test results

The previous internal route check allowed two threshold ulps and a weight
tolerance of 1% relative plus 0.0001 absolute. The new check uses the
extremal rounded logits, stable set membership and per-weight intervals in
M4.5-D12. Both versions feed the returned routes to the expert reference.
BF16 and FP16 expert relative tolerances remain 0.01 and 0.002 with the
same absolute scale based on the maximum reference magnitude.

The [clean gate](check.log) passed 26 lit, 25 CUDA and 204 pytest cases
with no failures. The sole skip was test_qwen3_checkpoint because
JQ_QWEN3_30B_A3B_PATH was unset. WP8 initially failed verification when
two activation warps removed the auxiliary role. Correcting the role
count fixed the failure. WP11's interrupted attempt is recorded above.

Run `"$drivers/router_boundary/run.sh"` at c5d809c. In router_boundary.json,
token 954 expert 6 at both 1000 and 1024 tokens gives 13.875 for two
and four panels versus 13.9375 rounded from double. The difference is
one BF16 ulp. Both set and probability checks pass for every token.
Run `"$drivers/plan_migration/run.sh"` at e1e3f7a. The 40 rows of
plan_migration.json all report zero mismatched workers.

## Experiments

Set drivers to the absolute reports/m4.5/experiments directory and export
JQ_RESULTS to an empty external directory. See [environment](env.txt).
Run `reports/m4.5/experiments/tables/run.sh` to reproduce the tables
from the archived inputs.

### E1. Default latency

How does the default compare with the three releases? Use the E1 driver from
this report in each clean release worktree with its own installed package.

```sh
JQ_BENCH_DEVICE=1 "$drivers/e1_latency/run.sh" --out "$JQ_RESULTS/$tag$round.json"
```

Tags m15, m3, m4 and m45 identify 422210a, ea22206, 27c3cf2 and 3c2223f.
Round a follows that order, b reverses it, c repeats the full forward sweep.
All use the same H800 UUID. Each row pools the 50 samples from each of a and b
after five warmups with graph replay and rotating layers. The final columns
use the mean of the two M4.5 traffic floors and separate ten-call traces from
profile.jsonl. Wait is the median across busy groups of combined operand
cycles divided by command cycles. Separate medians need not add up.
Times are in µs. The second table lists all changes above 3% and the independent
repeat. The repeat never replaces a slow result.


| Route | B | M1.5 | M3 | M4 | M4.5 | vs M1.5 | SoL × | Wait | Weight | Act |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| natural | 1 | 90.01 | 60.27 | 58.97 | 53.73 | -40.3% | 2.15 | 55.7% | 45.9% | 10.5% |
| natural | 2 | 120.25 | 99.74 | 90.82 | 76.50 | -36.4% | 1.64 | 56.6% | 45.8% | 10.2% |
| natural | 4 | 174.66 | 170.25 | 155.67 | 121.23 | -30.6% | 1.32 | 63.2% | 53.7% | 9.8% |
| natural | 8 | 265.87 | 416.33 | 403.53 | 198.65 | -25.3% | 1.25 | 67.9% | 57.3% | 10.3% |
| natural | 16 | 418.20 | 721.78 | 700.50 | 335.81 | -19.7% | 1.30 | 66.3% | 55.4% | 10.7% |
| natural | 32 | 534.64 | 961.14 | 896.40 | 456.56 | -14.6% | 1.31 | 62.7% | 49.5% | 13.1% |
| natural | 64 | 588.02 | 1377.25 | 1172.72 | 623.84 | +6.1% | 1.59 | 72.5% | 56.6% | 16.1% |
| natural | 128 | 619.37 | 1201.90 | 1095.98 | 649.12 | +4.8% | 1.63 | 67.7% | 63.0% | 4.8% |
| natural | 256 | 874.79 | 1731.66 | 1612.66 | 832.26 | -4.9% | 2.09 | 62.1% | 55.6% | 6.1% |
| natural | 512 | — | 2138.84 | 2025.67 | 1479.90 | — | 3.71 | 56.5% | 45.1% | 10.3% |
| natural | 1024 | — | 2821.79 | 2733.44 | 2375.63 | — | 5.93 | 56.7% | 12.6% | 38.8% |
| uniform | 1 | 74.90 | 55.04 | 53.10 | 45.58 | -39.1% | 1.83 | 67.4% | 54.6% | 12.4% |
| uniform | 2 | 127.31 | 89.94 | 80.00 | 70.40 | -44.7% | 1.42 | 57.2% | 45.6% | 12.0% |
| uniform | 4 | 177.50 | 158.13 | 141.33 | 117.48 | -33.8% | 1.26 | 67.5% | 55.8% | 11.7% |
| uniform | 8 | 265.92 | 263.73 | 233.45 | 186.42 | -29.9% | 1.18 | 67.8% | 56.1% | 11.3% |
| uniform | 16 | 424.68 | 472.14 | 378.58 | 319.48 | -24.8% | 1.25 | 67.5% | 56.1% | 11.2% |
| uniform | 32 | 517.51 | 616.98 | 532.66 | 444.88 | -14.0% | 1.30 | 62.1% | 48.7% | 13.4% |
| uniform | 64 | 574.48 | 983.84 | 782.17 | 622.91 | +8.4% | 1.60 | 72.8% | 54.2% | 19.1% |
| uniform | 128 | 635.17 | 970.96 | 752.65 | 695.12 | +9.4% | 1.75 | 67.2% | 61.9% | 5.2% |
| uniform | 256 | 909.02 | 1702.88 | 1543.18 | 905.14 | -0.4% | 2.27 | 61.0% | 54.5% | 6.3% |
| uniform | 512 | — | 1806.07 | 1789.39 | 1453.84 | — | 3.64 | 55.4% | 44.7% | 9.7% |
| uniform | 1024 | — | 2724.32 | 2706.65 | 2500.85 | — | 6.24 | 54.8% | 10.6% | 39.8% |
| zipf:1.2 | 1 | 75.01 | 51.62 | 49.90 | 44.76 | -40.3% | 1.80 | 67.5% | 54.4% | 12.3% |
| zipf:1.2 | 2 | 104.30 | 86.12 | 79.88 | 67.65 | -35.1% | 1.56 | 55.9% | 45.0% | 11.7% |
| zipf:1.2 | 4 | 145.87 | 123.56 | 113.77 | 95.34 | -34.6% | 1.33 | 60.5% | 49.2% | 11.6% |
| zipf:1.2 | 8 | 201.79 | 207.56 | 196.85 | 147.76 | -26.8% | 1.36 | 62.5% | 51.4% | 11.1% |
| zipf:1.2 | 16 | 306.95 | 407.62 | 367.08 | 230.46 | -24.9% | 1.39 | 66.1% | 54.8% | 11.1% |
| zipf:1.2 | 32 | 401.23 | 831.38 | 787.05 | 549.18 | +36.9% | 2.51 | 61.1% | 46.5% | 14.4% |
| zipf:1.2 | 64 | 563.92 | 1743.16 | 1484.83 | 1169.57 | +107.4% | 3.96 | 73.1% | 50.2% | 22.9% |
| zipf:1.2 | 128 | 739.17 | 1951.06 | 1673.41 | 1509.15 | +104.2% | 4.26 | 68.7% | 63.6% | 5.5% |
| zipf:1.2 | 256 | 1313.31 | 3884.83 | 3133.06 | 2956.47 | +125.1% | 7.79 | 64.6% | 58.9% | 5.7% |
| zipf:1.2 | 512 | — | 6045.20 | 4868.77 | 4620.54 | — | 11.58 | 61.6% | 53.5% | 6.9% |
| zipf:1.2 | 1024 | — | 6709.32 | 7419.22 | 6731.86 | — | 16.81 | 61.9% | 36.8% | 20.7% |
| hot:8 | 1 | 77.78 | 51.98 | 50.93 | 43.00 | -44.7% | 1.73 | 67.4% | 54.6% | 12.2% |
| hot:8 | 2 | 125.16 | 89.50 | 79.48 | 68.64 | -45.2% | 1.43 | 57.0% | 46.0% | 11.8% |
| hot:8 | 4 | 162.48 | 147.42 | 127.54 | 109.48 | -32.6% | 1.33 | 61.9% | 50.4% | 11.3% |
| hot:8 | 8 | 227.28 | 227.65 | 197.45 | 165.94 | -27.0% | 1.26 | 67.7% | 55.8% | 11.9% |
| hot:8 | 16 | 350.12 | 415.15 | 360.26 | 256.20 | -26.8% | 1.25 | 65.6% | 53.7% | 11.7% |
| hot:8 | 32 | 468.76 | 743.52 | 636.18 | 489.40 | +4.4% | 1.72 | 61.9% | 47.1% | 14.7% |
| hot:8 | 64 | 604.64 | 1285.01 | 1132.57 | 1021.94 | +69.0% | 2.85 | 74.0% | 52.6% | 21.6% |
| hot:8 | 128 | 771.94 | 1411.18 | 1141.77 | 1091.24 | +41.4% | 2.75 | 68.8% | 63.7% | 5.4% |
| hot:8 | 256 | 823.51 | 2510.29 | 2397.76 | 2179.05 | +164.6% | 5.47 | 63.8% | 57.6% | 5.9% |
| hot:8 | 512 | — | 6030.47 | 5578.29 | 5559.38 | — | 13.93 | 59.9% | 52.1% | 7.3% |
| hot:8 | 1024 | — | 6132.46 | 6209.84 | 5388.01 | — | 13.45 | 59.2% | 30.1% | 26.0% |

| Build | Route | B | Reverse vs forward | Repeat µs |
| --- | --- | --- | --- | --- |
| m3 | uniform | 16 | -5.5% | 470.91 |
| m3 | uniform | 64 | +5.7% | 996.14 |
| m3 | uniform | 1024 | +4.4% | 2650.47 |
| m3 | zipf:1.2 | 8 | +3.1% | 203.94 |
| m3 | zipf:1.2 | 32 | -8.2% | 869.98 |
| m3 | zipf:1.2 | 1024 | +5.9% | 6733.88 |
| m3 | natural | 16 | -6.2% | 745.40 |
| m3 | natural | 64 | -7.4% | 1347.10 |
| m3 | natural | 512 | +6.6% | 2035.35 |
| m3 | natural | 1024 | -3.6% | 2764.47 |
| m4 | uniform | 128 | +3.8% | 764.52 |
| m4 | uniform | 256 | -3.6% | 1518.33 |
| m4 | zipf:1.2 | 512 | -3.6% | 4756.88 |
| m4 | hot:8 | 16 | -6.3% | 353.97 |
| m4 | natural | 32 | -3.1% | 887.70 |
| m4 | natural | 512 | -6.2% | 1931.66 |
| m4 | natural | 1024 | -3.2% | 2672.05 |
| m45 | zipf:1.2 | 2 | -8.8% | 68.52 |


**Observations.** Natural B=64 and 128 miss M1.5 by 35.82 and 29.75 µs.
Spills are ruled out by E4. Weight waits dominate both points. B=64 also
has 51.2% fill. A second activation producer helps at 64 in E3, with little
change at 256. Test additional weight stages at constant width next.
Natural B=1 exceeds 40 µs by 13.73 µs. The external case in E1 also
exceeds 40 µs, so eliminating routing alone is insufficient. The combined
wait fraction exceeds 30% throughout B≥8. At 1024 activation waiting
overtakes weight waiting. Inspect W2 readiness separately from TMA latency.

Each build checks uniform and natural at 8 and 64 before timing its mode.
Inputs use the same seeds. Release-local checks and sequential worktree
runs differ from §16 shared-file dispatch. The two rounds ran at different
times with unlocked clocks and other work on separate GPUs. Stamps and
before/after readings are in each JSON. No claim of statistical significance
is made for small differences.

### E2. Prologue and planning

Where does the first command stall? Run `"$drivers/e3_ablate/run.sh" timeline`
at WP2 and WP12 on GPU 1. Archive the first timeline as e2_before.jsonl.
The table uses the median of 20 traced calls in µs from the first entry
marker. Planning is the median within-call difference. A missing logits
marker means external routing.


| Route | B | Build | X | Logits | IDs | Plan | Plan − IDs | Weight | Expert |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| natural | 1 | WP2 | 1.15 | 6.56 | 10.59 | 17.26 | 6.69 | 14.37 | 13.12 |
| natural | 1 | WP12 | 1.04 | 8.13 | 12.10 | 18.50 | 6.42 | 20.11 | 15.87 |
| natural | 8 | WP2 | 1.50 | 6.30 | 64.14 | 76.69 | 12.54 | 3.33 | 67.44 |
| natural | 8 | WP12 | 1.02 | 6.58 | 17.17 | 24.70 | 7.52 | 4.14 | 21.73 |
| natural | 64 | WP2 | 1.57 | 7.31 | 129.15 | 159.42 | 30.26 | 3.47 | 140.90 |
| natural | 64 | WP12 | 1.10 | 10.37 | 30.67 | 40.82 | 10.08 | 4.38 | 37.57 |
| natural | 256 | WP2 | 1.79 | 11.57 | 136.03 | 189.66 | 53.60 | 4.61 | 174.74 |
| natural | 256 | WP12 | 1.44 | 20.59 | 43.92 | 64.48 | 20.78 | 7.20 | 60.06 |
| natural | 1024 | WP2 | 1.73 | 13.76 | 152.50 | 314.18 | 161.74 | 4.72 | 299.18 |
| natural | 1024 | WP12 | 1.41 | 27.42 | 52.74 | 105.23 | 52.53 | 6.26 | 100.72 |
| uniform | 1 | WP2 | 1.26 | — | 1.38 | 8.74 | 7.34 | 5.62 | 4.42 |
| uniform | 1 | WP12 | 1.02 | — | 1.15 | 8.22 | 7.04 | 9.25 | 5.68 |
| uniform | 8 | WP2 | 1.23 | — | 1.34 | 14.19 | 12.85 | 6.50 | 5.28 |
| uniform | 8 | WP12 | 0.99 | — | 1.12 | 9.09 | 7.95 | 10.50 | 5.89 |
| uniform | 64 | WP2 | 1.70 | — | 1.95 | 34.94 | 33.01 | 15.58 | 14.21 |
| uniform | 64 | WP12 | 1.06 | — | 1.17 | 12.50 | 11.26 | 13.66 | 9.34 |
| uniform | 256 | WP2 | 1.25 | — | 1.39 | 56.93 | 55.47 | 42.75 | 40.88 |
| uniform | 256 | WP12 | 1.66 | — | 1.81 | 23.02 | 21.20 | 24.90 | 18.82 |
| uniform | 1024 | WP2 | 1.41 | — | 1.55 | 174.30 | 172.62 | 157.94 | 156.32 |
| uniform | 1024 | WP12 | 1.49 | — | 1.70 | 55.31 | 53.71 | 57.23 | 50.85 |


**Observations.** B=1 misses the IDs and planning deadlines by 7.10 and
11.50 µs. At 1024, even IDs alone take 52.74 µs internally. The first
expert command exceeds the internal and external limits by 70.72 and
30.85 µs. The external 53.71 µs planning interval excludes router work.
All sampled planning intervals through 64 exceed 2 µs. Commands may start
before publication of the final queue entries and before the producer
issues a weight transfer. These first markers can come from different CTAs.
Next separate the histogram, scan and publication barriers and measure
with and without trace. These measurements include instrumentation.

### E3. Cumulative and single changes

Which changes matter? Run the cumulative grid from each clean WP revision,
then the remaining grids from WP12. Use WP2 for the instrumented starting
point. WP1 changed documentation only. Each JSONL contains the actual
checkout and device. The grid filename determines the output stem.

```sh
JQ_BENCH_DEVICE=1 "$drivers/e3_ablate/run.sh" "$wp"
JQ_BENCH_DEVICE=1 "$drivers/e3_ablate/run.sh" profile small_f16 shared_ext synthetic
JQ_BENCH_DEVICE=0 "$drivers/e3_ablate/run.sh" mechanisms
JQ_BENCH_DEVICE=3 "$drivers/e3_ablate/run.sh" producers resident inflight cuts
```

Cells give graph median µs / operand wait. The final grid adds maximum
over mean SM busy time. Each grid has its own base. Each single change
uses that base and the same device. Five diagnostic samples accompany each
timed point. The cuts grid keeps page K=64, depths 2, pair 1, maximum N=64
and one receive slot. Prefix pages alone select L2. Ring rows add seeds.


| Grid | Case | Route | 1 | 16 | 256 | 1024 |
| --- | --- | --- | --- | --- | --- | --- |
| wp02 | base | natural | 58.8 / 58.0% | 691.0 / 84.0% | 1608.9 / 72.6% | 2725.1 / 64.0% |
| wp02 | base | uniform | 53.1 / 59.3% | 383.8 / 77.5% | 1531.4 / 66.3% | 2676.3 / 62.7% |
| wp03 | base | natural | 57.5 / 60.3% | 701.6 / 84.0% | 1493.4 / 77.3% | 2606.0 / 66.6% |
| wp03 | base | uniform | 51.7 / 61.8% | 389.7 / 77.6% | 1460.7 / 66.6% | 2662.9 / 66.5% |
| wp04 | base | natural | 47.6 / 57.9% | 598.8 / 81.0% | 2325.0 / 83.5% | 3273.3 / 73.6% |
| wp04 | base | uniform | 41.2 / 60.5% | 319.8 / 62.5% | 1569.2 / 64.3% | 3179.1 / 73.1% |
| wp05 | base | natural | 48.9 / 59.7% | 587.1 / 80.8% | 2148.2 / 78.6% | 3375.3 / 67.4% |
| wp05 | base | uniform | 42.3 / 61.9% | 320.1 / 66.0% | 1413.3 / 63.5% | 3087.1 / 66.5% |
| wp06 | base | natural | 48.8 / 59.8% | 588.4 / 81.4% | 2218.2 / 79.0% | 3349.7 / 67.7% |
| wp06 | base | uniform | 42.3 / 61.9% | 319.4 / 65.8% | 1385.1 / 63.5% | 2899.9 / 66.5% |
| wp07 | base | natural | 48.9 / 59.8% | 409.1 / 67.7% | 1302.2 / 72.0% | 3339.4 / 67.9% |
| wp07 | base | uniform | 42.0 / 61.7% | 317.0 / 65.7% | 1382.3 / 63.8% | 2919.8 / 66.6% |
| wp08 | base | natural | 51.1 / 49.6% | 353.9 / 67.6% | 1247.2 / 71.4% | 3214.4 / 67.6% |
| wp08 | base | uniform | 42.1 / 61.6% | 319.4 / 65.8% | 1383.5 / 63.9% | 2943.7 / 66.6% |
| wp09 | base | natural | 55.9 / 56.1% | 344.3 / 68.0% | 1236.3 / 72.3% | 3296.6 / 65.4% |
| wp09 | base | uniform | 47.5 / 69.6% | 325.0 / 70.3% | 1312.0 / 66.9% | 2938.8 / 65.9% |
| wp10 | base | natural | 56.2 / 56.0% | 345.7 / 68.6% | 903.5 / 65.0% | 3250.5 / 63.2% |
| wp10 | base | uniform | 47.4 / 69.0% | 324.6 / 70.0% | 850.2 / 64.7% | 4533.2 / 63.9% |
| wp11 | base | natural | 53.8 / 56.2% | 337.5 / 66.2% | 824.7 / 62.3% | 2312.9 / 56.5% |
| wp11 | base | uniform | 45.3 / 67.2% | 319.1 / 67.7% | 788.6 / 60.9% | 2445.4 / 55.2% |
| wp12 | base | natural | 53.7 / 55.9% | 337.7 / 66.3% | 827.4 / 62.2% | 2342.1 / 56.7% |
| wp12 | base | uniform | 45.4 / 67.1% | 320.3 / 67.6% | 800.1 / 60.9% | 2449.4 / 55.1% |

| Grid | Case | Route | 1 | 16 | 256 | 1024 |
| --- | --- | --- | --- | --- | --- | --- |
| mechanisms | base | natural | 54.0 / 55.6% | 336.4 / 66.2% | 865.5 / 62.0% | 2390.8 / 56.7% |
| mechanisms | base | uniform | 45.5 / 67.8% | 322.3 / 67.3% | 809.3 / 60.9% | 2498.3 / 54.7% |
| mechanisms | kernel.act.warps=2 | natural | 53.1 / 52.1% | 335.9 / 61.0% | 857.2 / 62.4% | 2434.8 / 56.9% |
| mechanisms | kernel.act.warps=2 | uniform | 44.4 / 64.2% | 320.5 / 61.5% | 876.1 / 60.7% | 2562.4 / 55.7% |
| mechanisms | kernel.pair=1 | natural | 53.8 / 56.1% | 336.4 / 66.4% | 1501.6 / 78.5% | 4367.6 / 75.3% |
| mechanisms | kernel.pair=1 | uniform | 45.3 / 68.3% | 320.4 / 67.6% | 1404.2 / 78.6% | 4345.3 / 74.9% |
| mechanisms | kernel.pair=2 | natural | 52.0 / 54.3% | 325.7 / 61.8% | 871.1 / 62.1% | 2372.2 / 57.0% |
| mechanisms | kernel.pair=2 | uniform | 43.5 / 68.0% | 318.1 / 63.5% | 811.8 / 60.9% | 2494.2 / 54.6% |
| mechanisms | runtime.blocks="fit" | natural | 53.8 / 55.7% | 338.1 / 66.1% | 866.7 / 62.2% | 2357.0 / 56.6% |
| mechanisms | runtime.blocks="fit" | uniform | 45.5 / 67.8% | 321.8 / 67.4% | 868.3 / 60.9% | 2523.1 / 55.2% |
| mechanisms | ring.act_depth=2 | natural | 53.9 / 56.3% | 337.7 / 66.2% | 867.3 / 62.1% | 2382.4 / 56.6% |
| mechanisms | ring.act_depth=2 | uniform | 45.4 / 67.5% | 321.4 / 67.2% | 803.7 / 60.8% | 2492.8 / 54.7% |
| mechanisms | ring.act_depth=3 | natural | 54.1 / 56.3% | 336.5 / 66.5% | 843.2 / 72.1% | 2369.0 / 56.8% |
| mechanisms | ring.act_depth=3 | uniform | 45.4 / 67.1% | 318.9 / 67.1% | 886.1 / 70.5% | 2628.3 / 55.2% |
| mechanisms | prologue.router.splits=1 | natural | 53.9 / 55.8% | 345.8 / 66.2% | 940.1 / 62.0% | 2449.1 / 55.0% |
| mechanisms | prologue.router.splits=1 | uniform | 45.4 / 67.4% | 322.1 / 67.2% | 869.8 / 60.9% | 2498.1 / 54.5% |
| mechanisms | prefix.pages=1 | natural | 55.2 / 55.1% | 341.4 / 65.9% | 918.3 / 62.4% | 2380.4 / 56.1% |
| mechanisms | prefix.pages=1 | uniform | 46.2 / 67.8% | 324.0 / 67.6% | 913.2 / 61.5% | 2594.1 / 54.8% |
| mechanisms | prefix.pages=2 | natural | 56.8 / 55.3% | 342.0 / 65.7% | 898.2 / 62.6% | 2400.4 / 55.9% |
| mechanisms | prefix.pages=2 | uniform | 46.5 / 68.5% | 325.7 / 67.4% | 845.9 / 61.4% | 2608.7 / 55.2% |
| mechanisms | fixup.sigma_global=0 | natural | 65.0 / 52.8% | 497.9 / 46.6% | 1557.9 / 38.6% | 6251.9 / 38.5% |
| mechanisms | fixup.sigma_global=0 | uniform | 56.4 / 62.6% | 537.7 / 47.0% | 1473.5 / 38.6% | 6281.8 / 38.2% |
| mechanisms | cuts.receive_slots=1 | natural | invalid | invalid | invalid | invalid |
| mechanisms | cuts.receive_slots=1 | uniform | invalid | invalid | invalid | invalid |
| mechanisms | ring1 | natural | invalid | invalid | invalid | invalid |
| mechanisms | ring1 | uniform | invalid | invalid | invalid | invalid |
| mechanisms | ring2 | natural | invalid | invalid | invalid | invalid |
| mechanisms | ring2 | uniform | invalid | invalid | invalid | invalid |

| Grid | Case | Route | 64 | 256 |
| --- | --- | --- | --- | --- |
| producers | base | natural | 614.9 / 72.8% | 821.4 / 62.1% |
| producers | base | uniform | 615.7 / 73.0% | 790.5 / 61.1% |
| producers | kernel.act.warps=2 | natural | 592.3 / 70.5% | 822.6 / 62.2% |
| producers | kernel.act.warps=2 | uniform | 594.4 / 69.9% | 794.0 / 61.1% |

| Grid | Case | Route | 1 | 8 |
| --- | --- | --- | --- | --- |
| resident | base | natural | 74.7 / 72.2% | 311.6 / 82.0% |
| resident | base | uniform | 66.3 / 80.7% | 306.0 / 81.1% |
| resident | kernel.act.mode.w13="resident" | natural | 84.2 / 78.5% | 346.3 / 81.3% |
| resident | kernel.act.mode.w13="resident" | uniform | 79.4 / 79.1% | 333.6 / 80.7% |
| resident | kernel.act.mode.w2="resident" | natural | 82.3 / 73.9% | 322.3 / 80.6% |
| resident | kernel.act.mode.w2="resident" | uniform | 74.1 / 81.2% | 313.8 / 79.3% |

| Grid | Case | Route | 1 | 16 | 256 | 1024 |
| --- | --- | --- | --- | --- | --- | --- |
| inflight | base | natural | 73.5 / 71.2% | 502.6 / 81.4% | 1219.4 / 76.0% | 3454.2 / 72.0% |
| inflight | base | uniform | 63.7 / 78.8% | 468.9 / 83.4% | 1206.8 / 76.8% | 3486.6 / 72.3% |
| inflight | kernel.mma_inflight=2 | natural | 80.0 / 66.6% | 524.5 / 76.7% | 1225.0 / 71.8% | 3513.5 / 68.6% |
| inflight | kernel.mma_inflight=2 | uniform | 72.3 / 73.2% | 500.3 / 78.6% | 1167.3 / 72.0% | 3330.0 / 69.0% |

| Grid | Case | Route | 1 | 16 | 256 | 1024 |
| --- | --- | --- | --- | --- | --- | --- |
| cuts | base | natural | 82.1 / 69.7% / 1.05 | 539.5 / 79.6% / 1.06 | 1344.4 / 75.4% / 1.30 | 3641.0 / 72.4% / 1.62 |
| cuts | base | uniform | 74.9 / 77.5% / 1.06 | 510.9 / 81.9% / 1.08 | 1310.1 / 75.7% / 1.30 | 3317.0 / 72.8% / 1.43 |
| cuts | fixup.sigma_cta=0 | natural | 83.5 / 56.8% / 1.05 | 868.3 / 50.8% / 1.22 | 2103.8 / 42.6% / 1.53 | 5281.9 / 40.2% / 1.82 |
| cuts | fixup.sigma_cta=0 | uniform | 76.0 / 56.8% / 1.05 | 949.7 / 59.3% / 1.42 | 2027.2 / 42.6% / 1.48 | 8292.6 / 39.3% / 1.78 |
| cuts | fixup.sigma_cluster=0 | natural | 100.1 / 66.9% / 1.19 | 933.5 / 50.4% / 1.28 | 2536.3 / 49.2% / 1.96 | 8237.3 / 49.1% / 3.23 |
| cuts | fixup.sigma_cluster=0 | uniform | 91.2 / 69.7% / 1.19 | 987.1 / 51.4% / 1.44 | 2589.3 / 49.6% / 2.24 | 10357.3 / 48.8% / 3.37 |
| cuts | fixup.sigma_global=0 | natural | 99.1 / 68.0% / 1.15 | 946.7 / 50.5% / 1.38 | 3057.8 / 49.6% / 2.40 | 9473.0 / 48.5% / 3.59 |
| cuts | fixup.sigma_global=0 | uniform | 90.8 / 69.7% / 1.18 | 912.9 / 51.1% / 1.47 | 2620.9 / 50.4% / 1.86 | 10271.9 / 48.4% / 3.47 |
| cuts | prefix.pages=1 | natural | 84.8 / 69.4% / 1.05 | 563.5 / 79.7% / 1.07 | 1428.5 / 75.2% / 1.29 | 3646.4 / 73.0% / 1.46 |
| cuts | prefix.pages=1 | uniform | 77.2 / 77.9% / 1.06 | 545.2 / 81.9% / 1.08 | 1337.4 / 75.6% / 1.34 | 3264.1 / 72.7% / 1.43 |
| cuts | prefix.pages=2 | natural | 85.8 / 69.4% / 1.05 | 556.8 / 79.7% / 1.07 | 1424.7 / 75.3% / 1.37 | 3646.7 / 72.9% / 1.47 |
| cuts | prefix.pages=2 | uniform | 78.3 / 77.7% / 1.06 | 545.2 / 81.9% / 1.08 | 1338.5 / 75.6% / 1.34 | 3273.7 / 72.8% / 1.42 |
| cuts | ring1 | natural | 94.0 / 66.2% / 1.10 | 1071.2 / 57.8% / 1.57 | 6343.3 / 54.7% / 3.77 | 11082.0 / 56.7% / 3.57 |
| cuts | ring1 | uniform | 87.2 / 70.3% / 1.09 | 1200.7 / 75.6% / 1.90 | 6120.9 / 55.3% / 3.69 | 12325.4 / 48.6% / 3.69 |
| cuts | ring2 | natural | 95.8 / 66.4% / 1.13 | 1099.7 / 59.6% / 1.56 | 6352.9 / 54.6% / 3.66 | 11733.6 / 57.6% / 3.99 |
| cuts | ring2 | uniform | 87.1 / 70.7% / 1.10 | 1205.5 / 75.2% / 1.89 | 6121.2 / 56.5% / 3.62 | 12345.8 / 48.9% / 3.65 |


**Observations.** Pipelining improves natural B=256 from 1608.9 to 1493.4
µs. The joint ring change regresses it to 2325.0. Splits and wider pages
bring it down from 2218.2 to 1302.2. The WP9 planner shortens time to
first expert in E2 while WP8 to WP9 end-to-end at 1024 regresses. Adding
widths at WP10 raises fill from 12.5% to 70.3% at 256. The register
change at WP11 cuts uniform 1024 from 4533.2 to 2445.4 µs.

K=1 wins all four natural comparisons in the depth-three grid.
Resident storage increases latency on both tested lines. Pair 1 is
expensive at 256 and 1024. Keep the single producer as the general
default given the mixed two-warp measurements. M5 replaces these choices.
At fixed geometry global cuts raise natural 1024 from 3641.0 to 9473.0 µs
and imbalance from 1.62 to 3.59. Ring seeds also increase imbalance.
This rules out a geometry change as the sole cause. Aggregate traces cannot
separate credit stalls, ownership and event waiting. Instrument each
handoff before attributing those costs.

### E4. Code and resources

Do any default entries spill? Run `"$drivers/e4_resources/run.sh" resources`
on GPU 2 at WP12. For the register sweep run
`"$drivers/e4_resources/run.sh" "reg$n" --producer "$n"` at 2d66a7e for
40, 112 and 128. See resources.json and reg*.json for instruction and
inline-frame inventories. Fill uses E3 natural traces for internal specs
and uniform for shared_ext. Stack and spills are bytes.


| Spec | B | N | Fill | Code B | SMEM B | Regs | Stack | Stores | Loads | LDL+STL | Dispatch cycles¹ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3_30b_a3b | 1 | 8 | 12.5% | 200448 | 151392 | 168 | 0 | 0 | 0 | 0 | 53.0 |
| qwen3_30b_a3b | 2 | 8 | 13.3% | 200448 | 151712 | 168 | 0 | 0 | 0 | 0 | 53.0 |
| qwen3_30b_a3b | 4 | 8 | 13.8% | 200448 | 152320 | 168 | 0 | 0 | 0 | 0 | 53.0 |
| qwen3_30b_a3b | 8 | 8 | 15.1% | 204288 | 153056 | 168 | 0 | 0 | 0 | 0 | 53.0 |
| qwen3_30b_a3b | 16 | 8,16 | 19.3% | 238592 | 171456 | 168 | 0 | 0 | 0 | 0 | 69.5 |
| qwen3_30b_a3b | 32 | 8,16,32 | 29.6% | 287360 | 204992 | 168 | 0 | 0 | 0 | 0 | 94.5 |
| qwen3_30b_a3b | 64 | 8,16,32,64 | 51.2% | 287232 | 140480 | 168 | 0 | 0 | 0 | 0 | 117.5 |
| qwen3_30b_a3b | 128 | 8,16,32,64,128 | 68.8% | 292480 | 142288 | 168 | 0 | 0 | 0 | 0 | 122.0 |
| qwen3_30b_a3b | 256 | 8,16,32,64,128,256 | 70.3% | 375296 | 211952 | 168 | 0 | 0 | 0 | 0 | 131.0 |
| qwen3_30b_a3b | 512 | 8,16,32,64,128,256 | 68.8% | 375168 | 220416 | 168 | 0 | 0 | 0 | 0 | 131.0 |
| qwen3_30b_a3b | 1024 | 8,16,32,64,128,256 | 66.0% | 430720 | 171856 | 168 | 0 | 0 | 0 | 0 | 131.0 |
| shared_ext | 1 | 8 | 12.5% | 193408 | 150112 | 168 | 0 | 0 | 0 | 0 | 53.0 |
| shared_ext | 16 | 8,16 | 22.6% | 235008 | 167648 | 168 | 0 | 0 | 0 | 0 | 69.5 |
| shared_ext | 128 | 8,16,32,64,128 | 75.0% | 335360 | 137456 | 168 | 0 | 0 | 0 | 0 | 122.0 |
| small_f16 | 1 | 8 | 12.5% | 179968 | 71504 | 168 | 0 | 0 | 0 | 0 | 53.0 |
| small_f16 | 8 | 8 | 20.0% | 183424 | 71808 | 168 | 0 | 0 | 0 | 0 | 53.0 |
| small_f16 | 64 | 8,16,32,64 | 74.4% | 278912 | 101376 | 168 | 0 | 0 | 0 | 0 | 117.5 |
| synthetic | 1 | 8 | 12.5% | 182528 | 71872 | 168 | 0 | 0 | 0 | 0 | 53.0 |
| synthetic | 3 | 8 | 13.4% | 182528 | 72128 | 168 | 0 | 0 | 0 | 0 | 53.0 |
| synthetic | 17 | 8,16,32 | 29.5% | 231936 | 84960 | 168 | 0 | 0 | 0 | 0 | 94.5 |
| synthetic | 64 | 8,16,32,64 | 67.8% | 282496 | 102432 | 168 | 0 | 0 | 0 | 0 | 117.5 |
| synthetic | 300 | 8,16,32,64,128,256 | 66.0% | 434688 | 139872 | 168 | 0 | 0 | 0 | 0 | 131.0 |

| Producer regs | Max stack | Max stores | Max loads | Planner LDL+STL | All LDL+STL |
| --- | --- | --- | --- | --- | --- |
| 40 | 368 | 1048 | 2012 | 8417 | 12241 |
| 112 | 56 | 104 | 180 | 258 | 343 |
| 128 | 0 | 0 | 0 | 0 | 0 |
| WP12 | 0 | 0 | 0 | 0 | 0 |


¹ Dispatch is the E5 production observation for the width count. Entry
code sizes differ from the calibration case.

**Observations.** Planner frames account for 8417 of 12241 local
instructions at 40 producer registers. The final 128/184 allocation
eliminates local instructions in all 22 entries including their steady
loops. The 128 sweep alone did not establish launch viability. See WP11
under Deviations. The initial GPU 2 inventory attempt rejected a busy
device. Only the clean retry is included.

### E5. Calibration changes

What changes when timing continuous pages and production dispatch?
Use `"$drivers/e5_calibration/run.sh" step` at 37fb679 and
`"$drivers/e5_calibration/run.sh" dispatch` at 2d66a7e with GPU 1 and
JQ_CALIBRATION pointing outside the checkout. Results are calibration_step.json
and calibration_dispatch.json. M4 values come from the calibration at 27c3cf2.


| States | N | M4 ns | K1 page ns | K2 page ns | K1 fixed ns | K2 fixed ns |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8 | 69 | 40.57 | 40.57 | 155.43 | 155.43 |
| 1 | 16 | 74.5 | 45.14 | 45.14 | 182.86 | 182.86 |
| 1 | 32 | 85.5 | 53.71 | 53.71 | 178.29 | 178.29 |
| 1 | 64 | 107.75 | 70.86 | 70.86 | 201.14 | 201.14 |
| 1 | 128 | 179 | 141.14 | 141.14 | 246.86 | 246.86 |
| 1 | 256 | 321.5 | 282.29 | 282.29 | 269.71 | 269.71 |
| 2 | 8 | 77 | 50.86 | 50.29 | 137.14 | 141.71 |
| 2 | 16 | 82.5 | 49.71 | 49.71 | 146.29 | 146.29 |
| 2 | 32 | 94.5 | 53.71 | 53.71 | 178.29 | 178.29 |
| 2 | 64 | 116.5 | 70.86 | 70.86 | 201.14 | 201.14 |
| 2 | 128 | 187.5 | 141.14 | 141.14 | 246.86 | 246.86 |
| 2 | 256 | 330 | 282.29 | 282.29 | 269.71 | 269.71 |

| Widths | Code B | p10 cycles | Median cycles | p90 cycles |
| --- | --- | --- | --- | --- |
| 1 | 269056 | 53.0 | 53.0 | 54.0 |
| 2 | 284800 | 69.0 | 69.5 | 71.0 |
| 3 | 304640 | 94.0 | 94.5 | 98.0 |
| 4 | 328832 | 110.0 | 117.5 | 141.55 |
| 5 | 360448 | 121.0 | 122.0 | 125.05 |
| 6 | 407168 | 130.0 | 131.0 | 131.0 |


**Observations.** P10 uses the difference between eight and 64 pages.
The old per-panel number includes draining. The new slope separates a
fixed command intercept. At one state and N=8 the slope is 40.57 ns versus
69 ns previously. Dispatch rises from 53 to 131 cycles with one to six
widths. The old 187.3125-cycle standalone probe and its handler size
estimate have a different timing boundary. No speedup is inferred.

## Open issues

M5 replaces the policy defaults. The admission limits remain unchanged.
E1 and E2 describe the next weight, activation and planning measurements.
The missing reviews and remaining evidence gaps are listed under Deviations.
