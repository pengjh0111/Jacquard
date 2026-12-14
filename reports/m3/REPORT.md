# M3 report

## Summary

The whole-layer compiler emits one cooperative function per bucket. Each group consumes an independent command stream and each output unit is summed by its final contributor. The full conformance gate passed with one optional checkpoint skip. Qwen3 natural medians were 59.5 µs at one token and 2801.4 µs at 1024 tokens ([m3_internal.json](results/m3_internal.json)). Across all four distributions 23 of the 36 comparable points were slower than 422210a. E1 lists each comparison and the diagnostic trace. PDL and all four required calibration groups are in use or available. The placement rules remain provisional.

## Implemented items

| TODO v3 | Prompt | Implementation | Status | Commits |
|---|---|---|---|---|
| Guide | 0, 1 | Preserve plans and owner requirements | done | 6a2d4a4 |
| M3.1 | 3.1–2 | Capability evidence, l0 gates and PTX compile tests | done | a6dfc13, 8184b5a |
| M3.2 | 3.3 | Occupancy and runtime device snapshot | done | 963137d, f0c44ea |
| M3.3 | 3.4 | Profile identity, loader, packaging and driver | done | ec3f8e5, d302e73 |
| M3.4 | 4.1 | Grid queries, ring and variant selection | done | d23aa18, d732be9, 1c907cc |
| M3.5 | 4.2 | Resident, queue, synchronization and bandwidth calibration | done | 697f55a, 7b667b2, 66ac56f |
| M3.6 | 5 | Whole program, dependencies and legal options | done | 8054f9c, ee3bd9a, e6ff9de |
| M3.7 | 6 | Scoped objects, instructions, roles, per-bucket storage and tables | done | 3e57e99, d732be9, 1c907cc, 5370a0a |
| M3.8 | 7.1–5 | Publish command and fill queues, emit inline interpreters | done | b162605, 64d6cd7, f1466d8, b613db9 |
| M3.9 | 7.6 | Tight polling and acquire-release final contributions | done | b162605, a994fae |
| M3.10 | 8.1 | Deterministic CSR and local command generation | done | a4a9537 |
| M3.11 | 7.7, 8.2–4 | Router, selection, PDL, combination, rank-matched traces | done | bb2968b, a994fae, f1466d8, 97bdda0, 0054fb6 |
| M3.12 | 11 | Object library and retirement of replaced operations | done | b162605, 64d6cd7, bb2968b, a4a9537, a994fae, b613db9 |
| M3.13 | 13 | Four fixtures, negative tests, CUDA tests and routing matrix | done | 8184b5a, d23aa18, a4a9537, 8054f9c, ee3bd9a, e6ff9de, 3e57e99, d732be9, 1c907cc, 5370a0a, f1466d8, b613db9, f1f4880, 0054fb6, d084db5 |
| Experiments | 14–16 | Reproduction, design and measurements | done | 48faf68, d7114f5 |

## Decisions

- M3-D01 Commit references and check times
  - Where: prompt sections 1.4 and 15.1, reports/m3/REPORT.md
  - Options: amend a commit after computing its hash or resolve references in the following change
  - Choice: Record the decision with its change and resolve the reference in the following change. Store the gate duration in the commit body.
  - Evidence: A Git commit includes its tree, so adding its own hash changes its identity. No measurement.
  - Impact: The release report refers to its own commit by subject and the duration in its body. No M5 action.
  - Commit: 6a2d4a4

- M3-D02 Capability evidence
  - Where: §3.1, targets and compiler/lib/Support/Specs.cpp
  - Options: Per-element records or a single record for each supported set
  - Choice: Use one dotted key per scalar or list. Treat each list as the complete supported set. Require trusted evidence for the MMA geometry and architecture limits. Optional capabilities are excluded through TargetSpec::has.
  - Evidence: tests/lit/specs/provenance.mlir and M2 K1–K20. List order has no capability semantics.
  - Impact: M5 can select only verified or documented mechanisms. No plan changes.
  - Commit: a6dfc13

- M3-D03 Macro checks
  - Where: §3.2, lib/jq/l0/caps.cuh and tests/python/test_caps.py
  - Options: Read host preprocessor output or compile device assertions
  - Choice: Use nvcc device assertions for every target. Host parsing sees declarations. Macro presence follows the advertised value independently of verification status.
  - Evidence: test_capability_macros compiles for both targets without launching code. The offline result does not imply runtime availability.
  - Impact: The planner still gates unverified features. No change for M5.
  - Commit: 8184b5a

- M3-D04 Device occupancy query
  - Where: §3.3, runtime/csrc/residency.cu and module.cpp
  - Options: Measure residency via launches or query CUDA with a probe entry
  - Choice: Use the occupancy API with a grid divisible by the requested size. Report CUDA driver API version and device clock attributes. Use an explicit device guard.
  - Evidence: M2 K1 distinguishes host capacity from actual coverage. The probe needs no execution.
  - Impact: These are device properties. Loading the actual kernel requires a second query in M4.
  - Commit: 963137d

- M3-D05 Device snapshot
  - Where: §3.3, python/jacquard/spec.py and compiler/lib/Support/Specs.cpp
  - Options: Enumerate every size or query powers of two up to the declared maximum
  - Choice: Query powers of two with 128 threads and the device opt-in allocation. Represent occupancy as an object keyed by decimal size. Reject impossible capacity, shared memory and cooperative launch values.
  - Evidence: M2 K1 and tests/lit/specs/attach_errors.mlir. The queried shape constrains residency to one CTA per SM.
  - Impact: A zero capacity excludes that cluster size. M5 has no dependency on a measured occupancy constant.
  - Commit: f0c44ea

- M3-D06 Calibration identity
  - Where: §3.4, DeviceInfo::key and docs/calibration.md
  - Options: Include the driver major version per plan v3 or store it separately per Prompt 2
  - Choice: Use a lowercase dashed name, capability, SM count and memory MHz. Record the CUDA driver API version as metadata.
  - Evidence: The §3.4 key specification takes precedence. No measurement.
  - Impact: Recheck after driver changes. M5 can compare versions without changing the key.
  - Commit: ec3f8e5

- M3-D07 Offline calibration transport
  - Where: §§3.4 and 4.1, AttachSpecs and CostModel.cpp
  - Options: Reopen a path in each pass or attach a snapshot
  - Choice: Validate once and store the groups as an opaque JSON string in jq.calibration. Only CostModel interprets values. Keep stamp and identity out of selection.
  - Evidence: tests/lit/specs/calibration.mlir covers schema, key, missing file and missing group.
  - Impact: An IR dump replays without requiring access to the original device. No M5 change.
  - Commit: ec3f8e5

- M3-D08 Interpolation and ring queries
  - Where: §4.1, compiler/lib/Support/CostModel.cpp
  - Options: Logarithmic axes or linear coordinates
  - Choice: Use multilinear interpolation in the recorded units. Count simultaneous weight bytes across all WG rings. Exclude depths outside the measured grid and reject out-of-range queries.
  - Evidence: specs/costs.mlir verifies a three-axis midpoint, the boundary error and best feasible depth.
  - Impact: No calibration enters legality. M5 can use the same queries.
  - Commit: d23aa18

- M3-D09 Code size estimator
  - Where: §§4.1 and 6.4, CostModel::selectVariants
  - Options: Build a SASS database for every combination or estimate by handler count
  - Choice: Multiply calibrated bytes per handler by the number of projection and N combinations. Drop the lower middle variant first, preserving the largest.
  - Evidence: specs/costs.mlir exercises the synthetic budget. No device measurement yet.
  - Impact: E4 compares this estimate to emitted code. Revisit the model in M5.
  - Commit: d23aa18

- M3-D10 Queue publication and entry lifetime
  - Where: §§7.2–7.4, lib/jq/l1/commands.cuh
  - Options: Reusable circular descriptors or append-only descriptors with a proved bound
  - Choice: Publish fixed 32-byte commands through a block-scope release tail. Acquire readers keep an index. A four-byte fill identifies an immutable command range, ring and cache policy, sharing the command coordinates.
  - Evidence: test_commands interleaves static and dynamic publication. No wrap means a reader cannot encounter an overwritten descriptor.
  - Impact: Bounds belong to each variant. M5 must recompute them when adding dynamic scheduling.
  - Commit: b162605

- M3-D11 Slot ownership
  - Where: §§7.4 and 7.6, lib/jq/l1/ring.cuh and counters.cuh
  - Options: Spin on the current ring or test all rings without suspension
  - Choice: Use mbarrier.test_wait.parity for nonblocking producer probes. Use tight GPU acquire polling and an acquire-release fetch-add for last arrival.
  - Evidence: test_ring forces the second ring to drain before the first. test_counters observes one final arrival over two launches. M2 K14 covers tight polling.
  - Impact: Common synchronization applies during migration and after cutover. M5 can retain these operations.
  - Commit: b162605

- M3-D12 Panel and state order
  - Where: §§6.3 and 11, mma_step.cuh and tma_page.cuh
  - Options: Encode a wide TMA box or concatenate SW128 panels
  - Choice: Keep one 128-byte K span per box. TmaPage issues all panels against one transaction barrier. MmaStep takes T,M,S,N and reuses B across the S consecutive M-row states of each panel.
  - Evidence: test_tma_page checks two panels and OOB rows. test_mma_step covers both input types, both state counts and all six widths.
  - Impact: The step grid includes S=2,N=256 for measurement. This exceeds the register budget for production and cannot enter its menu.
  - Commit: 64d6cd7

- M3-D13 Resident and inline probe boundaries
  - Where: §4.2, bench/probe/p10_step.cu and p11_dispatch.cu
  - Options: A CUDA event around every step or many steps in one timing region. Indirect calls or inline dispatch
  - Choice: P10 times 64 dependent SS panels including waits with globaltimer. P11 times 256 published commands with clock64 against the same handler sequence statically expanded outside the switch. One handler per width in multiples of eight.
  - Evidence: test_mma_step supplies the arithmetic check. P11 emits separate direct and queued kernels without C7509 or C7510.
  - Impact: The difference includes command acquisition and varying compiler optimizations. M5 should validate extrapolation to finish handlers.
  - Commit: 697f55a

- M3-D14 Calibration sampling and first-page method
  - Where: §4.2, bench/calibrate/jqcalibrate and bench/probe/p2_pages.cu
  - Options: Irregular depth-specific tables or a shared Cartesian grid
  - Choice: Use 30 launches per point. Measure each 32 KiB increment of total in-flight bytes. Time the first 16 KiB transaction with a single active CTA. Sample the global flag between the first and last visible SM.
  - Evidence: The grid divides evenly for each page size. M2 K6 and K14 define the comparison. Hit status is inferred from access order.
  - Impact: M5 can increase density if the rate varies sharply. First-page cost has no page-size axis.
  - Commit: 7b667b2

- M3-D15 Dispatch threshold
  - Where: §4.2, jqcalibrate.dispatch
  - Options: Use one group size or reduce equally over all three
  - Choice: Take the median over run lengths, count 16 bytes per queued SASS instruction and use the first over-threshold kernel size. Use the endpoint slope for marginal bytes.
  - Evidence: P11 includes the identical set of widths in both timed paths. An absent crossing is recorded explicitly as a censored observation.
  - Impact: The budget includes the common kernel body. M5 should revisit it with production handlers.
  - Commit: 7b667b2

- M3-D16 Driver and synthetic profiles
  - Where: §§3.4 and 7.5, python/jacquard/driver.py and tests/lit/lit.cfg.py
  - Options: Position-independent package lookup or a checkout path. Separate fixtures or reuse the synthetic table.
  - Choice: Install profiles as data, resolve the device key at compile time, and retain verbose assembler output beside kernel.cubin. Generate small and alternate-target identities over the same synthetic lit grid.
  - Evidence: specs/calibration.mlir rejects missing files and mismatched keys. sched/smem_budget_error.mlir needs a matching small device identity to reach the budget check.
  - Impact: Calibration is mandatory. M5 may extend the required groups without changing the device key.
  - Commit: d302e73

- M3-D17 Select execution and replication
  - Where: §§7.1 and 8.2, lib/jq/l2/route/topk_select.cuh
  - Options: Assign the local replica to control or to the auxiliary warp
  - Choice: Use the auxiliary warp for both placements and the same selection routine. Replicas write local ID and probability arrays. Rank zero additionally exports the public values.
  - Evidence: test_topk_select covers local and distributed destinations, ties, partial sums and invalid rows. No timing evidence.
  - Impact: The control warp remains available for queue publication. M5 can choose the placement threshold.
  - Commit: bb2968b

- M3-D18 Route storage and integer partitioning
  - Where: §8.1, lib/jq/l2/ctrl/plan_lines.cuh
  - Options: Full CSR on each CTA or a second scan to reconstruct only its interval
  - Choice: Keep the full ordered CSR, reuse cursor storage for the active list, and encode compiled widths as a bit mask. Snap integer page offsets to the nearest row or pair, moving ties forward. Warp lanes build the plan together, lane zero publishes the local intervals.
  - Evidence: test_plan_lines compares every rank with a host partition on both group sizes, two expert counts, five token counts and four distributions. ptxas reports zero stack bytes for this kernel. For 1024 tokens at top-8 the pair vector takes 32768 bytes.
  - Impact: M5 replaces the equal byte rule. The same pair index addresses activations and contributions.
  - Commit: a4a9537

- M3-D19 Deterministic combine ownership
  - Where: §§5.2 and 7.6, epi_weighted_slot.cuh and combine_unit.cuh
  - Options: A fetch-add per pair or per consecutive token-block run
  - Choice: Use the increasing CSR pair order to assign each run to one warp after a WG barrier. A single acquire-release operation contributes its count. The last warp sums in top-k order, adds shared output and narrows once.
  - Evidence: test_combine_unit counts exactly one winner for each of two token blocks with racing contributions, invalid pairs, a partial row tile and padding. test_epilogues checks the two-state row order.
  - Impact: M5 must preserve increasing pair order or explicitly partition contributions into runs.
  - Commit: a994fae

- M3-D20 Whole-layer assembly
  - Where: §5.1, Tile.td and GraphToTile.cpp
  - Options: Infer indices from shape or spell out the indexing relation
  - Choice: Use symbol references for contractions and data, explicit expert, token and input indexing enums, and a finish enum. Keep ABI results separate from the local replica buffers. Valid is an implicit KernelParams input.
  - Evidence: tile/program.mlir covers all four input shapes, route references and invalid attributes.
  - Impact: The symbols can change independently of execution. M5 consumes the menus on these contracts.
  - Commit: 8054f9c

- M3-D21 combine.token_block
  - Where: §10.4, compiler/config/policy.yaml
  - Options: One token per counter or contiguous groups
  - Choice: Group 16 consecutive tokens per counter row, retaining the previous combine task size as an initial policy.
  - Evidence: test_combine_unit exercises partial blocks. No measurement.
  - Impact: M5 replaces this default.
  - Commit: 8054f9c

- M3-D22 Count expressions and event identity
  - Where: §5.2, TileEvents.cpp and Tile.td
  - Options: Attach arithmetic expressions or represent the finite set of targets as enums
  - Choice: Use a typed goal per edge. Key joint W2 events by the sink and routing events by the writer. Local plan edges reference the ID buffer. Replicated placement elides the global ID counter at scheduling.
  - Evidence: tile/dependencies.mlir checks each edge, both shared contributions and local scope rejection.
  - Impact: M5 may replace the routing placement without changing the semantic dependencies.
  - Commit: ee3bd9a

- M3-D23 Legal row pairing
  - Where: §§5.3 and 8.1, TileDecompose.cpp and RegisterBudget
  - Options: Pad dynamic lines with a synthetic peer or exclude odd row counts for paired activation
  - Choice: Exclude paired routed lines with incomplete pairs. Enumerate aligned states and widths from the register file before any cost queries. The row GEMV option has a scalar width.
  - Evidence: tile/decompose.mlir checks the two resource bounds, two targets and an odd row count.
  - Impact: M5 must select a compatible group across the routed projections.
  - Commit: e6ff9de

- M3-D24 Typed resources and opcodes
  - Where: §6.2, Warp.td and Warp.cpp
  - Options: Embed command bodies or reference registry entries
  - Choice: Give opcodes consecutive numbers in creation order, with roles, operations and scopes explicit. A line refers to the contract and to step and finish opcodes. Interpreter lists reference opcodes in the same configuration.
  - Evidence: warp/objects.mlir exercises round trips and rejects invalid bindings, consumer counts, registry entries, static commands and foreign roles.
  - Impact: M5 can assign another program without changing the object vocabulary.
  - Commit: 3e57e99

- M3-D25 Configuration granularity and compute roles
  - Where: §§6.2–6.3, 7.1 and 8.4, ObjectLowering.cpp
  - Options: One universal kernel or a separate configuration and function per bucket. Two or three compute groups.
  - Choice: Specialize per bucket in M3. Use two compute groups by default and dedicate the fourth producer warp to selection. Keep the requested three-group choice for unpaired configurations.
  - Evidence: warp/lower.mlir checks roles, the small GEMV and large split-K cases. M2 K19 motivates keeping unreachable opcodes out of a kernel. No M3 timing yet.
  - Impact: M4 can reuse per-bucket function selection. M5 must replace the policy thresholds.
  - Commit: d732be9

- M3-D26 ring.page_k
  - Where: §§6.3 and 10.4, policy.yaml and ObjectLowering.cpp
  - Options: Use partial pages or restrict candidates to common divisors
  - Choice: Offer 64, 128 and 256 elements. Keep only divisors of every K and the split span. Query only calibrated page sizes and in-flight levels.
  - Evidence: warp/lower.mlir checks a 320-element projection and two-state menus. test_tma_page exercises multiple SW128 panels.
  - Impact: M5 may evaluate zero-filled tails.
  - Commit: d732be9

- M3-D27 ring.min_depth
  - Where: §10.4, policy.yaml
  - Options: One or two slots
  - Choice: Require at least two weight pages per independent ring.
  - Evidence: test_ring exercises two slots while stalling one reader. No performance measurement.
  - Impact: M5 replaces this lower bound.
  - Commit: d732be9

- M3-D28 ring.act_depth
  - Where: §10.4, policy.yaml
  - Options: One or two activation panels
  - Choice: Use one activation slot per ring. The reader waits for all WGMMA using the panel before release.
  - Evidence: A second slot doubles activation space for large widths. No performance measurement.
  - Impact: M5 should explore deeper rings.
  - Commit: d732be9

- M3-D29 router.gemv_max_tokens
  - Where: §10.4, policy.yaml
  - Options: Force split-K or bound scalar dots to the smallest buckets
  - Choice: Use row dots up to four tokens.
  - Evidence: test_router_rows checks warp reductions. No performance measurement.
  - Impact: M5 replaces this crossover.
  - Commit: d732be9

- M3-D30 select.replicate_max_tokens
  - Where: §10.4, policy.yaml
  - Options: Always distribute or replicate small results
  - Choice: Replicate up to four tokens.
  - Evidence: The two local arrays consume eight bytes per pair. No timing measurement.
  - Impact: M5 replaces this crossover.
  - Commit: d732be9

- M3-D31 select.task_tokens
  - Where: §10.4, policy.yaml
  - Options: One or sixteen tokens per distributed unit
  - Choice: Use sixteen tokens per task.
  - Evidence: Preserves the previous top-k unit size. No measurement.
  - Impact: M5 replaces this task size.
  - Commit: d732be9

- M3-D32 states.per_wg
  - Where: §10.4, policy.yaml and Policy::read
  - Options: One or two simultaneous states
  - Choice: Use one by default. Accept a scalar or one value per bucket.
  - Evidence: tile/decompose.mlir demonstrates reduced width for S=2 and odd tile counts.
  - Impact: M5 replaces this rule.
  - Commit: d732be9

- M3-D33 act.pair_min_n
  - Where: §10.4, policy.yaml and ObjectLowering.cpp
  - Options: Private activation rings or pairing at larger compiled widths
  - Choice: Pair at a bucket width of at least 128. Require a legal paired menu on every contraction.
  - Evidence: warp/lower.mlir checks the shared activation ring and two independent weight rings. No measurement.
  - Impact: M5 can choose a consumer set by contraction and token count.
  - Commit: d732be9

- M3-D34 Queue bound and page budget
  - Where: §6.3, Geometry.h and ObjectLowering.cpp
  - Options: Allocate for every possible global command or bound each local interval
  - Choice: Bound blocks by the lesser of pairs and experts plus pairs divided by width. Add slack for two boundary roundings and up to one wait per down projection row. Subtract all other regions before choosing a weight depth.
  - Evidence: test_plan_lines checks actual intervals. The compiler rejects capacity beyond the fill index range.
  - Impact: M4 must add slots for prefix commands. M5 must revisit the bound for dynamic ownership.
  - Commit: d732be9

- M3-D35 Per-rank offsets and common workspace
  - Where: §§6.2, 7.2 and 8.2, WarpToSched.cpp
  - Options: Separate per-role arrays or rank offsets into a command stream. Per-bucket workspace or common high-water layout.
  - Choice: Index an immutable table with grid plus one rank offsets. Store select owners separately. Allocate counters at offset zero and size the shared workspace for the largest bucket and largest split count.
  - Evidence: sched/objects.mlir checks table bounds, shared counts, split tails and workspace ranges. Common offsets prevent stale counters after a bucket change.
  - Impact: M5 can replace round robin without changing the queue ABI.
  - Commit: 5370a0a

- M3-D36 PDL trigger and page observation
  - Where: §§7.7 and 8.2, ObjectEmitter.cpp and RoleLoops.h
  - Options: Trigger at entry or after input consumption. Record issue or observe transaction completion.
  - Choice: Trigger at entry. Prefetch router rows before the dependency wait. In a trace build observe the first weight and first down-projection transfer on the producer before advancing it.
  - Evidence: M2 K4 measures the launch window. Only the full barrier establishes page arrival. Synchronous observation can perturb the producer in trace builds.
  - Impact: E2 reports observed completion and not issue time. No extra waits in production.
  - Commit: f1466d8

- M3-D37 Uniform descriptor height
  - Where: §§6.3 and 7.4, tma_page.cuh and ObjectEmitter.cpp
  - Options: Encode multiple TMA tables or partition a multi-state page into M-row boxes
  - Choice: Use a common M-row box for every variant, and issue one transaction per state per SW128 panel into the same barrier.
  - Evidence: test_tma_page checks both single and double boxes. Per-bucket state counts need not agree.
  - Impact: M5 can compare the transaction count with wider boxes.
  - Commit: f1466d8

- M3-D38 Trace record encoding
  - Where: §7.7, RoleLoops.h and manifest
  - Options: Enlarge trace records or store the width index in the old phase slot
  - Choice: Use 40-byte records with opcode and log2 width. Reserve IDs starting at 0xff00 for point markers. Retain rank, warp, sequence and both cycle counts.
  - Evidence: The three clocks can be recorded without growing the workspace. Point markers carry zero waits.
  - Impact: Use the first or last marker across ranks in E2. M5 may need additional ownership coordinates.
  - Commit: f1466d8

- M3-D39 Per-bucket launch ABI
  - Where: §§7.1, 8.2 and 8.4, engine.h and runtime.py
  - Options: One function pointer for all buckets or a lookup table of functions
  - Choice: Resolve one function and its PDL flag per bucket on engine creation. Upload a parallel address table for GEMV and prefetch at set_layer time.
  - Evidence: The existing CUDA graph tests require a capture-safe hot path. Tensor maps do not expose an address for a warp dot product.
  - Impact: No hot path copies. The transition adapter expands the old manifest until the switch. M4 can add cluster dimensions per function.
  - Commit: 97bdda0

- M3-D40 Object cutover and replaced tests
  - Where: §§2, 10.4, 11, 13 and 15.4, compiler, lib and tests
  - Options: Retain legacy entry points for old tests or migrate their assertions to the new contract
  - Choice: Delete the broadcast pipeline, its registry entries and policy keys in the switch. Exercise the supported two and three WG geometries, a register-limited multi-block run, ring depths, and per-rank planning. Use the common single-state step in the four existing probes and continuation test.
  - Evidence: The prompt mandates removal of the old interface. The new program, dependencies, lower, roles, objects and commands lit files replace checks specific to deleted IR. tests/e2e/test_policy_variants.py checks the new overrides.
  - Impact: No compatibility path. M5 replaces fixed placement and thresholds.
  - Commit: b613db9

- M3-D41 Wait attribution and configuration index
  - Where: §7.7, trace.cuh and RoleLoops.h
  - Options: Begin plan timing before route acquisition or discard that wait
  - Choice: Include the route wait in the planning command, clear counts at entry, and use one byte each for the width exponent and configuration index in every record.
  - Evidence: test_trace failed on the first integrated run with a wait exceeding the measured interval. It passes with unchanged assertions after moving the start. This limits compilations to 256 bucket entries.
  - Impact: M5 may separate the control wait into its own command.
  - Commit: b613db9

- M3-D42 Router partial length
  - Where: §§8.2 and 13, compiler/config/policy.yaml
  - Options: Four, two or one K panel per split
  - Choice: Use one panel per split. Keep FP32 WGMMA and the original BF16 rounding point and tolerances.
  - Evidence: test_internal at 1000 and 1024 valid tokens exposed token 954 of the skew fixture. A controlled 1024-token rerun with four and two panels missed a BF16 rounding boundary for expert 6. With one panel the maximum weight error fell from 0.002983 to below 0.000001.
  - Impact: More splits and logits workspace, fewer admissible page widths on internal MMA. M5 must include accuracy in the split decision.
  - Commit: f1f4880

- M3-D43 Acceptance matrix
  - Where: §13, tests/e2e, specs and tests/python/test_frontend.py
  - Options: Split slow tests or keep a single gate
  - Choice: Run all cases at every commit. Reuse the benchmark distribution generator in tests, add missing whole blocks, repeated byte comparisons, dynamic non-bucket sizes and an empty package calibration search.
  - Evidence: The complete suite runs in less than the 30 minute limit. test_no_arrivals exercises an external layer without a shared contributor.
  - Impact: No impact on M5.
  - Commit: f1f4880

- M3-D44 Pairing weight arrivals with consumer waits
  - Where: §§7.7 and 15.2, trace.cuh, RoleLoops.h, ObjectEmitter.cpp and trace.py
  - Options: Compare only global extrema or correlate on the same rank, group and expert
  - Choice: Use two 16-bit fields for sequence and contract ID. On the W2 page and ready markers they carry expert and compute group. Publish contract semantics in the manifest. Record the W2 store boundary before invoking the last-arriver operation.
  - Evidence: Fill entries already have a 16-bit command index. Comparing unrelated minima cannot demonstrate local overlap. test_trace identifies every active contraction from the executed steps.
  - Impact: Preserves the 40-byte footprint. This is observation of wait completion, not the exact counter transition.
  - Commit: 0054fb6

- M3-D45 Schedule layout verification
  - Where: §§6.2 and 13, compiler/lib/Dialect/Sched/Sched.cpp
  - Options: Validate only layout presence or check intervals against each allocation before emission
  - Choice: Reject missing config, mismatched block size or bucket, malformed spans, overlaps and counter arrays outside the workspace allocation. Check offsets by division to avoid integer overflow.
  - Evidence: An isolated jq-opt round trip accepted a negative weight slot offset. sched/objects.mlir now reproduces this and three distinct invalid layouts or references.
  - Impact: M5 layouts must continue to identify an enclosing allocation.
  - Commit: d084db5

- M3-D46 Measurement boundaries and comparison
  - Where: §15.2, reports/m3/experiments
  - Options: Compare against archived M1.5 results or replay the baseline. Compare global timestamps or join the producer to the consumer.
  - Choice: Rebuild 422210a separately and run the same jqbench latency cases. Add a separate single-call trace for each M3 bucket and routing, and use 30 calls per B=1 case to measure the producer lead on matching coordinates.
  - Evidence: M1.5 and M3 expose the same logical inputs through jqbench. Tracing changes producer timing. The separate profile can associate latency regressions with waits, padding or imbalance but cannot isolate their causal shares.
  - Impact: M5 should evaluate policy changes with untraced calls.
  - Commit: 48faf68

- M3-D47 Inline code accounting
  - Where: §§6.4, 7.5 and 15.2, reports/m3/experiments/e4_code/measure.py
  - Options: Split out functions for resource accounting or inspect production line tables
  - Choice: Use cuobjdump for instruction sizes and join program counters to nvdisasm inline frames and live counts. Attribute instructions to the outermost L2 frame then L1. Retain unassigned code in the kernel total.
  - Evidence: ptxas emits allocations and spill bytes for the enclosing function. Taking handlers out of line would change that function and break the WGMMA constraint.
  - Impact: Per-handler peak liveness and local instructions are diagnostic proxies. M5 should replace the small-probe size estimate.
  - Commit: 48faf68

- M3-D48 Claim location control
  - Where: §15.2 E3, bench/probe/p6_signal.cu and e3_calibration/claims.py
  - Options: Leave the single-issuer discrepancy unexplained or vary the location with the same contention kernel
  - Choice: Expose a bounded offset into the counter allocation. Sweep every 127th line over 4096 lines, keeping issuer, work array, instruction sequence and operation count constant. The untimed gate shifts with the counter.
  - Evidence: The original M3 claim median differed by more than 10 percent from M2 P6. A sweep within a single allocation can bound address sensitivity. Historical physical addresses are unavailable.
  - Impact: Keep the original profile intact. M5 may account for location dependence.
  - Commit: 48faf68

- M3-D49 Historical interfaces
  - Where: §§2, 14 and 16, docs/design.md
  - Options: Keep historical pipeline descriptions beside current interfaces or move readers to the corresponding report
  - Choice: Keep the current pipeline, probe instructions and M3 decisions in the design. Cite earlier reports for historical choices. Scope the removed-symbol scan to live sources, tests and interfaces.
  - Evidence: The copied plans must be byte-identical and prior published reports are immutable. Both contain descriptions of replaced interfaces.
  - Impact: No M5 change.
  - Commit: d7114f5

## Deviations

- D01. Self-references use the convention in M3-D01. The two original v3 files were supplied beside the repository. Both are preserved byte for byte under docs/plan.

- M3-D06. The device key excludes the driver major version specified in technical plan v3 §7, following Prompt 2 §3.4.
- M3-D07. The attachment option is introduced for standalone lit in step 5. Step 12 makes it mandatory when the device file is available. The cost model translation unit owns calibration loading.

- §11. The old emitter, the remaining broadcast queue and P6 move to the shared ring and counter primitives before cutover to avoid duplicate implementations. Historical M2 data still describes its original backoff baseline. Fill descriptors refer to the immutable command for coordinates and byte geometry instead of duplicating them. See the queue and slot decisions.

- §4.2. A two-state N=256 step needs 256 accumulator registers per thread before overhead. The standalone semantic test and calibration retain that requested point. ptxas reports C7511 and spills there. The production register bound excludes it. This is distinct from the forbidden C7509 and C7510.

- §4.2. A module at bench/jqcalibrate.py exposes the requested command while the package lives under bench/calibrate/jqcalibrate. Python calibration key construction is shared with the driver starting here. Percentiles stay with the raw rows. The compact calibration contains median tables.

- §2 transition. Until the switch, jq-graph-to-tile=objects selects the new program in lit and the new combine operation temporarily prints as jq_tile.join to avoid a mnemonic collision. The production compiler retains its old default only during migration.

- §§6.3, 8.4 and 10.3. M3 specializes kernels per bucket so M4 inherits the split. The activation pairing threshold applies to the bucket configuration width. Smaller commands in a paired configuration retain paired ownership, which keeps their consumer counts fixed for the life of that ring.

- The first draft of the emitter placed setmaxnreg before the role branches. A standalone small_f16 assembly reported C7507. Moving it inside each role branch removed this diagnostic in the retest. The final E4 audit checks the generated functions. Trace builds explicitly observe two page arrivals on the weight producer, as detailed under PDL trigger and page observation.

- §§2, 13 and 15.4 conflict where the M1.5 tests require removed interfaces. The replacement is detailed in the object cutover decision. In particular the one-WG geometry is outside §7.1, and the old full-tile count, fixed task ordering and phase checks no longer describe the program. The supported parameter variants and route/reference assertions are retained. The optional checkpoint test still requires JQ_QWEN3_30B_A3B_PATH.
- §§5.2 and 8.3. A fixed SM assignment clears units with no contributing pair through CombineUnit after target construction. This includes fully padded blocks. The last contributor clears partially padded units. No independent zeroing opcode is needed.
- §7.7. The initial isolated integration run failed the wait-cycle assertion. Plan timing was corrected at source and the complete Python suite was rerun. Trace truncation is surfaced as an error. See the wait attribution decision.

- §§8.2, 13. The first expanded run failed both large skew cases. The router partial length decision changes the default split size from four K panels to one, including on earlier buckets. No tolerance, input distribution, seed or reference changed. The split count and queue expectations in sched/objects.mlir now reflect the new default.

- §§7.5 and 15.2 E4. Fully inlined handlers have no independent ptxas allocation or spill-byte counters. The inline code accounting decision reports kernel resources, per-handler SASS bytes, peak live registers and local-memory instruction counts. Optimized line tables can attribute shared instructions to one caller. Local accesses do not prove individual spills.
- §15.2 E1. The latency driver adds a separate unmeasured layer-zero invocation for each routing and bucket to characterize queue waits and padding. The profile is diagnostic only.
- §15.2 E3. A supplemental P6 sweep controls the counter location because single-issuer timing differs from the prior report. Only the host launch offset and allocation change. The published calibration predates this diagnostic.

- §§0, 2, 14 and 16. The verbatim plans and historical reports contain obsolete terms. They are retained for audit. The source scan excludes those records. The fold of gather and activation into contracts follows §5 over TODO v3 M3.6. Work claiming from M3.7 of the TODO belongs to M5 under §0. Multicast and cluster movement are outside M3 execution.

## Commit checks

| Commit | Commit date and subject | scripts/check.sh | Time (s) |
|---|---|---|---:|
| 6a2d4a4 | 2026-12-14 11:51:05 +0800 [docs] adopt the v3 plan and milestone evidence rules | passed | 184 |
| a6dfc13 | 2026-12-14 11:54:13 +0800 [compiler] require evidence for target capabilities | passed | 184 |
| 8184b5a | 2026-12-14 11:57:59 +0800 [lib] centralize architecture feature gates in l0 | passed | 224 |
| 963137d | 2026-12-14 12:01:07 +0800 [runtime] expose device attributes and cluster occupancy queries | passed | 185 |
| f0c44ea | 2026-12-14 12:04:16 +0800 [frontend] query and validate device residency and clock data | passed | 188 |
| ec3f8e5 | 2026-12-14 12:07:29 +0800 [compiler] validate schema and device identity for calibration | passed | 190 |
| d23aa18 | Earlier attempt | failed | 15 |
| d23aa18 | 2026-12-14 12:11:54 +0800 [compiler] interpolate measured costs and select rings and variants | passed | 195 |
| b162605 | 2026-12-14 12:15:45 +0800 [lib] publish per-group commands and poll rings independently | passed | 228 |
| 64d6cd7 | 2026-12-14 12:18:57 +0800 [lib] load panelized weight pages and step multiple MMA states | passed | 188 |
| 697f55a | 2026-12-14 12:21:45 +0800 [bench] measure resident steps and inline command dispatch | passed | 164 |
| 7b667b2 | 2026-12-14 12:24:57 +0800 [bench] calibrate stream sync step and dispatch on the target device | passed | 186 |
| 66ac56f | 2026-12-14 12:28:14 +0800 [bench] record four measured device calibration groups | passed | 181 |
| d302e73 | 2026-12-14 12:31:33 +0800 [frontend] require calibration and reject unsafe WGMMA diagnostics | passed | 193 |
| bb2968b | 2026-12-14 12:34:43 +0800 [lib] add warp router dots and replicated top-k selection | passed | 186 |
| a4a9537 | 2026-12-14 12:37:55 +0800 [lib] plan deterministic page intervals and per-group commands | passed | 189 |
| a994fae | 2026-12-14 12:41:16 +0800 [lib] finish multiple states and combine on final arrival | passed | 196 |
| 8054f9c | 2026-12-14 12:44:19 +0800 [compiler] represent whole-layer contractions and route bindings | passed | 179 |
| ee3bd9a | 2026-12-14 12:47:25 +0800 [compiler] derive object dependencies from buffer access | passed | 182 |
| e6ff9de | 2026-12-14 12:50:40 +0800 [compiler] enumerate legal contraction decompositions | passed | 189 |
| 3e57e99 | 2026-12-14 12:53:47 +0800 [compiler] type warp resources opcodes and static programs | passed | 183 |
| d732be9 | 2026-12-14 12:56:52 +0800 [compiler] select bucket menus and allocate operand rings | passed | 182 |
| 1c907cc | 2026-12-14 12:59:59 +0800 [compiler] restrict role interpreters to budgeted variants | passed | 184 |
| 5370a0a | 2026-12-14 13:03:19 +0800 [compiler] schedule static commands and object storage by bucket | passed | 197 |
| f1466d8 | 2026-12-14 13:06:32 +0800 [compiler] emit inline command interpreters and independent rings | passed | 189 |
| 97bdda0 | 2026-12-14 13:09:51 +0800 [runtime] load per-bucket functions and launch with PDL attributes | passed | 197 |
| b613db9 | 2026-12-14 13:12:38 +0800 [compiler] switch to object programs and remove broadcast lowering | passed | 161 |
| f1f4880 | 2026-12-14 13:14:43 +0800 [tests] cover large skew and missing routes with short router splits | passed | 121 |
| 0054fb6 | 2026-12-14 13:16:59 +0800 [compiler] correlate weight arrivals with consumer waits in traces | passed | 131 |
| d084db5 | 2026-12-14 13:19:10 +0800 [compiler] verify schedule interval bounds and launch bindings | passed | 126 |
| 48faf68 | 2026-12-14 13:21:16 +0800 [reports] add latency timeline calibration and SASS experiments | passed | 124 |
| d7114f5 | 2026-12-14 13:23:22 +0800 [docs] describe object lowering and the persistent runtime | passed | 124 |
| Report | This report commit | See the commit body for the gate outcome and elapsed seconds | see body |

## Self-checks

- The ordered Git log and the gate records above agree for 31 pre-report commits. Each recorded duration is wall time. See M3-D01 for the final report row.
- The section 16 device-constant expression had no matches under compiler, runtime or lib. The only Calibration.h references are in CostModel.cpp and AttachSpecs.cpp.
- The eight removed identifiers had no matches in compiler, runtime, lib, python, tests, bench, specs or the current design. Historical reports and the original plans were excluded.
- No C7509 or C7510 appeared in the clean log. The driver also rejects these codes when compiling any kernel.
- A recursive audit of §3.1 capabilities, shared-memory and thread limits found provenance for sm120a 26/26, sm90a 26/26 entries. The six unverified entries on sm120a are both cluster limits, DSMEM, st.async, remote arrival and PDL. Multicast is documented false. Both device-pass macro checks passed.
- lit uses synthetic calibration. Renaming the installed matching JSON during an isolated compile raised CompileError with `PYTHONPATH=bench python -m jqcalibrate --device 0 --groups stream,sync,step,dispatch --out calibration/nvidia-h800-cc90-sm132-mem2619.json`. The file was restored in a finally block.
- The decision records match docs/design.md and point to the introducing commits. Deviations and the M5 list follow the priority rules. Both owner-supplied v3 files match byte for byte. `cmp AGENTS.md CLAUDE.md` succeeded.
- The clean log and environment identify d7114f5e9575206e3c750002e755f9888d3d04cc. All 12 JSON results are stamped clean and total 279,249 bytes. None exceeds 5 MiB. Reproduction uses an output directory outside the checkout until measurement ends.

## Test results

[check.log](check.log) begins with `d7114f5e9575206e3c750002e755f9888d3d04cc`. A clean build after removing build/ took 181 s. PYTEST_ADDOPTS=-rA exposes individual outcomes. The full gate fits within 30 minutes, so there is no separate check_full.sh.

| Suite | Passed | Failed | Skipped |
|---|---:|---:|---:|
| lit | 25 | 0 | 0 |
| CTest | 22 | 0 | 0 |
| pytest tests/python | 32 | 0 | 0 |
| pytest tests/e2e | 67 | 0 | 1 |

The only skip is the optional checkpoint because JQ_QWEN3_30B_A3B_PATH was unset. Ruff and clang-format passed.

- The first check for the cost model failed specs/costs.mlir because the synthetic fixture lacked dispatch.handler_bytes. Added that input to the same change and reran the full check. No tolerance changed.

## Experiments

### E1. Qwen3 by bucket

**Question.** How did untraced per-layer latency change relative to M1.5?

**Setup.** Use the independent 422210a worktree with its own installed package for the baseline. Run the [driver](experiments/e1_latency/run.sh) from each checkout root with JQ_BENCH_DEVICE=1 and JQ_RESULTS pointing outside the checkout. The baseline invocation passes m15 to the driver. The M3 invocation takes no arguments. Both use the same graph method, five warmups and 50 individually timed replays of two passes over random layers. The last two buckets have no baseline.

```sh
JQ_BENCH_DEVICE=1 JQ_RESULTS=../results3 "$M3_ROOT/reports/m3/experiments/e1_latency/run.sh" m15
JQ_BENCH_DEVICE=1 JQ_RESULTS=../results3 reports/m3/experiments/e1_latency/run.sh
```

**Measurements.** Latencies come from rows[].latency_us in [m15_internal.json](results/m15_internal.json), [m15_external.json](results/m15_external.json), [m3_internal.json](results/m3_internal.json) and [m3_external.json](results/m3_external.json). Change is the ratio of medians minus one. The next four columns come from [e1_profile.json](results/e1_profile.json), joined on routing and bucket. They show time from input readiness to the first routed step, compute channel wait fraction, useful pairs divided by evaluated token positions, and maximum over mean rank busy time.

| Route | B | M1.5 µs | M3 median (p10–p90) µs | Change | Start µs | Channel | Fill | Max/mean | Slower cases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| natural | 1 | 89.8 | 59.5 (59.0–59.9) | -33.7% | 16.7 | 55% | 12% | 1.09 |  |
| natural | 2 | 119.5 | 97.9 (97.0–106.6) | -18.0% | 23.6 | 65% | 13% | 1.08 |  |
| natural | 4 | 179.1 | 170.7 (168.6–172.8) | -4.7% | 28.3 | 68% | 14% | 1.12 |  |
| natural | 8 | 274.0 | 416.4 (412.0–420.1) | +51.9% | 65.0 | 81% | 15% | 1.09 | R W N |
| natural | 16 | 426.8 | 727.3 (718.2–735.1) | +70.4% | 123.7 | 82% | 19% | 1.21 | R W N |
| natural | 32 | 544.4 | 956.9 (949.4–966.5) | +75.8% | 137.1 | 83% | 30% | 1.16 | R W N |
| natural | 64 | 602.7 | 1339.6 (1326.6–1353.1) | +122.3% | 143.4 | 84% | 51% | 1.25 | R W |
| natural | 128 | 639.4 | 1217.1 (1215.8–1230.4) | +90.4% | 152.2 | 70% | 24% | 1.46 | R W N |
| natural | 256 | 887.9 | 1731.9 (1721.2–1742.7) | +95.0% | 172.6 | 71% | 12% | 1.19 | R W N |
| natural | 512 | — | 2166.7 (2148.2–2178.6) | — | 210.8 | 67% | 25% | 1.29 |  |
| natural | 1024 | — | 2801.4 (2751.9–2845.2) | — | 297.7 | 60% | 50% | 1.50 |  |
| uniform | 1 | 75.8 | 54.9 (54.6–55.4) | -27.5% | 4.2 | 58% | 12% | 1.08 |  |
| uniform | 2 | 125.3 | 89.6 (88.9–98.8) | -28.5% | 3.7 | 70% | 12% | 1.07 |  |
| uniform | 4 | 178.3 | 155.9 (155.1–157.3) | -12.6% | 3.8 | 71% | 13% | 1.15 |  |
| uniform | 8 | 265.9 | 260.2 (255.7–267.3) | -2.1% | 4.4 | 73% | 15% | 1.26 |  |
| uniform | 16 | 426.1 | 463.8 (455.1–469.9) | +8.8% | 8.8 | 76% | 18% | 1.25 | W N |
| uniform | 32 | 519.2 | 618.9 (609.0–634.8) | +19.2% | 10.5 | 77% | 29% | 1.38 | W N |
| uniform | 64 | 577.4 | 989.3 (985.2–1002.1) | +71.4% | 14.8 | 73% | 50% | 1.64 | I W |
| uniform | 128 | 627.2 | 949.7 (904.1–990.1) | +51.4% | 24.7 | 63% | 72% | 1.38 | W |
| uniform | 256 | 926.2 | 1693.3 (1668.2–1776.2) | +82.8% | 41.7 | 64% | 23% | 1.60 | I W N |
| uniform | 512 | — | 1828.3 (1806.3–1859.0) | — | 78.9 | 67% | 25% | 1.30 |  |
| uniform | 1024 | — | 2756.6 (2724.7–2780.3) | — | 167.6 | 60% | 50% | 1.53 |  |
| zipf:1.2 | 1 | 77.1 | 54.3 (53.7–54.8) | -29.5% | 3.6 | 58% | 12% | 1.07 |  |
| zipf:1.2 | 2 | 105.2 | 85.8 (84.9–93.3) | -18.5% | 3.9 | 66% | 13% | 1.08 |  |
| zipf:1.2 | 4 | 145.9 | 125.3 (123.7–126.9) | -14.1% | 3.9 | 70% | 16% | 1.13 |  |
| zipf:1.2 | 8 | 198.4 | 212.1 (204.3–214.6) | +6.9% | 4.3 | 73% | 22% | 1.34 | W N |
| zipf:1.2 | 16 | 306.7 | 391.1 (387.2–402.3) | +27.5% | 8.5 | 74% | 29% | 1.71 | I W N |
| zipf:1.2 | 32 | 400.2 | 811.5 (808.1–813.9) | +102.8% | 9.9 | 74% | 39% | 2.97 | I W N |
| zipf:1.2 | 64 | 575.8 | 1747.1 (1728.9–1776.4) | +203.4% | 14.1 | 70% | 48% | 2.96 | I W N |
| zipf:1.2 | 128 | 748.0 | 1938.4 (1921.8–1967.2) | +159.1% | 23.5 | 55% | 49% | 3.80 | I W N |
| zipf:1.2 | 256 | 1302.8 | 3881.7 (3835.8–3920.8) | +198.0% | 39.3 | 60% | 46% | 4.46 | I W N |
| zipf:1.2 | 512 | — | 5328.0 (5317.2–5336.8) | — | 74.0 | 59% | 51% | 4.66 |  |
| zipf:1.2 | 1024 | — | 6897.5 (6552.2–7251.5) | — | 157.6 | 58% | 54% | 4.01 |  |
| hot:8 | 1 | 78.9 | 54.2 (53.6–54.7) | -31.2% | 3.8 | 58% | 12% | 1.08 |  |
| hot:8 | 2 | 122.1 | 89.3 (88.5–97.7) | -26.9% | 3.8 | 69% | 12% | 1.08 |  |
| hot:8 | 4 | 163.8 | 146.9 (145.2–148.2) | -10.3% | 3.9 | 73% | 15% | 1.18 |  |
| hot:8 | 8 | 226.1 | 238.7 (234.0–240.5) | +5.6% | 4.3 | 74% | 19% | 1.38 | W N |
| hot:8 | 16 | 355.0 | 398.1 (392.6–404.1) | +12.1% | 8.5 | 76% | 23% | 1.71 | I W N |
| hot:8 | 32 | 466.4 | 759.0 (756.6–766.6) | +62.7% | 10.0 | 76% | 32% | 1.67 | I W N |
| hot:8 | 64 | 608.8 | 1273.3 (1271.5–1276.1) | +109.2% | 14.3 | 71% | 46% | 2.05 | I W N |
| hot:8 | 128 | 778.4 | 1423.0 (1395.2–1446.1) | +82.8% | 23.6 | 58% | 67% | 2.51 | I W |
| hot:8 | 256 | 814.4 | 2909.0 (2894.6–2961.0) | +257.2% | 40.2 | 65% | 80% | 3.61 | I W |
| hot:8 | 512 | — | 6039.0 (6026.2–6055.3) | — | 75.5 | 63% | 31% | 5.10 |  |
| hot:8 | 1024 | — | 6135.5 (6108.0–6152.4) | — | 160.6 | 62% | 42% | 2.89 |  |

**Interpretation.** The last column identifies possible contributors for every regression. The thresholds below describe the report and have no role in compilation.

- R marks the internal split router. Above four tokens, each K panel produces its own FP32 partial, versus four panels per split on 422210a. This increases both partial traffic and work before selection. The start column includes planning too.
- W marks at least half of compute cycles in operand waits. The independent rings have one activation stage, the producer waits for each gather panel, and compute drains the MMA group per page. These serialization points limit overlap.
- I marks a busy-time ratio above 1.5. Equal-byte intervals include no token-width weighting or redistribution. A rank assigned wide experts can outlast ranks with equal page counts.
- N marks less than half the evaluated positions occupied by routed pairs. This includes the minimum-width effect and rounding to the next retained width. The exact sets and the hottest expert counts are in the profile.
- Q means these thresholds do not isolate a dominant factor. Queue publication and dispatch changed too. The cause in that case remains unresolved.

The profile uses a separate traced first-layer call. Producer observation waits perturb it. Rank busy intervals include waits, and thread counts and register pressure differ between builds. These associations cannot apportion a regression exactly. A shared machine and separate measurement times leave clock and host-load uncertainty. No threshold was used to reject slow measurements.

### E2. One-token timeline

**Question.** Can a weight reach a consumer before it returns from its hidden-state wait? Does a shared contraction overlap planning?

**Setup.** Run `JQ_BENCH_DEVICE=1 reports/m3/experiments/e2_timeline/run.sh`. Use one layer, five warmups and 30 separate traced eager calls for each case. Use natural internal routing and fixed uniform external IDs. Each call subtracts its earliest x_ready. Use the earliest observation for readiness and first arrivals, and the latest for last finishes and final combination. Times below are medians of those differences in [e2_timeline.json](results/e2_timeline.json) at rows[].median, in ns. A dash means that the external route has no router.

| Marker | Qwen3 ns | Shared external ns |
|---|---:|---:|
| x_ready | 0 | 0 |
| logits_done | 5856 | — |
| ids_visible | 9984 | 128 |
| plan_done | 14672 | 3136 |
| first_weight | 13792 | 2352 |
| last_w13 | 48768 | 25520 |
| h_ready | 45904 | 14512 |
| first_w2_weight | 16784 | 4560 |
| last_w2 | 62592 | 28752 |
| combine_done | 64960 | 30832 |

**qwen3_30b_a3b.** The median number of first W2 pages observed before a matching wait returned was 132.0 of 132.0. The median within-call lead was 26328 ns.

**shared_ext.** The median number of first W2 pages observed before a matching wait returned was 96.0 of 96.0. The median within-call lead was 9048 ns. Shared work spanned 1472 to 17568 ns. A median 64.0 shared warp intervals intersected the input-to-first-plan window.

**Interpretation.** A positive lead on matching rank, group and expert is direct evidence of producer lookahead relative to the waiting consumer. The counter may have reached its target before the consumer checked it. No timestamp identifies the exact transition. The shared interval includes command execution waits, so overlap does not establish simultaneous tensor-core use. Trace acquisition serializes first-page observation and copies data after each call.

### E3. Device calibration

**Question.** What costs are available to select a ring and code variants? Are the repeated probes consistent with [M2](../m2/REPORT.md)?

**Setup.** `JQ_BENCH_DEVICE=0 reports/m3/experiments/e3_calibration/run.sh` runs the four groups with five warmups and 30 samples per point. The committed profile comes from 7b667b2 before the compiler required one. To reproduce the old probe exactly, build that revision and invoke the driver from this report. The [method and units](../../docs/calibration.md) describe grids and interpolation. The sum of measured group durations was 2.63 s, excluding setup. Every raw point includes p10 and p90.

**Measurements.** [Stream](results/calibration_stream.json) covers 8, 16 and 32 KiB pages, 32–192 KiB in flight at 32 KiB intervals and 25%, 50% and 100% active ranks. The single-CTA first transfer took 992 ns cold and 416 ns on repeat. For the M2 comparison below, delivered TB/s uses depth four. Rates per active rank multiply by actual active ranks. [Sync](results/calibration_sync.json) values are ns. The M2 tight flag column uses its cross-far class as a reference. The calibration uses the extreme visible SM identifiers, so this is not a controlled pair match.

| Observation | M2 | M3 | Difference |
|---|---:|---:|---:|
| K6 16 KiB, 100% TB/s | 2.227 | 2.220 | -0.3% |
| K6 16 KiB, 25% TB/s | 0.986 | 0.983 | -0.3% |
| K6 32 KiB, 100% TB/s | 2.622 | 2.625 | +0.1% |
| K6 32 KiB, 25% TB/s | 1.618 | 1.659 | +2.5% |
| P6 gpu ns | 690.20 | 627.82 | -9.0% |
| P6 cluster ns | 500.30 | 502.50 | +0.4% |
| P6 barrier ns | 385.30 | 386.88 | +0.4% |
| P6 claim ns | 380.56 | 302.11 | -20.6% |
| P6 contended ns | 348.03 | 354.51 | +1.9% |

**Location control.** `JQ_BENCH_DEVICE=0 reports/m3/experiments/e3_calibration/run.sh claims` reran the same P6 contention kernel on one issuer and one work array with 33 counter offsets. Results in [claims.json](results/claims.json), rows[].ns_op.median, ranged from 287.1 to 413.1 ns. The range spans 126.0 ns, compared with the historical single-issuer difference of 78.4 ns. Counter address alone with the associated untimed gate is sufficient to cause a change of this scale. The physical addresses in the earlier calls are unavailable, so the explanation is plausible and unconfirmed. The [M2 P6](../m2/results/p6_signal.json) one-line 132-issuer p10–p90 range was 294.88–397.50 ns.

[Step](results/calibration_step.json), group.ss, measures 64 dependent resident steps with a wait after each on a single warpgroup. Each column below is ns per page.

| States | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 69.00 | 74.50 | 85.50 | 107.75 | 179.00 | 321.50 |
| 2 | 77.00 | 82.50 | 94.50 | 116.50 | 187.50 | 330.00 |

M2 P3 reported 708.7 cycles at N=8 for the local SS path. Its 16 KiB iteration accessed two row halves and included cluster participation. P10 S=1 handles one 8 KiB panel with no cluster protocol. P10 S=2 uses two states with one commit and wait for both states per panel. The two timings do not isolate the same operation. The large S=2, N=256 microbenchmark exceeds the production register budget. The legality pass excludes this combination.

[Dispatch](results/calibration_dispatch.json), rows[].cycles.median, reports queued minus direct cycles per command.

| Inline handlers | Run 1 | Run 4 | Run 16 | M2 switch run 1 |
|---|---:|---:|---:|---:|
| 1 | 143.8 | 187.3 | 198.2 | 297.9 |
| 2 | 145.0 | 172.0 | 178.8 | 341.7 |
| 4 | 192.2 | 211.0 | 215.7 | 377.2 |
| 8 | 269.0 | 275.6 | 277.5 | 397.8 |
| 16 | 292.6 | 297.1 | 298.5 | 407.3 |

The dispatch scalar is 187.31 cycles, the threshold is 9344 bytes and the endpoint estimate is 708.27 bytes per handler. The difference from M2 P8 exceeds 10% under the changed control. P8 used separate callees, a command ring and an average of individual direct-handler medians. P11 uses inlined code, a published array and the same grouped handler sequence on both sides. The result includes queue access and code-generation effects. It does not isolate instruction-cache penalties.

### E4. Code and resources

**Question.** How does production code size compare with the active handler estimate?

**Setup.** `JQ_BENCH_DEVICE=1 reports/m3/experiments/e4_code/run.sh` compiles all four default specs. The [inventory](results/e4_code.json) contains one row per entry point. The handlers object gives SASS bytes, peak live registers and local load/store instruction counts for each inline source frame. Allocated registers and spill bytes come from the enclosing ptxas entry. The attributed column sums step and epilogue frames only. All sizes are bytes except registers per thread.

| Spec | B | Estimate | Attributed | Whole entry | Registers | Stack | Spill writes / reads |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen3_30b_a3b | 1 | 2125 | 6736 | 78848 | 168 | 16 | 12 / 12 |
| qwen3_30b_a3b | 2 | 2125 | 6832 | 76288 | 168 | 16 | 16 / 16 |
| qwen3_30b_a3b | 4 | 2125 | 6832 | 76288 | 168 | 16 | 16 / 16 |
| qwen3_30b_a3b | 8 | 2834 | 5120 | 75520 | 168 | 8 | 8 / 8 |
| qwen3_30b_a3b | 16 | 5667 | 12480 | 92928 | 168 | 8 | 8 / 8 |
| qwen3_30b_a3b | 32 | 8500 | 24144 | 115840 | 168 | 8 | 4 / 4 |
| qwen3_30b_a3b | 64 | 8500 | 38160 | 131328 | 168 | 8 | 8 / 8 |
| qwen3_30b_a3b | 128 | 8500 | 63312 | 142848 | 168 | 8 | 8 / 8 |
| qwen3_30b_a3b | 256 | 8500 | 117936 | 198400 | 168 | 8 | 8 / 8 |
| qwen3_30b_a3b | 512 | 8500 | 117472 | 198272 | 168 | 8 | 8 / 8 |
| qwen3_30b_a3b | 1024 | 8500 | 117904 | 198400 | 168 | 8 | 8 / 8 |
| shared_ext | 1 | 2834 | 10960 | 64384 | 168 | 8 | 28 / 28 |
| shared_ext | 16 | 5667 | 24144 | 94336 | 168 | 48 | 100 / 144 |
| shared_ext | 128 | 8500 | 102224 | 176384 | 168 | 8 | 8 / 8 |
| small_f16 | 1 | 2125 | 5328 | 64768 | 168 | 24 | 20 / 24 |
| small_f16 | 8 | 2834 | 6240 | 61056 | 168 | 16 | 16 / 16 |
| small_f16 | 64 | 8500 | 40816 | 118528 | 168 | 16 | 16 / 16 |
| synthetic | 1 | 2125 | 5600 | 69504 | 168 | 16 | 16 / 16 |
| synthetic | 3 | 2125 | 5936 | 67072 | 168 | 24 | 20 / 20 |
| synthetic | 17 | 8500 | 26688 | 108800 | 168 | 16 | 12 / 12 |
| synthetic | 64 | 8500 | 40928 | 124928 | 168 | 8 | 8 / 8 |
| synthetic | 300 | 8500 | 122000 | 191616 | 168 | 8 | 8 / 8 |

**Observations.** None of these production builds emitted C7509 or C7510. The measured whole entries are larger than the dispatch microbenchmark budget. That budget applies to the estimated active handlers. The microbenchmark omits production planning, producers and epilogue work. Source locations can be shared across widths by optimization, so an individual attribution is approximate. A local access is not by itself evidence of a specific spill. Per-handler allocation and spill bytes remain unconfirmed.

## Open issues

- M5 must replace the provisional rules for `ring.page_k`, `ring.min_depth`, `ring.act_depth`, `router.gemv_max_tokens`, `select.replicate_max_tokens`, `select.task_tokens`, `states.per_wg`, `act.pair_min_n` and `combine.token_block`. The split size `router.kblocks_per_task` affects accuracy. Keep the two large skew regression cases.
- E1 shows substantial wide-bucket regressions. Per-rank load, dispatch, producer serialization and width padding require controlled M5 measurements. The present partition charges weight bytes only. M5 must include initial static load, costed snapping and tail claims.
- E3 and E4 show the limits of the small dispatch probe. M5 needs a production footprint model, a plan query and a sensitivity analysis for single-address claims. M4 must add move, reduce, retention, share and launch costs before those paths can be priced.
- The capture and synthetic suites ran without a local Qwen3 checkpoint. Repeat the opt-in test when that data is available. Runtime verification of the other architecture remains scheduled for M8.
