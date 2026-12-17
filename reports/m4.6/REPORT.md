# M4.6 scheduling infrastructure

## Summary

The compiler exports a versioned schedule for each bucket. The runtime
patches planning tables while preserving CUDA graph addresses. The
device planner exports its decisions for coverage and progress checks.
All 2,400 plans passed. The cost planner with claims missed both planning
targets. W1 natural default latency increased by 17.15% at B=1 and 14.84%
at B=1024 relative to M4.5 on the same card. The same-device repeat below
covers all four routes. E4 reports matched results across all five workloads.

## Delivery against Prompt 3

| Prompt | Implementation and check | Status |
|---|---|---|
| §§0–8 | [M4.5](../m4.5/REPORT.md) through 8c08bf0 | See its performance gaps and missing review documents |
| §9 | WP14–15 schedule, CLI, Python API and round trips | Passed migration and schema checks |
| §§10–11 | WP17–18 and WP22 integer water filling, placement and initial loads | Mechanisms tested, provisional costs |
| §12 | WP16 and WP19–21, D34, D36 | Matrix passed for exported assignments, claims restricted as below |
| §13 | WP22 and WP27a production measurements | Twelve groups refreshed, 48 low-quality fits |
| §14 | WP16 and WP23 export and prediction tools | Equal-page forecasts and dynamic pool estimates absent |
| §15 | WP26 and WP27d bounded sweep and transfers | 84 winners, one time limit |
| §16 | WP25 and WP27 framework checks and measurement | See E4 for eligibility, drift and exclusions |
| §17 | WP24 matrix and full gate | Partial pairwise coverage, optional checkpoint skipped |
| §§18–20 | Process, experiments and self-check below | See open items |

## Decisions

- M4.6-D01 Separate schedule selection from lowering
  - Where: WP14 and §9.7
  - Options: Introduce runtime storage immediately or move the existing choices through a module attribute first
  - Choice: First move selection into jq-choose-schedule. Preserve the existing per-config projection to keep emitted bytes comparable. Carry register allocations and layout parameters with each bucket.
  - Evidence: WarpRoles previously recomputed register allocations and WarpToSched consulted the original prefix policy across buckets. The four-spec migration check covers both consumers.
  - Impact: M5 replaces the rule chooser. Object lowering and emission consume the same schedule contract regardless of its source.
  - Commit: be53319

- M4.6-D02 Schedule file identity and derived values
  - Where: WP14 §9.5
  - Options: File basename or canonical layer description
  - Choice: Use the layer dimensions, routing and types as the spec identity since imported modules have no spec filename. Compute layouts after scheduling and compare any supplied derived object at export.
  - Evidence: The Python driver accepts both in-memory MoESpec and exported programs. Only the lowered layout contains aligned workspace ranges.
  - Impact: M5 can supply partial overrides without duplicating the layout calculator. M5 replaces rule defaults.
  - Commit: f5d1f46

- M4.6-D03 Separate panel layout from policy
  - Where: WP14 §§9.1 and 9.7
  - Options: Read policy during tile decomposition or express physical constraints before choosing a schedule
  - Choice: Treat SWIZZLE_128B as a layout requirement of both activation implementations. Defer combine blocking and register allocation to schedule selection. Enumerate tile choices using target dimensions and register capacity.
  - Evidence: Both registry entries accept only a 128-byte panel. The layer has one combine op but schedules can request distinct combine sizes per bucket.
  - Impact: M5 sets combine.tokens and per-bucket registers directly. Panel alignment is a physical constraint.
  - Commit: 8f69257

- M4.6-D04 Runtime schedule storage
  - Where: WP15 §§9.6 and 10.1
  - Options: Per-call allocation or a persistent tensor owned by each engine
  - Choice: Keep one byte tensor per engine. Use an ordered copy of the encoded bucket slice on the current stream. Reserve global partial storage for all runtime thresholds.
  - Evidence: A captured graph retains the original parameter pointer. The WP15 graph test changes the last block width after capture.
  - Impact: M5 can change runtime data without rebuilding the cubin. Later tables extend the shared layout.
  - Commit: ceb630a

- M4.6-D05 Materialize partition boundaries
  - Where: WP15 §10.1
  - Options: Compute boundaries at each use or share a table across producers and consumers
  - Choice: Planning threads compute both lines in parallel over workers and publish aligned shared arrays before emitting routed queues. Test the compiled prefix length before processing prefix flags in Partial.
  - Evidence: The zero-spill gate exposed repeated boundary calculation in PlanLines and Partial. The B=256 handler also retained seed exchange code with a zero prefix. Both paths use the same worker endpoints.
  - Impact: M5 changes boundary inputs. Partial ownership reads the resulting endpoints without evaluating the cost model. Arrays cost two words per worker plus two sentinels.
  - Commit: ceb630a

- M4.6-D06 Limit gather loop expansion
  - Where: WP15 register pressure
  - Options: Increase producer register allocation or bound inner-loop expansion
  - Choice: Unroll the gather chunk loop by four. Preserve the panel count, width, states and activation ring.
  - Evidence: The default build spill gate failed at the two widest single-panel entries. Changing only the gather loop eliminated spills in both isolated entry builds. Register redistribution alone did not.
  - Impact: M5 can vary width and PageK independently. The unroll factor is internal to the gather implementation.
  - Commit: ceb630a

- M4.6-D07 Snapshot immutable device queues
  - Where: WP16 §14.3
  - Options: Stop after planning or continue through the epilogues
  - Choice: Complete the launch and snapshot command and fill storage at the planner publication barrier. Use the compiled shared layout as the debug image layout. The optional launch pointer selects export.
  - Evidence: The forced internal and external tests compare output bits and inspect device-produced queues, including cut and prefix cases. The graph test observes a new width through the same engine.
  - Impact: M5 can inspect plans without a host partition algorithm. Cost water levels and pool descriptors will extend the image as they become available.
  - Commit: e444b7d

- M4.6-D08 Order active experts in histogram storage
  - Where: WP17 §10.3
  - Options: Pad a sorting network or rank active experts directly
  - Choice: Rank by count descending then ID ascending across the planning threads. Use the last two planes of the retired warp histograms for the reordered IDs and cumulative block counts.
  - Evidence: The forced external cases exercise holes in the ID table and the exported queue checker compares the ordered keys. The rank computation requires no scratch expansion and works for non-power-of-two counts.
  - Impact: M5 can change expert_order at runtime. The rank computation has quadratic total work in active expert count, to be measured in E1.
  - Commit: fbdf89b

- M4.6-D09 Queue capacity under unequal load
  - Where: WP17 §§10.4 and 14.3
  - Options: Average-sized shared queues or per-stream workspace slices
  - Choice: Reserve a complete routed domain plus static work per stream in the workspace. Keep block-scope publication tails in shared memory. Use 32-bit fill indices and read the immutable queues directly for plan export.
  - Evidence: With one zero initial load and every other load above total work the first worker can receive every row. A per-worker average plus two cannot bound this case.
  - Impact: M5 may choose arbitrary valid initial loads without recompiling. Workspace and global queue traffic increase. Measure the latency impact in E1.
  - Commit: 617ab5d

- M4.6-D10 Integer water level and pricing
  - Where: WP17 §§10.2–10.5
  - Options: Per-page storage or expert prefix plus closed-form row sums
  - Choice: Use compact expert prefixes and first, body and tail row prices. Charge command at the first page and finish at the last. Use a group reduction for the minimum integer water level and clamp cumulative budgets to the domain. Resolve ties toward the later row boundary.
  - Evidence: The maximum row count scales with batch and hidden size. Three row prices suffice for uniform and fit under either traversal.
  - Impact: M5 replaces synthetic integer coefficients and explicit worker loads. The device consumes the same tables and returns predicted worker costs.
  - Commit: 617ab5d

- M4.6-D11 Producer state across planning
  - Where: WP17 §10.4
  - Options: Keep cursor and pipe state live or stage them at the producer handoff
  - Choice: Save cursor and phase times depth plus index in two words per ring. Instantiate the same producer loop before and after the common planner.
  - Evidence: The first gate reported spills for Qwen3 B=128, synthetic B=300 and shared_ext B=16. Separating the two lifetimes eliminated the spills in isolated builds.
  - Impact: M5 can change the planner inputs independently of the saved producer state. Geometry and accumulator sizes are preserved.
  - Commit: 617ab5d

- M4.6-D12 Static unit numbering and placement
  - Where: WP18 §11
  - Options: Number commands or logical units
  - Choice: Number logical units in key order. Partners share a worker and replicas use a fixed local WG. Store one assignment per distributed unit. Keep original per-contract round-robin owners and sort each stream by key after placement.
  - Evidence: The two partners consume one shared activation. Replicated selection signals a local planner and every CTA needs its own copy.
  - Impact: M5 provides placement, participating count and explicit owners. Unit charges and ready time require the WP22 production calibration.
  - Commit: 8b465bd

- M4.6-D13 Prefix indexing
  - Where: WP18 §11.3
  - Options: Derive the slot from expert ID or index dense per-CTA lists
  - Choice: Use the maximum assigned count for seed storage and a reverse index for arbitrary expert assignments. Keep the modulo arithmetic for the modulo rule.
  - Evidence: A concentrated table can place more than ceil(E/grid) experts in a CTA. The planner and partial receiver must agree on the same source.
  - Impact: M5 supplies any in-range owner per expert subject to the shared-memory check.
  - Commit: 8b465bd

- M4.6-D14 Project merged boundaries
  - Where: WP19 §§12.1–12.3
  - Options: Rebuild ownership in the partial handler or project a single expert-major boundary onto two line coordinates
  - Choice: Find one expert-major boundary. Project the two consumed page counts to the existing line arrays. Emit in expert-major order and carry both resident phases across experts.
  - Evidence: Each projection is monotone. Partial owners use the same line-local coordinates for both orders. No per-page or host data structure is needed.
  - Impact: M5 sets runtime.order. One water level is exported for merged.
  - Commit: 40745e8

- M4.6-D15 Claim publication and storage
  - Where: WP20 §12.4
  - Options: Recycle entries or use a statically bounded claim area
  - Choice: Append to the existing worst-case workspace slices. The CLAIM entry hands ownership to one leader. Keep static tail snapshots for export. Use the invocation counter reset by the last CTA.
  - Evidence: Any stream can own the entire domain under explicit initial loads. Removing whole experts from the static domain frees at least one slot per claimed row. Lookahead changes publication time only.
  - Impact: M5 selects phi and lookahead. Initial claim legality uses unpaired streaming rows without ring seeds to preserve single-writer handoff.
  - Commit: 43bca98

- M4.6-D16 Runtime eviction priorities
  - Where: WP21 §9.3
  - Options: One global hint or two hints for each projection
  - Choice: Use separate weight and activation hints on router, both shared projections and both routed projections. Reuse-sensitive weight priority is an explicit menu value.
  - Evidence: The publication path already has a reuse flag. Weight TMA accepts policy operands and the same feature supports activation TMA and gather.
  - Impact: M5 can choose eviction priorities independently per operand. PTX treats the priorities as hints. Physical retention is unconfirmed.
  - Commit: 2b45938

- M4.6-D17 Production trace for unit fitting
  - Where: WP22 §13.1 and WP23 §14.1
  - Options: Infer command size from the bucket or record the issued command
  - Choice: Collect page, row and block coordinates and epilogue cycles before fitting. Use controlled duplicate blocks of each live expert to observe first=0. Use the planning entry after routing visibility as the start marker.
  - Evidence: Cut fragments can have different lengths in one bucket. A separate finish interval makes the fixed and finish contributions observable on complete rows.
  - Impact: M5 can fit page, first-block and finish terms using device records. The trace ABI grows and requires a new trace-overhead measurement.
  - Commit: 08835cc

- M4.6-D18 Sampling the production kernel
  - Where: WP22 §13
  - Options: Full Cartesian sweep or measure legal shapes with multiple page counts
  - Choice: Sweep depth by changing the input and intermediate dimensions at fixed tile geometry. Fit the measured finish interval separately then use nonnegative least squares for page and command terms. Use medians by page count for the fit and retain residual quantiles.
  - Evidence: A complete row has a constant finish indicator. Fitting both the intercept and that indicator from duration alone is rank deficient. Different layer dimensions provide distinct page counts.
  - Impact: M5 can consume coefficients and inspect fit diagnostics. Unmeasured combinations must be visible in the report.
  - Commit: c522cff

- M4.6-D19 Interpolating production measurements
  - Where: WP22 §13.2
  - Options: Predict on the observed grid only or interpolate within the grid
  - Choice: Interpolate planner latency by batch and by the fraction of reachable experts above the concentrated case. For a fixed width count scale cycles by requested SASS bytes divided by measured bytes.
  - Evidence: The reach of B tokens is bounded by B times top-k. The dispatch grid has one measured code size per width count, so it cannot independently identify a code size slope.
  - Impact: M5 can query the production coefficients. The proportional dispatch estimate needs validation off the measured curve.
  - Commit: c522cff

- M4.6-D20 GPU lifetime in the gate
  - Where: WP22, tests/e2e/conftest.py
  - Options: Keep every packed layer live or cache artifacts separately
  - Choice: Hold the most recent layer and reuse compiled artifacts across all cases.
  - Evidence: The session fixture retains multiple full Qwen3 weight sets. All available GPUs had less than one tenth of memory free during the first calibration trials.
  - Impact: M5 can run the same test matrix on a shared device. No cases or assertions change.
  - Commit: c522cff

- M4.6-D21 Runtime table inputs
  - Where: WP22 §§10.2, 11.4, 13.3
  - Options: Reopen the calibration file or retain estimates with the artifact
  - Choice: Retain per-bucket nanosecond estimates in derived, including the four planner cases. Encode the runtime table from the selected case with an integer scale that leaves room for rounding. Equal pages uses normalized prices. Cost mode uses measured estimates unless an explicit table overrides them.
  - Evidence: A captured graph update has only the compiled schedule and a fixed-size buffer. Static placement precedes runtime overrides.
  - Impact: M5 replaces the width and first-block estimates, tie choices and active-count estimate. The encoder is shared by both entry points.
  - Commit: 747b9d0

- M4.6-D22 Trace predictions and producer accounting
  - Where: WP23 §14
  - Options: Infer work on the host or record planner estimates at publication
  - Choice: Use trace-only command slots in workspace. Publish the estimated charge before releasing each command. Emit completed worker bounds on the control warp and count failed polls per ring separately from issue duration.
  - Evidence: Producer cursors interleave several streams. One wall-clock interval would charge work on other rings as waiting.
  - Impact: M5 receives measured poll cycles, dispatch and finish intervals plus device estimates. The host only converts integer units.
  - Commit: bca3fcb

- M4.6-D23 Plan matrix inputs
  - Where: WP24 §17.3
  - Options: Compile each routing separately or capture natural routing once for replay
  - Choice: Run natural input with internal routing and use the external entry for controlled distributions. Use the same compiled claims configuration for every runtime variation. Compare identical routes to the first uncut result. Use the seven nonzero linear forms on three bits for a pairwise array of eight compile and runtime configurations.
  - Evidence: Device snapshots include commands, fills and pool membership. Runtime updates preserve the compiled bucket geometry.
  - Impact: M5 can run a full property matrix without recalculating partitions on the host.
  - Commit: 41925fd

- M4.6-D24 Combined prologue and shared projection register budget
  - Where: WP25 §§7.3, 16.1
  - Options: Keep the original split or transfer one producer register quantum
  - Choice: Set the rule input for internal shared layers to 120 producer registers and derive the compute allocation from the target budget.
  - Evidence: The initial workload test failed for W5. Inline disassembly located local accesses around the shared tail and combine. A policy override removed spills without changing widths or states.
  - Impact: M5 replaces the rule with kernel.registers. The manifest exposes both spill counters.
  - Commit: aecfd32

- M4.6-D25 Shared benchmark inputs and admission
  - Where: WP25 §§16.1–16.7
  - Options: Regenerate in each process or share serialized tensors
  - Choice: Use one cached tensor set per case, one isolated process per installation and a private JSON response pipe. Admit experts with the e2e assertion and full layers with the routing oracle. Treat W4 hot:8 as uniform over all experts.
  - Evidence: W4 has exactly eight experts. Framework Python and Torch versions differ. An editable finder intercepted a legacy install during admission.
  - Impact: M5 can benchmark schedules using the same data and checks. No search result feeds the rule.
  - Commit: aecfd32

- M4.6-D26 Triton tuning
  - Where: WP25 §16.3
  - Options: Bundled configs or local tuning through the installed override APIs
  - Choice: Check the versioned expert configuration first. Search the Cartesian grid in compare/tune.py for missing shapes, skipping Triton resource errors. Separate untuned and event results from graph rankings.
  - Evidence: Both installed frameworks accepted an override under graph replay and rejected an oversized candidate. Their source tuning scripts were absent.
  - Impact: M5 can reuse per-shape configurations. The grid is independent of the Jacquard chooser.
  - Commit: aecfd32

- M4.6-D27 SGLang bitmap routing and grouped compilation
  - Where: WP25 §§16.3–16.5
  - Options: Use native fused experts alone or include triton_kernels
  - Choice: Use the installed bitmap constructor with the actual int32 indices and unchanged gate probabilities. Give the grouped closure the worker's total specialization budget.
  - Evidence: The int16 trial produced invalid permutation entries. Int32 passed W1 through W4. There are more distinct static shapes than Dynamo's per-function default.
  - Impact: M5 can compare against both SGLang operators independently when they pass admission.
  - Commit: 20cc83a

- M4.6-D28 Cross-mode schedule transfer
  - Where: WP25 §§15.3 and 16.8
  - Options: Omit cross-mode cases or normalize absent prologue fields
  - Choice: Encode MMA, one split and distributed SELECT only when transferring to external routing. Preserve every other field.
  - Evidence: The external schedule validator rejects GEMV, multiple splits and replicated selection because no router executes.
  - Impact: M5 can replay natural schedules for expert-only measurements. Revalidation is required after transfer.
  - Commit: 20cc83a

- M4.6-D29 Handwritten initial schedules and contrasts
  - Where: WP26 §§15.1 and 19.2 E1
  - Options: Fix all geometries or use the legal rule geometry as the search starting point
  - Choice: Apply the table in bench/schedules/README.md to each shape. Use separate independent workers, streaming activation and one receive slot for E1 contrasts.
  - Evidence: M4.5 E3 shows that pairing helps on large W1 batches and that forcing resident mode has a cost. The planner requires independent workers for claims.
  - Impact: M5 replaces template decisions and table values. Manual winners never change the rule chooser.
  - Commit: dbef315

- M4.6-D30 Search acceptance and termination
  - Where: WP26 §§15.2–15.3
  - Options: Estimate noise within one graph or with repeated captures
  - Choice: Use two graph medians and normalize their difference by their mean. Require improvement above both twice the larger noise and one percent. Save each accepted schedule atomically and stop after two rounds or 1200 seconds.
  - Evidence: jqbench.timing returns median and quantiles. Repeating capture includes capture-to-capture variation. Interrupted candidate evaluation must preserve the incumbent.
  - Impact: M5 can reuse the measurements and transfer matrix independently of the rule chooser.
  - Commit: dbef315

- M4.6-D31 Exclude forecast reads from dispatch
  - Where: WP27 §§13.1 and 14.1
  - Options: Fetch the estimate while decoding the opcode or read it at trace publication after the end timestamp
  - Choice: Pass the prediction address to TraceWriter and dereference it when writing the trace record. The estimate is indexed by immutable command sequence.
  - Evidence: The clean 20cc83a dispatch sweep measured 973.75 cycles at one width, up from 53. The intervening estimate load from global workspace was inside the measured interval.
  - Impact: M5 consumes the same predictions and can use the corrected dispatch interval. Refresh the trace calibration with the new boundary.
  - Commit: ac65c9a

- M4.6-D32 Search trace capacity
  - Where: WP26 §15.2
  - Options: Reduce the candidate space or increase the diagnostic buffer
  - Choice: Reserve 12288 records per warp for traced trials only.
  - Evidence: The first W2 B=64 natural page-size trial overflowed 4096 records. At 64 elements per page both projections issue many more fills.
  - Impact: M5 can use the same search instrumentation. Ordinary timing and the chooser use the original settings.
  - Commit: ac65c9a

- M4.6-D33 Manual output admission
  - Where: WP25 and WP26, §§15.3 and 16.7
  - Options: Share default admission or admit each manual method separately
  - Choice: Test both manual methods on uniform inputs at B=8 and 64. Use the external W1 uniform winner or W2–W5 hot:8 winner for manual, and the natural winner for manual-natural. Check each actual scheduled point again. Use reported router splits when available.
  - Evidence: W2–W5 have no uniform sweep. router_bounds uses H / splits + splits - 1 and one split bounds an unspecified tree.
  - Impact: M5 can use the same independent admission and split-aware error bound.
  - Commit: 36dc60a

- M4.6-D34 Single-use cut credits
  - Where: WP27 and §12.2, StateTransfer, Partial, Schedule and plancheck
  - Options: Grant a credit at receiver execution or reserve each credit before execution
  - Choice: Give each projection its own slots. Index local sends by source group, reserve the final logical worker for the incoming cluster edge, and use the dedicated global positions for prefixes. Remove sender waits.
  - Evidence: The old sender waited on a larger page key. test_partial exercises two preceding fragments and test_state_transfer exercises all three scopes. See the single-writer proof in docs/design.md.
  - Impact: M5 sets receive_slots and channel costs. Local delivery consumes one tile per group per projection. Prefix publication requires global traffic.
  - Commit: 00c4119

- M4.6-D35 Price intermediate width specializations
  - Where: WP27 and §§7.1, 13.2, RuleChooser
  - Options: Retain every width or price incremental dispatch against avoidable padding
  - Choice: Preserve both extremes. Visit intermediate powers of two from large to small. Give each candidate length equal weight and use the padded first-page unit costs on both lines to estimate the time spent on unused columns. Use the measured code footprint at each count to price the additional dispatch.
  - Evidence: WP27 dispatch measured 60 to 132.5 cycles for one through six widths. tests/lit/emit/schedule.py increases the synthetic penalty to test the field response and explicit override.
  - Impact: M5 replaces the equal-frequency prior and the proportional padding assumption. It can override the entire width list.
  - Commit: d857fac

- M4.6-D36 Model the publication of claimed work
  - Where: §12.5 and python/jacquard/tools/plancheck.py
  - Options: Model completed rows only or introduce a ticket node before each claimed row
  - Choice: Use one issue node per observed ticket. Order issues globally and gate both operand fills on publication. For lookahead one, the next issue precedes the current row and follows completion of the prior row.
  - Evidence: RoleLoops.h issues the first ticket after static work, then conditionally publishes the next fill before the current event wait. test_plan_matrix exercises both lookahead settings.
  - Impact: M5 can check observed placement and advance publication for both lookahead values with the same exported plan.
  - Commit: 1756e13

- M4.6-D37 Read the M1.5 router extent from its own artifact
  - Where: §16.3 and bench/compare/worker.py
  - Options: Assume a split count or read the shape of the legacy FP32 partials buffer
  - Choice: Divide its byte count by the number of bytes in one complete logit plane. Repeat the entire W1 full mode with all eligible methods.
  - Evidence: M1.5 CudaEmitter emits one kernel and a workspace buffer table. GraphToTile sizes partials as splits times Bmax times experts. B=1,8,64 passed the internal oracle after the correction.
  - Impact: The benchmark reads the historical format without changing any M5 inputs.
  - Commit: 3eb507b

- M4.6-D38 Read per-bucket router splits for M4
  - Where: §16.7 and bench/compare/worker.py
  - Options: Use a fixed bound or read the actual emitted split count
  - Choice: Read Splits from the exact M4 kernel.cu bucket namespace and fail if absent.
  - Evidence: ObjectEmitter emits Splits per bucket. The installed M4 artifact reports one at B=1,2,4 and 32 at B=8 and above. All eleven powers of two passed the router and output checks.
  - Impact: No change to the M5 contract. Current Jacquard reads its schedule directly.
  - Commit: dd72a9f

- M4.6-D39 Map the shared input files once per workload
  - Where: §16.5 and bench/compare/worker.py
  - Options: Deserialize each complete layer for each round or reuse a CPU mapping
  - Choice: Map layers on demand. Drop the mappings when the workload directory changes. Each invocation still gets fresh GPU tensors before graph capture.
  - Evidence: The W2 layer spans 4.6 GiB. Plain deserialization copied this input for every method and round. A byte comparison of all 17 first-layer tensors on W1 through W5 passed.
  - Impact: The timing interval and M5 fields are unchanged.
  - Commit: this change

## Deviations

The E4 exclusions table records each rejected backend and case count.
Event-only methods and persistent drift are identified in the E4 tables.

WP27j exceeded the gate target by 178 seconds. Pytest used 1953.29 s,
lit 0.61 s and CUDA library tests 12.85 s. The WP27c split below also
applies to this run. Keep every case. The first comparison process
spent considerable time deserializing W2 weights and used the incorrect
historical routing metadata described in D37 and D38. Keep only its W1
expert results. Repeat the other nine tables with D39 on the same GPU.

The same-device delta study below identifies 41 changes outside ±3%.
Individual instruction costs and hardware cache effects remain
unconfirmed. E4 uses separate diagnostic GPUs for traces. All ranked
comparisons use one GPU. The first manual trace invocation at d857fac
found no schedule files and produced only headers. The rerun uses the
published schedules at ec67cc1. The staged scan initially omitted the
registry build target. The next trial found the active installation's
compiler through Python metadata, causing an illegal address during
output checking. The new script checks that Python and the compiler
resolve to the same per-revision package. Only successful clean runs
are included.

WP27c exceeded the 30 minute gate budget by 130 s. Pytest accounted for
1894.65 s, lit 0.63 s and CUDA tests 15.67 s. The remainder covers build,
lint and driver overhead. For independent devices, split the full plan
matrix from the other e2e tests and keep the full case lists. This run
kept every test. W5 B=1024 natural used the §15 time limit.


E2 records the missed planning targets, high trace overhead and the
merged-order slowdown. See E1 for the original credit implementation
and D34 for the revised protocol. The search uses the original
ac65c9a calibration. Derived prices can change after the WP27 refresh.


The preliminary WP27 calibration on 20cc83a exposed a trace-only estimate
read inside dispatch. See D31 and [six width counts](results/before_dispatch.json).
The first M4.5 comparison launch used the current jqbench library with
the old compiler and stopped on its unsupported schedule keyword. The
successful rerun loads each release's own jqbench and Jacquard libraries.


WP25 uses the prompt shapes and BF16 logits. No local checkpoint config
was found. W4 hot:8 equals uniform. The installed vLLM and SGLang wheels
lack their benchmark scripts. The explicit override grid in compare/tune.py
is a reconstruction and its equivalence to upstream is unconfirmed.
VanillaMoE and torch-eager use dynamic torch.where and run with events
after development capture failures. Exclude them from graph rankings.
TRTLLMGen requires fp8 block scales or NVFP4 in create_moe.py. MPK's
persistent_kernel.py registers moe_mul_sum_add_sm100 for the combine
operation. No SM90 standalone W1 adapter was verified.


WP24 pairwise coverage spans pair, inflight depth, producer count, PDL,
packed versus LPT placement, traversal and partition rule. The full
plan matrix uses global cuts. The individual tests for other fields
do not establish all pairwise combinations of all schedule fields.


WP23 emits worker forecasts for cost partitioning. Equal pages has no
nanosecond forecast. Estimates cover routed RUN commands. Worker forecasts
cover the static segment of the routed domain and omit the dynamic pool.
Producer waits count failed poll cycles on the respective ring. The report
measures invocation span from the first entry to the last trace timestamp.


WP22 uses the closest sampled tile for shapes off the measured unit
grid, scaling the page cost by states and page depth and scaling the
finish by accumulator size. The static GEMV and SELECT estimates use the
first projection as a proxy. Cut estimates use the three sync probes.
These estimates are provisional and M5 replaces them. WP22 retained all power-of-two candidates. D35 now accounts for dispatch and padding. The initial schema 3 file
joins the matching clean M3, M4 and M4.5 group results with the WP22
production measurements. WP27 refreshed all groups at ac65c9a.


WP22 samples three traces after three warmups for each point. The
stream grid covers the two-stage power-of-two widths for one state.
Two states and resident mode currently have one sample geometry each.
The provisional calibration does not establish the accuracy of interpolation
for other geometries. Two trial launches stopped before sampling because
the idle check reported GPU utilization above 5%.

WP20 initially restricts claims to unpaired, streaming workers with no
ring seed. Paired workers require a shared claim handoff. Resident
activation requires a phase handoff. A pooled row must include all pages,
which precludes a separately executed ring prefix.

WP19 initially modeled row-level rendezvous. D34 removes the reverse
credit wait and increases shared storage for local delivery. The E1
measurements at ac65c9a predate this change. Prefix fragments now use
their existing global slots for all topologies. The submission with
two-sided handoff allowed local prefix delivery.
WP20 checks the observed ticket order. Alternative claim assignments are not exhaustively simulated.

WP18 initially used page counts for static placement. WP22 added
calibrated ready time and derived loads. WP17 accepts explicit integer tables and uses
unit pages with zero static loads for the equal-pages ablation.

WP14 introduces file fields alongside the mechanisms that consume them.
WP15 moves snap, push limit, traversal and blocks to a persistent runtime table.
WP17–22 added cost, placement, claims and cache fields.

## Process

WP13 at 8c08bf0 passed scripts/check.sh in 448 seconds and was pushed before WP14.
WP14's selection refactor at be53319 passed scripts/check.sh in 392 seconds.

WP14 schedule files at f5d1f46 passed scripts/check.sh in 410 seconds.
WP14 policy isolation at 8f69257 passed in 382 seconds. All three WP14
commits were pushed together.

WP15 at ceb630a passed scripts/check.sh in 381 seconds and was pushed.
WP16 at e444b7d passed scripts/check.sh in 417 seconds and was pushed.
WP17a at fbdf89b passed scripts/check.sh in 387 seconds. WP17b at 617ab5d passed in 381 seconds and pushed both commits.

WP18 at 8b465bd passed scripts/check.sh in 404 seconds and was pushed.

WP19 at 40745e8 passed scripts/check.sh in 398 seconds and was pushed.

WP20 at 43bca98 passed scripts/check.sh in 427 seconds and was pushed.

WP21 at 2b45938 passed scripts/check.sh in 431 seconds and was pushed.

WP22a at 08835cc passed scripts/check.sh in 419 seconds.

WP22b at c522cff passed scripts/check.sh in 426 seconds.

WP22c at 747b9d0 passed scripts/check.sh in 436 seconds. The three WP22 commits were pushed together.

WP23 at bca3fcb passed scripts/check.sh in 448 seconds and was pushed.
WP24 at 41925fd passed scripts/check.sh in 1271 seconds and was pushed.

WP25a at aecfd32 passed scripts/check.sh in 1633 seconds. WP25 remains open through baseline preparation.

WP25b at 20cc83a passed scripts/check.sh in 1647 seconds. Pushed
aecfd32 through 20cc83a. The complete tuning grid runs independently
of the manual sweep. Both sets of outputs are inputs to E4.

WP26a at dbef315 passed scripts/check.sh in 1589 seconds and was pushed.
WP26c at ac65c9a passed in 1553 seconds and was pushed. Both gates passed
27 lit tests, 26 library tests and 268 pytest cases with one optional
checkpoint skip. The intervening run passed its tests but its staged tree
changed during execution and no commit used that result. Use ac65c9a
and its private installation for the replacement sweep and mechanism runs.

WP27a at 36dc60a passed scripts/check.sh in 1705 seconds and was pushed.

WP27b at 00c4119 passed scripts/check.sh in 1743 seconds and was pushed.

WP27c at d857fac passed scripts/check.sh in 1930 seconds and was pushed.

WP27d at ec67cc1 passed scripts/check.sh in 1662 seconds and was pushed.
An independent clean build passed in 1608 seconds. WP27e at 1756e13
passed in 1689 seconds and was pushed.

WP27f at 5a67223 passed scripts/check.sh in 1651 seconds and was pushed.

WP27h at 3eb507b passed scripts/check.sh in 1756 seconds and was pushed.

WP27j at dd72a9f passed scripts/check.sh in 1978 seconds and was pushed.

WP27k at 7796ef1 passed scripts/check.sh in 1758 seconds and was pushed.
WP27i publishes the E4 tables after its own successful gate. Its commit
body records the elapsed seconds. Use git log -1 --format=%B -- reports/m4.6/REPORT.md.

## Test results

The initial W1 full comparison used a one-split bound for M4 because
its manifest omitted the router split count. D38 reads each compiled
bucket. The rerun includes this correction and the M1.5 correction.


The first W1 full-layer comparison at ec67cc1 incorrectly looked up
kernels in the single-kernel M1.5 manifest and excluded that method.
The first adapter trial also missed the buffers nesting. D37 reads
workspace.buffers.partials and validated the eight splits at B=1,8,64.
Discard the original full W1 table and repeat all methods on GPU 1
using measure --workloads W1 --modes full.


The independent clean build at 1756e13 passed in 1709 seconds. The clean build at 7796ef1 passed in 1756 seconds. See [check.log](check.log).

WP27e passed 27 lit tests, 26 CUDA library tests and 268 pytest cases.
One optional checkpoint test was skipped. The first independent clean
tree at ec67cc1 had an untracked install symlink. The driver stopped
before building. Moving the LLVM symlink under the ignored install
directory allowed the clean build to run.

The independent WP27 transfer build initially omitted the CUTLASS
include path. Recompiling with the repository include path fixed the
build. Both test_partial and test_state_transfer passed on GPU 3.


The W2 B=64 natural sweep aborted in decode_records on trace overflow. Discard the incomplete point and repeat with D32. The first
capacity change to 32768 would exceed the signed workspace byte limit.
The 26b gate started with this value and cannot certify the corrected
change. Restart the full gate. Discard the preliminary sweep and mechanism
measurements because rebuilding the editable installation during the
sweep could change the trace executable. Use an isolated package per run.

WP25a and WP25b each passed 27 lit tests, 26 CUDA library tests and
268 pytest cases. The optional checkpoint case was skipped.


WP25b development checks found invalid permutation entries in an int16
SGLang bitmap trial. The int32 version passed expert checks at B=8,64
and full-layer B=8 for W1–W4. W5 fails compilation of tl.arange with
N_EXPTS_ACT=6 in the installed triton_kernels. Keep the admission error
for that backend. FlashInfer CUTLASS completed its initial JIT.


The initial WP25 gate failed 11 lit cases when the rule dereferenced the
optional shared width in hand-written IR. Guard its presence before reading it.

WP25 initially passed seven of eight workload cases. W5 internal failed
the spill check at 256. After D24, the targeted rerun passed all W5
internal buckets and the output check. The first legacy admission loaded
the wrong Python source through the editable finder. With isolated imports,
both legacy versions passed B=3 in both modes. VanillaMoE registers its
routing method as a child. Indexing only the expert modules fixed the
initial weight binding error. Capture failed on its dynamic selection and
left the Torch 2.7 allocator unusable. Torch eager also failed capture.


WP24 targeted pytest runs of tests/e2e/test_plan_matrix.py passed all 50
bucket and distribution cases, each checking 48 device plans. Both
internal and external invariance tests passed with 61 valid tokens.
These compare every output byte to the default after checking that
default against the reference. The internal check includes ids and weights.


A targeted rerun of the forecast comparison hit CUDA OOM on GPU 0.
The workspace required 1.91 GiB while only 1.65 GiB remained. A rerun after the device cleared passed including the comparison with dump_plan.


WP23 trace trials at 88 and 80 bytes both exceeded the signed workspace
limit for the 16384-entry tail width case. The regular trace test passed.
Use a 72-byte discriminated payload. Forecast markers use the finish word
for the water level and the extra words for finish and base. RUN uses
the first extra word for the estimate. Producers use both for empty and
event polling. Claim markers carry a ticket in the first word.


The initial unit trial requested both resident projections at N=32
and exceeded the shared-memory limit at B=64. Use N=8 for the resident
series so all three depths fit. No trial results enter the calibration.

The first WP20 test reached the empty export placeholder. Added pool
metadata and ticket export. The replay test checks the zero-fraction
reference against eight order, partition and lookahead combinations.

The initial WP18 lit run passed 26 tests and failed sched/cuts.mlir.
The verifier diagnosed a missing expert with different wording. Keep the
field diagnostic and add the missing-expert detail.

WP17b's first gate failed after 581 seconds. The three zero-spill
assertions in D11 failed. The remaining 201 pytest cases passed with
the optional checkpoint skipped. The inline audit attributed local
instructions to planner and producer frames on all three and to partial
handoff on synthetic. D11 separates the two producer lifetimes.

The concentrated graph replay passed the output check but overflowed
the default trace shard. A trial at 32768 entries exceeded the signed
workspace extent. A second test at 8192 overflowed. The test uses 24576 entries per warp for this bucket.

The first WP17b GPU property run exceeded the test writer's 1024 entries
at E=128 B=1024 on the skew distribution. Bounding the test storage by
all rows, expert waits and END fixed the failure. Both traversal orders
passed the 40 input combinations with synthetic prices and unequal loads.
The test checks coverage, minimum feasible water level and actual row
charges against the device predictions.

WP17a's first gate failed after 426 seconds. The checker concatenated
paired queues as consecutive worker intervals. Global, paired and prefetch
external cases and the paired internal case exposed the duplicate walk.
Check monotonicity across workers independently for each partner index.

The second WP16 gate failed in 414 seconds. Moving the snapshot to the
planner still caused spills on Qwen3 B=32, synthetic B=300 and shared_ext
B=16. Compile snapshot support only for debug or trace artifacts. The
launch pointer controls export independently of ordinary tracing.

WP16's first full gate failed at 379 seconds on Qwen3 B=256 and
synthetic B=300. The CTA exit snapshot extended register lifetimes
through the compute loop. Moved it to the planner publication barrier.

The WP16 export run passed 13 targeted cases in test_mechanisms.py,
covering six forced schedules in each routing mode and a graph replay.
The output check is bitwise. The only WP15 skip was the optional checkpoint.

The third WP15 gate failed in 399 seconds with spill assertions for
synthetic B=300 and Qwen3 B=1024. D06 addresses both failures.

The first WP15 gate failed after 489 seconds. The zero-spill checks failed
for small_f16 B=64, synthetic B=17 and Qwen3 B=256. The optional checkpoint
was absent. D05 addresses planner and handoff register pressure without
changing the width or register budget. The gate still requires zero spills.

A second gate stopped at the C++ build because encodeFraction followed its first caller. Moved the definition before merge.

WP15 initially failed CUDA compilation because the conditional selection
of a constexpr line referenced host storage. Constructing the selected line
by value corrected it. Two lit assertions needed the new global partial
event region and handlers. The graph replay test changes a 40-column
tail to 8 columns through the runtime buffer and checks identical output.

Two negative lit tests initially failed after policy parsing moved to
jq-choose-schedule. The sigma case ended before selection and the type
error fixture omitted the prologue object. Both now reach the intended
diagnostic. All 27 lit tests passed after correction. The combine test
now checks invalid top-k in tile IR. Token blocking is a bucket field.

The first WP14 lit run exposed two issues. A width assertion depended on
adjacent attribute spelling, and the unsupported-target diagnostic was
masked by cluster selection. Split the assertion and resolve the step
registry entry before cluster selection. All 26 lit tests then passed.

## Experiments

### E1. Mechanism costs

Run `JQ_RESULTS=/tmp/jq45/out26c CUDA_VISIBLE_DEVICES=3 bash reports/m4.6/experiments/mechanisms/run.sh`
on ac65c9a. [Raw records](results/mechanisms) contain 420 W1 and 100 W5
points with no validation failures. [Per-case results](results/mechanisms.md)
include all placements, snap channels, pool fractions and both lookaheads.
Use `bash reports/m4.6/experiments/tables/run.sh calibration/*.json` for
the tables. Each case uses the median of two graph measurements, each
with five warmups and 50 replays. Compare each point with cost partitioning
on the same shape, batch and route. The following changes are medians
of those 20 paired ratios per mechanism.

| Workload | Single change | Median change | Faster cases |
|---|---|---:|---:|
| W1 | Equal pages | −5.70% | 13 |
| W1 | Zero static loads | −0.49% | 14 |
| W5 | Zero static loads | +8.55% | 4 |
| W5 | Packed | +8.72% | 4 |
| W5 | LPT | +5.04% | 8 |
| W1 | Claims 0.1, lookahead 1 | −10.92% | 14 |
| W1 | Claims 0.2, lookahead 0 | −19.45% | 16 |
| W1 | Merged order | +1982.44% | 0 |

The W1 geometry fixes pair 1, PageK 64, depth 2, a local receiver,
claim support and widths through min(64, max(8, B)). Static placement
changes require rebuilding. The fixed geometry differs from the default.
The W5 data support accounting for static work, with losses on four
cases. Route order matters. The W1 merged order at uniform B=256 took
47.87 ms versus 1.51 ms for phase. Planning changed from 65.60 to
70.53 µs, too little to explain the regression. Trace operand wait
fell from 82% to 6% of busy cycles. The follow-up on GPU 1 at ac65c9a recorded three calls after five warmups.
At B=256 median compute-role event cycles rose from 0.96% to 23.65%.
The observed spans were 2147 and 82749 µs with tracing. The per-role
counter aggregates cycles across warps. It cannot by itself explain
the full slowdown. See [order traces](results/order.json). Reproduce
using the current experiment driver against the ac65c9a checkout and
package, with PYTHONPATH pointing to its bench and installed package.

```sh
CUDA_VISIBLE_DEVICES=1 python reports/m4.6/experiments/mechanisms/order_trace.py /tmp/order.json
```

Each forced cut increased latency on every tested W1 case. These data
use the credit protocol before D34. Graph timing and trace collection
were separate. Other searches ran on other GPUs in the same host.
The fixed order of candidates can confound small differences with drift.

### E2. Forecasts and planning

The [diagnostic table](results/mechanisms.md) reports command and worker
median and p90 absolute percentage errors, worst worker and makespan
error from the same E1 captures. Each timing point has one diagnostic
trace after five warmups. Measurements use the earliest device markers
for ids_visible and plan_done. The difference includes the delay to
plan_start. Calibration uses plan_start as its origin.

| W1 external uniform | B=1 | B=16 | B=64 | B=256 | B=1024 |
|---|---:|---:|---:|---:|---:|
| Equal pages, µs | 8.03 | 10.59 | 14.21 | 24.80 | 55.04 |
| Cost, µs | 34.21 | 47.23 | 57.34 | 65.60 | 98.43 |
| Cost with φ=0.1 and lookahead 1, µs | 34.82 | 46.11 | 57.02 | 65.47 | 95.42 |

The last line misses the 2 µs small-batch target by 55.02 µs at
B=64 and the 5 µs target by 90.42 µs at B=1024. Removing claims
alone does not close either gap. Even equal pages exceeds the targets.
Measure scans, integer water-level reductions, CSR and queue publication
separately to distinguish fixed from batch-dependent work.

W1 cost makespan error has a median of 36.69%. Its largest error,
57.29% on B=1024 hot:8, corresponds to a prediction of 2561.05 µs
and a traced span of 5996.22 µs. Median weight and activation wait
fractions were 31.11% and 48.48%. W1 cost with claims had median
error 35.22% and its largest error occurred on zipf:1.2 at B=1024.
Worker predictions exclude claimed work. W5 cost median error was
31.70%. W5 B=1 natural reached 379.04 µs against 206.46 µs predicted.
Weight waiting was 49.17% and activation waiting was 6.93%. These
fractions describe stalls during execution. They cannot establish how
much error comes from model extrapolation versus trace perturbation.
Equal pages has no prediction in time units.

### E5. Invariance, determinism and trace overhead

Run pytest -q tests/e2e/test_plan_matrix.py. The two specifications,
five token counts and five distributions give 50 cases. Each runs both
orders and traversals, three pool fractions, both lookaheads and global
cuts enabled and disabled. In each of the 2,400 exports, plancheck checks
coverage, events and progression under two seeded interleavings and an
adversarial ordering. D36 also orders claim publication before operand
fills and imposes the selected lookahead limit. The 1,200 uncut outputs
matched the per-case reference bytes. The 1,200 cut outputs matched a
repeat with the same schedule. The separate invariance test checks
61 valid tokens against the default in both modes and compares internal
ids and weights. The mechanism tests cover additional field settings.


The E1 traced and ordinary graph medians give per-case overhead in
[the diagnostic table](results/mechanisms.md). Median overhead across
the 20 W1 cost cases was 43.34%, versus 34.29% with equal pages and
45.60% with claims at φ=0.1 and lookahead 1. W5 cost reached 44.90%.
The overhead includes a large trace buffer and instrumentation on each
command. Applying that ratio to a particular interval is unjustified.


### E3. Bounded search and transfer

Reproduce on ac65c9a with the package from that checkout. Run
`bash reports/m4.6/experiments/sweep/run.sh --workloads W1` with
JQ_RESULTS and JQ_WINNERS pointing outside the checkout. Repeat for W2
through W5. The [search and transfer tables](results/search.md) give
the template and winner, spill and rejection counts and the relative
latencies on each target. The [raw logs](results/sweep) retain field
changes and errors. The 84 complete schedules live under bench/schedules.

All 84 points produced winners. W5 B=1024 natural reached the 1200 s
budget in pass two after one full pass. The last accepted schedule took
2489.02 µs versus 3102.14 µs at the start. All other points completed
both passes. Among accepted changes, states had median gain 18.26%
over 31 changes, partition rule 12.45% over 54 and widths 9.80% over
28. These are conditional gains with a fixed search order. Selection
on the same measurements biases them upwards. The 31 transfer matrices
contain 340 measurements, including the default. E4 uses separate seeds.

### E4. Formal framework comparison

[All 300 cases](results/comparison.md) give per-method medians, speedups,
SoL and exclusions. [Slower cases](results/diagnostics.md) pair each gap
with the corresponding schedule's first expert time, operand and event
waits, fill and tail. See [raw results and environment](results/compare)
for individual checks, p10, p90, measured clocks and configuration sources.
Reproduce W1 experts on ec67cc1 and the remaining cases on the D39 commit on a single idle GPU with the isolated packages for
422210a and 27c3cf2 in JQ_M15 and JQ_M4, absolute JQ_CACHE and JQ_RESULTS
outside the repository and the published schedules and tuning files.

```sh
CUDA_VISIBLE_DEVICES=1 bash reports/m4.6/experiments/compare/run.sh measure
python reports/m4.6/experiments/tables/comparison.py reports/m4.6/results/compare
python reports/m4.6/experiments/tables/diagnostics.py reports/m4.6/results/compare
```

W1 full uses both legacy routing corrections on the same device. Only the completed W1 expert matrix from the original run is retained. The run used seed 919 and fresh inputs relative to the search. Results use
the final ABBA attempt, five graph warmups and 50 replays per round.
Only graph methods with eligible configurations enter the fastest baseline.
The number of matched points varies by schedule, so the three columns of
results cannot be compared as if their input sets were identical.


Speedup is the geometric mean of fastest eligible baseline time divided by
Jacquard time across matched cases. Counts give wins and total eligible points.

| Shape | Schedule | Wins | Points | Speedup | Median SoL ratio |
|---|---|---:|---:|---:|---:|
| W1 | jq-default | 0 | 60 | 0.414 | 2.000 |
| W1 | jq-manual | 0 | 44 | 0.602 | 1.763 |
| W1 | jq-manual-natural | 0 | 44 | 0.567 | 1.906 |
| W2 | jq-default | 0 | 60 | 0.492 | 1.391 |
| W2 | jq-manual | 0 | 10 | 0.631 | 1.441 |
| W2 | jq-manual-natural | 0 | 20 | 0.617 | 1.403 |
| W3 | jq-default | 0 | 60 | 0.422 | 1.892 |
| W3 | jq-manual | 0 | 10 | 0.505 | 1.910 |
| W3 | jq-manual-natural | 0 | 20 | 0.487 | 1.910 |
| W4 | jq-default | 0 | 60 | 0.551 | 1.451 |
| W4 | jq-manual | 0 | 10 | 0.654 | 1.169 |
| W4 | jq-manual-natural | 0 | 20 | 0.700 | 1.152 |
| W5 | jq-default | 0 | 60 | 0.378 | 2.674 |
| W5 | jq-manual | 0 | 10 | 0.494 | 2.282 |
| W5 | jq-manual-natural | 0 | 20 | 0.461 | 2.484 |

## Default trace medians over all 60 cases per workload

| Shape | Operand wait | Fill | Peak / mean busy | Plan µs |
|---|---:|---:|---:|---:|
| W1 | 67.81% | 32.99% | 1.296 | 12.00 |
| W2 | 76.67% | 32.99% | 1.160 | 14.46 |
| W3 | 68.23% | 48.88% | 1.279 | 11.06 |
| W4 | 81.04% | 66.67% | 1.138 | 13.78 |
| W5 | 75.93% | 39.44% | 1.512 | 10.61 |


Observations. The default spends more than half of busy compute cycles
waiting for operands at the median on each workload. Small batches
also leave columns unused. The slower-case table distinguishes those
cases from high peak-to-mean busy ratios and long tails. These are
Jacquard-side diagnostics. A matched baseline pipeline trace would be
needed to allocate the latency gap quantitatively. Frequencies were
unlocked. Persistent drift after the one required repeat remains visible
in the per-case tables. W5 includes a serial torch shared MLP for the
framework adapters. FlashInfer CUTLASS ran without autotuning.

#### Coverage and exclusions

| Metric | Count |
| --- | --- |
| cases | 300 |
| default | 420 |
| drift after repeat | 149 |
| manual | 208 |
| native | 1920 |
| repeats | 196 |
| tuned | 600 |

#### Exclusions

| Shape | Method | Stage | Count | First diagnostic |
| --- | --- | --- | --- | --- |
| W5 | sglang-triton-kernels | admission | 2 | CompilationError at 26:15: if pid * BLOCK_M >= n_rows: # early exit: return tl.static_assert(BLOCK_N % 32 == 0) tl.static_assert(N_EXPTS_PAD % BLOCK_N == 0) x_dtype: tl.constexpr = X.dtype.element_ty  |

### E4. Tuning inputs

Both frameworks completed the full local override grid for five
shapes and 15 token counts each. The clean tuning checkout was
aecfd32 on GPU 1. The wheel distributions lacked the original tuning
scripts. Each size used the same grid of 864 configurations, skipping
Triton resource errors. The tuning process froze Python garbage collection
of existing objects after importing each framework. The timing function
used two warmups and ten replays for configuration selection. Formal
comparison uses five and fifty. The stamp files in results/compare give
the exact launch commands and the files in bench/compare/configs contain
the selected configurations. Validate coverage and grid membership with

```sh
PYTHONPATH=bench python reports/m4.6/experiments/tables/tuning.py bench/compare/configs reports/m4.6/results/compare
```

### Default latency relative to M4.5

Run `bash reports/m4.6/experiments/delta/run.sh` on GPU 2 with JQ_RESULTS
outside the repository. JQ_M45_TREE is 3c2223f. Set JQ_M45_PACKAGE and
JQ_M45_PYTHON to its isolated installation and interpreter. Run the other
half at 20cc83a. The common E1 driver checks outputs and uses the same
seeds in ABBA order. Pool the two sets of 50 graph samples per release.
Rebuild the [44 comparisons and trace windows](results/delta/table.md)
with `python reports/m4.6/experiments/delta/delta.py reports/m4.6/results/delta --before-profile reports/m4.5/results/profile.jsonl`.

40 of 44 comparisons fall outside ±3%. Natural B=1 increased from
54.24 to 62.66 µs and B=512 from 1526.12 to 1852.95 µs. The separate
diagnostic runs show additional time to IDs and to plan completion at
both sizes. At B=512 the weight and activation wait fractions changed
by +0.7 and −1.0 percentage points. This does not explain the regression.
At B=64 the increase of 13.6 points for activation coincides with a
10.3 point reduction for weight. Widths, page size, states, pairing and
depth did not change on natural inputs.

Observations. The profile compares ten traced calls from M4.5 on GPU 1
with ten on GPU 2 for M4.6. Both are H800. The ABBA latencies themselves
all use GPU 2 without tracing. Trace growth, the estimate load and the
use of earliest observed markers limit attribution. Marker windows can
overlap and do not identify the critical path. Natural B=1024 had 8.35%
maximum round drift. Clocks were unlocked and separate GPUs were busy
with tuning, calibration and tests. A controlled per-commit comparison
of runtime-table loads and instruction issue remains necessary to isolate
the untraced costs. The per-point causal explanation is incomplete.


### Same-device default repeat and regression scan

[ABBA repeat](results/final_delta/table.md) and [17 clean revisions](results/stages.md)
use GPU 0 and the M4.5 E1 driver. Compare 3c2223f and d857fac with the
same inputs. Both builds passed the pre-timing checks. Run the delta
driver as above with the M4.6 package from d857fac, then copy its delta
folder to final_delta. Use an empty absolute JQ_ROOT for temporary builds,
a Python interpreter with the same Torch and no editable Jacquard install
as JQ_INTERPRETER and absolute output paths outside the tree. Reproduce
the additional measurements and regenerate the checked-in tables with

```sh
export CUDA_VISIBLE_DEVICES=0 CMAKE_BUILD_PARALLEL_LEVEL=12
m=reports/m4.6
JQ_RESULTS="$JQ_ROOT/stages" bash "$m/experiments/delta/stages.sh"
JQ_RESULTS="$JQ_ROOT/confirm" bash "$m/experiments/delta/confirm.sh"
python "$m/experiments/delta/delta.py" "$m/results/final_delta"
python "$m/experiments/delta/stages.py" "$m/results/stages" "$m/results/final_delta" "$m/results/confirm"
```

Across the four routes, 40 cases slowed by over 3% and uniform B=32
improved by 3.78%. The scan lists the largest step in the direction of
each outlier. For 24 the step ends at WP21, for 16 at WP17 and for one
at WP15. The WP15 case is hot:8 B=8. The uniform B=32 improvement at WP17
repeats at −3.71% but is absent in the traced windows. All timing uses CUDA graph replays. The scan uses
one capture per point, so the two most frequent intervals also have
independent ABBA results with 100 samples per revision and point.

| Natural B | M4.5 µs | Final µs | Change | WP17 ABBA change | WP21 ABBA change |
|---|---:|---:|---:|---:|---:|
| 1 | 53.77 | 63.00 | +17.15% | +16.42% | +2.09% |
| 64 | 628.47 | 744.64 | +18.49% | +2.24% | +18.50% |
| 1024 | 2366.51 | 2717.77 | +14.84% | +3.43% | +10.75% |

WP17 adds active-expert ranking and cost partition support to the planner.
The default still uses equal pages. The additional fixed cost appears
even at B=1. WP21 moves eviction decisions into published fill metadata
and threads policy through each gather and TMA issue. B=64 activation
waiting rose 14.7 points between the endpoints while weight waiting fell
10.3 points. At B=1024 those changes were +7.3 and −1.9 points. These
measurements point to the producer path for the larger sizes. A follow-up
would count issued instructions and L2 sectors per page for the same
runtime hints across 43bca98 and 2b45938 to isolate cache effects.

Observations. The clock was unlocked. WP17 B=1 and WP21 B=512 showed
7.28% and 8.58% maximum round drift on natural inputs. The endpoints
and both diagnostic profiles used GPU 0. Trace windows use the earliest
marker with each name, including last_w13 and last_w2. The W2 to combine
window can include concurrent expert work. It cannot isolate combine
latency. The largest scan steps are leads for investigation. These
experiments do not separately measure instruction scheduling or cache
hit rates.

### E4 diagnostic inputs

Use the same JQ_CACHE as the formal comparison and a separate JQ_RESULTS.
Run `bash reports/m4.6/experiments/compare/run.sh profile` on GPU 2 and
repeat with `profile --manual` on GPU 3. The [diagnostic inputs](results/compare)
use d857fac for the defaults and ec67cc1 for the published schedules.
The executable kernel source is identical. All 300 default and 177
manual combinations use layer zero and seed 919, with five warmups and
the median of three traces. W1 has 77 distinct manual combinations.
Each other workload has 25. The natural schedule on natural data serves
both manual columns. The first record in each file identifies its tree.
Separate traces include instrumentation overhead and do not enter rankings.

### W5 register allocation

Run `bash reports/m4.6/experiments/compare/run.sh audit` with
JQ_RESULTS outside the checkout. The [audit](results/registers.json)
at 20cc83a on GPU 3 uses the internal prologue plus shared projections.
For each of B=256, 512 and 1024 the producer/compute allocation 128/184
gave 16 B stack, 12 B spill stores and 100 B spill loads. With 120/192
all three counters were zero at each bucket. Both builds used S=1 and
all six widths from 8 to 256. These are assembler diagnostics. No latency
effect can be inferred from this experiment alone.


### WP27 device calibration

From ac65c9a with its isolated build on GPU 3, run the following with
a fresh destination outside the checkout.

```sh
PYTHONPATH=bench python -m jqcalibrate --groups dispatch,unit,prologue,plan,share,retention,move,reduce,launch,stream,sync,step --out "$JQ_CALIBRATION" --results "$JQ_RESULTS"
```

The [12-group comparison](results/calibration.md) uses the common
coordinates in ac65c9a and the refreshed schema 3 device file. Run
`bash reports/m4.6/experiments/tables/run.sh calibration/*.json` and
`bash reports/m4.6/experiments/unit/run.sh` to regenerate the tables.
The comparison summarizes changes within each group, including SASS
sizes in dispatch. Relative changes exclude zero denominators.

The [corrected dispatch](results/calibration_dispatch.json) interval
was 60, 78, 98, 116, 132.5 and 131.5 cycles at one through six widths.
Before D31 the corresponding medians were 973.75, 954, 1009.5, 1010,
1026.25 and 1053.75 cycles. Moving the prediction read out of the
interval removed most of the apparent increase. The effect on the
untraced kernel is unconfirmed. Both measurements used GPU 3.

The [unit group](results/calibration_unit.json) took 576.49 seconds.
48 of 128 fits had R² below 0.9. The [fit table](results/unit_fits.md)
lists all residual distributions and reports the dominant residual term
for each poor fit. The three command traces include stalls. Separate
GPUs ran the sweep and tuning while these unlocked measurements ran.
The sweep and E1 use the ac65c9a installation and hence its calibration.
Refreshing costs can change the resolved schedule in a new build.

### Production measurements for WP22

From c522cff on GPU 1, run the command in the stamp of
[unit](results/wp22/calibration_unit.json), [prologue](results/wp22/calibration_prologue.json)
and [plan](results/wp22/calibration_plan.json). Unit took 662.57 seconds.
Of 128 fits, 48 had R² below 0.9. See [residual diagnostics](results/wp22/unit_fits.md).
Each point is a median across issued commands in one of three traces.
The measured interval includes stalls. A concurrent development trial ran
on GPU 0. CPU contention during compilation and unlocked clocks limit
timing comparisons. No poor fits were removed.


### Selection migration

The clean builds at 3c2223f and be53319 produced identical SHA-256 digests
for kernel.cu and manifest.json for each of the four specs covering 22 buckets.
See [before](results/before14.json) and [after](results/after14.json).
The [final WP14 rerun](results/final14.json) also matches both digests
for every spec.
Run the same driver in each checkout with that revision's installed package.

```sh
"$drivers/migration/run.sh" "$JQ_RESULTS/before14.json"
"$drivers/migration/run.sh" "$JQ_RESULTS/after14.json" --before "$JQ_RESULTS/before14.json"
```

## Self-check (自检)

| §20 | Status and evidence |
|---|---|
| 1 | Pass. `cmp AGENTS.md CLAUDE.md` exits 0. Both contain rules 13 and 14 and the per-commit gate requirement. |
| 2 | Checked through 7796ef1. `git log 27c3cf2..7796ef1 --format='%an %ae'` has one identity, Junhui Peng. See Process for gates and pushes. |
| 3 | `rg 'sm132|H800|2619|1980' compiler lib runtime python bench -g '!*.json'` found no device-specific values. Benchmark configurations use the framework's required device file names. |
| 4 | Partial. RoleLoops.h drains with wait 0 after the page loop. The loop waits on Inflight. No matches for handler_bytes, budget_bytes, kblocks_per_task, AuxWarp or cp_async_wait in compiler, lib, tests and bench source. PlanLines owns device partitioning. Policy overrides still provide input to the rule chooser. D35 prices intermediate variants using production measurements. |
| 5 | Pass. `rg 'jq.policy' compiler/lib` finds AttachSpecs attaching the YAML attribute and ChooseSchedule reading it through Policy::read. |
| 6 | Schema and artifact round trips pass in tests/lit/emit/schedule.py. RuntimeTables.cpp and RoleLoops.h supply runtime values. See the mapping below. |
| 7 | Decision coverage follows below. Some requested comparisons remain unavailable as recorded in the M4.5 deviations. |
| 8 | Deviations tracks known omissions. Open comparison and coverage limitations are identified above. |
| 9 | Partial. The result files record their commands and tree state. The sweep, calibration, transfer and default scans are recorded. E4 includes graph and event results. |
| 10 | See results/compare/env.json for the inventory. It records interpreter and operator discovery. Tuning provenance is in the configuration stamps. E4 records admission failures and rankings. |
| 11 | Partial. The mapping below covers the mechanism interfaces. Full matrix coverage remains open. |
| 12 | M4.5 is published at 8c08bf0. E4 ships in the final report commit. Verify publication with git log origin/main -- reports/m4.6. |

### Decision index

| Prompt choice | Record |
|---|---|
| §3 in-flight groups | M4.5-D05 |
| §§4.1 and 4.2 proxy fence and warp assignment | M4.5-D07 and D15 |
| §5.2 dot bound and softmax intervals | M4.5-D12 |
| §§5.3–5.4 router factor and select owners | M4.5-D13 and D14 |
| §6 participants and parallel publication | M4.5-D16 and D17 |
| §§7.1–7.2 width sharing and remainder | M4.5-D18 |
| §12.4 claim storage | M4.6-D15 |
| §13.1 repeated expert blocks | M4.6-D17 |
| §14.3 execution after export | M4.6-D07 |

### M5 inputs and execution

M5 replaces the rule defaults in docs/schedule.md. The schedule schema
contains the choices below. Calibration supplies the observed costs.
M5 must also choose how to estimate unseen shapes and route priors.

| M5 inputs | Execution | Evidence |
|---|---|---|
| cluster, groups, states, registers, PDL | ChooseSchedule validation and ObjectEmitter launch and role constants | tests/lit/emit/schedule.py and test_policy_variants.py |
| page_k, depth, widths, pair, mma_inflight, activation modes, depth and warps | RoleLoops.h, rings and step dispatch | test_mma_step.cu, test_ring.cu and test_policy_variants.py |
| router form and splits, SELECT placement and token count, combine tokens | WarpToSched static tasks and compute handlers | test_select.cu and test_mechanisms.py |
| static placement, workers and explicit owners | Derived layout and static task emission | test_static_workers and schedule.py |
| prefix form, pages and assignment, receive slots | PlanLines, prefix stores and Partial | test_mechanisms.py |
| partition rule, unit prices, command and finish costs, static load L_s | RuntimeTables.cpp and device water filling | TestCostModel.cpp, schedule.py and test_plan_lines.cu |
| snap fractions σ, cut channels and push limit | Division, Partial and StateTransfer | test_plan_lines.cu, test_state_transfer.cu and test_plan_matrix.py |
| expert_order, order, traversal and blocks | PlanLines active list and queue construction | test_plan_matrix.py and test_tail_width |
| claims enabled, per-line φ and lookahead | CLAIM ticket and publication loop | test_claims.cu and test_claims |
| cache hints | runtime fill metadata and TMA policies | test_mechanisms.py and schedule.py |
