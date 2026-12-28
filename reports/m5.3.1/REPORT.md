# M5.3.1 • EP1 BF16 acceptance ledger

Strict G0 attribution and G1 release remain open. A3 is deferred.
The starting tree was clean at R53, 4b6cd998b714e8811beabb1af2ebc9f89146fbad.
There was no source delta. R52 is 7043f769e26fe49626d0b33e9bd4ccf0764aa5ac.
All historical measurements are controls only.

## Task ledger

| ID | Requirement | Consumer or test | Status and remaining evidence |
|---|---|---|---|
| A33 | Equivalent dialects and installed keys | WP0, WP8 | PARTIAL · A1 rename retained, final regression pending |
| A01 | Input identity and graph boundary | WP0, WP1 | PARTIAL · A2 acceptance open |
| A02 | Strong tuned controls | WP1, WP5 | PARTIAL · A2 acceptance open |
| A03 | Read-only descriptor replay | WP5 L4 | PARTIAL · A2 acceptance open |
| A04 | Direct and fixed queue | WP5 L4 | PARTIAL · A2 acceptance open |
| A05 | Physical timeline | WP1 P01–03, WP5 | PARTIAL · A2 acceptance open |
| A06 | Linked record identity | WP2 D2 | PARTIAL · A2 acceptance open |
| A07 | Physical address and layout | WP2 D2 | PARTIAL · A2 acceptance open |
| A08 | Coverage and publication | WP2 D1 | PARTIAL · A2 acceptance open |
| A09 | Primitive contracts | WP3 D3 | PARTIAL · A2 acceptance open |
| A10 | Executable binding | WP3 D3–4 | PARTIAL · A2 acceptance open |
| A11 | Same few-row algorithm | WP5–6 L0–5 | PARTIAL · A2 acceptance open |
| A12 | Service resolution and sharing | WP4 C1–3, WP6 X1–2 | PARTIAL · A2 acceptance open |
| A13 | Split and placement | WP6 X3 | PARTIAL · A2 acceptance open |
| A14 | Last arrival and acknowledgements | WP6 X4 | PARTIAL · A2 acceptance open |
| A15 | Reachable resource budget | WP6 X5 | PARTIAL · A2 acceptance open |
| A16 | First issue and exit | WP7 | PARTIAL · A2 acceptance open |
| A17 | Window rotation | WP7 | PARTIAL · A2 acceptance open |
| A18 | Continuous work and locks | WP7 | PARTIAL · A2 acceptance open |
| A19 | Independent eligible work | WP3 D4, WP7 | PARTIAL · A2 acceptance open |
| A20 | Release and regression | WP8 | PARTIAL · A2 acceptance open |

Required tests include E01 E02 E03 E04 E05 E06 E07 E08, P01 P02 P03,
D1 D2 D3 D4, C1 C2 C3, L0 L1 L2 L3 L4 L5 and X1 X2 X3 X4 X5.
The 43 named contracts below are frozen independently of new test results.

drop_hidden, drop_slots, drop_slot_domain, wrong_map, wrong_input, slot_domain, x_type, hidden_type, wrong_ids, wrong_reduction, missing_line, wrong_weight_layout, bad_stride, bad_after, split_pointer, mode_eligibility, bad_barrier, bad_phase, warp_dtype, missing_feed_opcode, missing_chain_opcode, wrong_dispatch, wrong_bands, feed_pointer, old, update_old, unknown, update_unknown, migrate, update_migrate, invalid_override, update_invalid_override, missing_prime, update_missing_prime, zero_packed, update_zero_packed, provider_compile, provider_runtime, drop_shared_rows, drop_valid_tokens, drop_router_units, select_k, omit_shared.

## WP0 • Frozen evidence and first trace

The starting commands were git status --short, git rev-parse HEAD, git submodule status,
scripts/env_report.sh and git diff --stat 4b6cd99...HEAD. See [environment](env.txt).
CUTLASS is 2c85f497 and LLVM is 6dfe1677. The supplied historical preflight ran
against a clean detached checkout. Its temporary interpreter symlink initially lost
NumPy. A scratch PYTHONUSERBASE exposed the existing NumPy without changing any
installation. The second run succeeded. Only temporary copies ran the old reducer.

[Preflight records](results/history/preflight.json) contain the five CSV datasets
as keyed rows. R53 rebuild admitted all eight damaged archives. The subsequent review
caught E06–08 only. Its plan checker admitted preproducer, zero_publish and unknown_strategy.
The 43 compiler probes are an index at this stage. The old 300 keys represent 284
per-model tensor groups. Comparing all rotated layers yields 278 unchanged keys and
22 with at least one changed unit domain. All 52 regressions belong to the first group,
34 at B≥512 and 12 outside the 80-key tail. The fixed set includes 16/15/10/0/11
keys for W1–5. These counts are historical. No new optimization has been selected.

[Baseline driver](experiments/baseline/run.sh) ran on R53 with CUDA_VISIBLE_DEVICES=2,
OUT=/tmp/jqa2/freeze, an independent native installation, empty probe cache and
seed 919. It recompiled actual source modules with --dump-ir and matched CUDA, schedule
and runtime bytes to the normal API. The first attempt used an incomplete test helper
signature. The fresh run supplied the router weight and passed all four input checks.
[Records](results/history/slots.jsonl) contain the hashes, selected IDs, probabilities,
plan epochs, first-unit leases, resource records and output errors. Each row has one
active token. Expert-local q is uniquely zero in these four cases. Addresses below
are derived element offsets. Executor numbers are observed CTA IDs from a separate
dump_plan invocation. No physical WG or per-load timestamp is inferred.

| Source slot (0,0) | Expert, weight | Grouped row | Up / Down executor CTA by part | Down pages | Output[0,0] / reference |
|---|---|---:|---|---|---|
| W1 external | 0, 0.02777778 | 0 | 0,0 / 0,0 | [0,6), [6,12) | 0.234375 / 0.234375 |
| W1 internal | 91, 0.20257168 | 7 | 114,115 / 114,115 | [0,6), [6,12) | −0.34375 / −0.34375 |
| W5 external | 0, 0.04761905 | 0 | 0,0 / 32,32 | [0,11), [11,22) | 0.1796875 / 0.1806640625 |
| W5 internal | 29, 0.08826321 | 3 | 91,91 / 81,81 | [0,11), [11,22) | 0.29296875 / 0.29296875 |

| Producer and typed fields | Reader and output | Device prediction and discrepancy to test |
|---|---|---|
| frontend importer → AttachSpecs, GraphNormalize, GraphLayout (01–03), moe_experts and optional router_topk | GraphToTile (04), Select, Plan, topk IDs and weights | Opening stores t*k+j at expert*record_stride+q. External stride Bmax*k, internal Bmax. Router units precede selection. k must agree at both sites. |
| Plan, gathered X and packed grouped write, TileEvents (05) | TileDecompose (06), ChooseCapabilities (07), tables.strategy and up_source_cost | packSelected writes grouped row times H. Expert::supplyPage uses dense packed X after count acquire. The initial provider quote still uses gather. |
| W13 interleave and hidden write, expert_rows band_channels | TileToWarp (08), LeaseLine.bands, WarpWorkers (09), chain4 and feed5 | An aligned WG computes 128 outputs, LastArrival publishes 64 H channels. Packer group must agree with target stride. Hidden base is grouped row times I. |
| Down grouped read with stream or dense H, WarpToSched (10) | Execplan, EmitCuda, ObjectEmitter, Config and WorkerLoop | HiddenReady acquires intersecting bands before issue. W1 uses 12 live bands within stride 24. W5 uses 22 within 44. The logged producer mark precedes the atomic. Shared uses a separate full target. |
| Down weighted scatter, valid_pairs and optional valid_tokens | CombineUnit and independent tickets, ordered reduction and cooperative launch exit | Slot zero starts at element zero. The final consumer folds j in order, then adds shared once. The template still enforces relations even when some IR edges are removed. |

The reverse audit follows runtime.py → engine.cpp → launch.cpp → generated WorkerLoop
→ Dispatch → Expert → LastArrival/CombineUnit. The emitter writes artifacts after
snapshot 10. No eleventh snapshot exists. The startup and generation protocols remain
device-local. A3 must add rank identity, arrival, return and system-wide completion
at the record, visible subrange, credit and termination boundaries.

## Decisions

WP0 baseline commit 9369886 retained the A1 execution policy.

| ID | Where | Options | Choice | Evidence | Impact | Commit |
|---|---|---|---|---|---|---|
| M5.3.1-D01 | WP1, LeaseLog and plancheck | Infer a possible publisher from maxima or record the merged unit | Keep a pre-release timestamp and an epoch-tagged winning lease for each band. Mark duplicate writers explicitly | P01–03, the real W1 dump and split/whole graph checks | Two diagnostic words per potential band. No extra launch or change to the readiness protocol. An observed mark alone cannot prove visibility | e106523 |
| M5.3.1-D02 | WP1, graph evidence | Round summaries alone or raw event records joined to admission | Save both chronological CUDA event arrays, call denominators, capture IDs and independent per-layer replay witnesses | E01–08 and the three-interpreter W1 pilot | Larger archives. The diagnostic copies never enter timing. Consistency checks cannot authenticate a coordinated rewrite | ff35707 |
| M5.3.1-D03 | WP2, TileEvents and Layer | Recreate missing edges downstream or validate the access relation at dialect boundaries | One typed traversal both materializes and checks the exact edge and event sets. Ordered projection pairs determine lease predecessors | Deletion, duplicate, alias, shape, layout and rename lit tests | Independent cost-model passes may inspect pre-event IR. A layer with worker bindings requires all dependencies | dfc6965 |
| M5.3.1-D04 | WP2, routed H | Generalize the full input ABI or expose aligned workspace subranges | Bind equal-page contiguous channel intervals on the routed read edge. Reserve its matching producer/consumer prefix and derive both the CUDA address and the TMA base from the view | W1 and W5 internal, captured external and repeated-slot probes in typed/run.sh | The user ABI and price table remain unchanged. General pitched input, unequal cuts and changes to supply are outside this intervention | dfc6965 |
| M5.3.1-D05 | WP3, final worker binding | Keep an advisory mode list or lower its group permissions | Require all four kinds of opcode. Bind one combine permission per group in schedule v8 and intersect each runtime warp mask before checking progress | supply.mlir, capability mask and missing opcode negatives | Requires new artifacts. An empty combine domain is illegal. Other per-mode changes outside the supported register mappings are rejected | f314fe9 |
| M5.3.1-D06 | WP3, short work | Permanent lane group or election for each claim | Derive an owner from the current ticket among all capable participants. Allow one spare claim with bounded work and reunite before reuse | test_worker, test_item_trace and combine claim, completion and rejoin records | A short job can change physical warp without borrowing. Noncollective trace records distinguish a loan from an ordinary owner | f314fe9 |
| M5.3.1-D07 | WP4, service binding | Host path, raw device overrides or compiled price coordinates | Keep the measured fragment subset for the compiled depth and K values and the predictor grids in an immutable schedule section. Rerun RuntimeTables on selected ranges, provider and preissue changes | C1 omitted coordinate, C2 provider, test_phase_pages and schedule roundtrip | Version 9. Recompile after layout changes. Reject contradictory derived prices. Serialized updates drain readers and keep the graph device pointer | WP4 service change |
| M5.3.1-D08 | WP4, shared projection | Routed price at valid, new table or unused slot zero | Encode the entry's widest S=1 stream row at count zero for shared work. Both static placement and lease creation read the same price | test_bootstrap and C3 with only the shared Up service perturbed | No extra device words. Static work has no split surcharge. Predictions count real shared K and channel blocks | WP4 service change |


## Checks and deviations

WP0 covers the baseline, identity and failure inventory. Full release inputs and
cold-start admission remain open under A01–02 and A20. Next is WP1 archive and plan checking.

The WP0 working-tree gate `scripts/check.sh` passed with 30 lit checks, 36 CUDA
tests, 377 pytest passes and one skip. Lint and formatting passed. Separate
`ruff check` and `ruff format --check` on the baseline experiment and `bash -n`
on its entry point passed. The final clean rebuild remains due at WP8.

## WP1 • Publication witnesses

P01, P02 and P03 now exercise both the standalone checker and single-field
mutations derived from a device dump. The deterministic W1 case has one active
slot and twelve merged bands. The stored epoch and winning lease identify the
required split group. The checker compares every contributor's issue against the
mark, checks the start for the first unit only and reconstructs both maxima.
Only an actual winner has a publishing obligation. In whole-block mode several
marks share the same event. A duplicate physical writer poisons the diagnostic
timestamp. The generation comparison is exact even at the last epoch before wrap.
The decoder rejects truncated and overflowing records.

A mark is taken before the device-scope release in Expert::chain. Store visibility
depends on the proxy fence, participant barrier, publication RMW and consumer
acquire. This is a necessary ordering test. It does not measure consumer acquire
latency. No readiness rule, workload policy or graph launch was changed. The
manifest now carries the publication count and token capacity. Old artifacts
must be recompiled for dump_plan. Schedule v7 remains unchanged here.

Commands run in the working tree include `python -O tests/python/test_plancheck.py`
and `pytest -q tests/e2e/test_plan_matrix.py -k uniform -x`. All 35 selected GPU
tests passed on CUDA_VISIBLE_DEVICES=1. The first host run expected a page gap
where the earlier multi-unit guard correctly rejected a partial cut. The test
now checks the earlier diagnostic. A duplicate build was stopped and a single
fresh build completed before the tests. Remaining WP1 work includes the
independent archive checker and actual per-replay observations.

The publication change passed `scripts/check.sh` with 30 lit checks, 36 CUDA
tests, 380 pytest passes, the optional local Qwen checkpoint skipped, and clean
lint and format checks. This includes test_publication_witness, forced pairing,
multi-unit and split coverage, and generation rollover in test_stress.

## WP1 • Independent evidence

The archive entry point is [verify.sh](experiments/verify.sh). The historical
A1 rebuild and review are read-only. The new tests use a small synthetic
positive control with distinct operation IDs, ABBA groups and graph outputs,
then corrupt and reseal independent copies. The verifier checks both directions
of the key set and reconstructs each published quantile. The self-test uses
two input keys. It does not claim 71 or 300 measured cases.

| Case | Injection | First rejection |
|---|---|---|
| E01 | Edit max_abs alone | Oracle extrema witness |
| E02 | Erase all per-replay results | Layer coverage |
| E03 | Double both reported medians | Round reconstruction |
| E04 | Remove migration requests | Requested patch |
| E05 | Scale F0 quantiles | Pooled p10 |
| E06 | Remove one resealed point | Frozen input domain |
| E07 | Set legal count to zero | Router coverage |
| E08 | Drop one event | Raw sample count |
| P01 | Move a contributing Up after its band | Publication precedes contributor |
| P02 | Clear the winning lease maximum | Lease publication maximum |
| P03 | Use an unknown strategy | Strategy enumeration |

Both `bash reports/m5.3.1/experiments/verify.sh --self-test` and its
`PYTHONOPTIMIZE=1` invocation passed. Additional checks cover a genuine empty
prefix, nonfinite JSON, stale revisions, duplicate capture, missing field or
table, direction swap, data or UUID switch, eager rows and tuning provenance.
The [development pilot](results/development/pilot.json.gz) was generated by
`bash reports/m5.3.1/experiments/run.sh --suite smoke --seed 919 --out /dev/shm/a2-pilot --pilot`
on GPU 3. The first launch failed the idle check and emitted no measurement.
The next invocation recorded W1 natural B=1 with three rotating layers.
Each method supplied 14 identified results including changed X. The SGLang
directional drift triggered one whole-key retry and remained above the
threshold. This is a dirty-tree driver test and is excluded from all performance
tables. Neither the result nor the earlier baseline grants G0 credit.

WP1 remains PARTIAL. The current collector records raw timings for the native
release triplet and queue controls. Capturing the read-only F0 descriptor,
resource interventions, full baseline inventory, real trace linkage and
archive obligations beyond graph and timing records is pending. The verifier
deliberately declines a formal gate until those checks exist. Extrema witnesses
cannot prove complete data authenticity. The sample is too small to establish
whether both release matrices and all traces fit the archive cap. The next
implementation step is the typed access and dependency repair in WP2.

The WP1 evidence collector passed `scripts/check.sh` with 30 lit checks,
36 CUDA tests, 380 pytest passes and one optional checkpoint skip. The new
Python drivers and changed bench modules also passed ruff. Both formal commands
returned exit code 2 with the missing suite names on the current history-only
archive, as required. The negative gate checks convey no performance result.

## WP2 • From record to lease

TileEvents::connect and Layer::verifyRegions share visitDependencies. The verifier
consumes each expected (source, sink, buffer, granularity, goal) once and checks
both directions of the event grouping. The two last-arrival sources must reference
one combine event. Plan lines have to cover every routed contract. The activation
ABI, symbolic axes, operand types, selector k and mandatory shared contribution
are checked independently of their names. TileToWarp consumes the two actual
projection endpoints and checks the target's interleave group. The first seven
lit failures exposed cost-model tests that intentionally omit event construction.
Standalone pre-event modules can still be priced. The synthetic warp fixture
now creates the required edges before appending workers.

D1 read_ranges is an optional list of half-open channel interval pairs on the
routed hidden edge. It must partition K and match UnitCuts::point at the actual
page size. The selected ranges reach the routed lease, kernel read_parts and
Bootstrap::cuts. An omitted range leaves the ordinary adaptive cut formula
intact. D2 binds grouped version 1 to an aligned internal subrange. Both ends
must agree. The root storage size, TMA descriptor and CUDA pointer change
together. ObjectEmitter also checks shared layout compatibility across entries.
Weight, X and arbitrary alias changes outside the supported relation are rejected.

The exploratory `typed/lower.py` and `tests/e2e/typed_access.py` run on GPU 3
compiled four independent defaults and twelve variants. All eighteen output
cases passed, including duplicate IDs and a missing slot, actual H row reads,
prefix and suffix guards, and the internal-to-external bridge. An offset-only
change preserved all output bits, schedule and runtime words. Independent
channel enumeration yields six bands per half for W1 and eleven for W5.
The readiness timestamp is the last prepublication mark in the intersecting
set. A Down issue before the last mark of another band establishes early issue,
without quantifying latency saved. The clean rerun and archives follow the
source commit. See [driver](experiments/typed/run.sh).

`bash reports/m5.3.1/experiments/coverage/run.sh` checks the native R52
logical archive without relying on the A1 reducer. It counts used split
parts and merged band intersections separately. It cannot determine early
release, actual notification cost or producer visibility on the old device.
The only supported address variation here is an aligned subrange of H with
unchanged pitch. General non-contiguous user inputs are outside the ABI.
Remaining A06–08 evidence includes arbitrary segment and release tests,
in-flight progress, and measurement of readiness at individual units rather
than the conservative union across a lease. WP3 covers worker binding.

The WP2 gate ran in a separate build tree on CUDA_VISIBLE_DEVICES=2. Source
and test files were compared byte for byte before commit. `scripts/check.sh`
passed with 30 lit files including the suffix mutations, 36 CUDA tests,
380 pytest passes, one optional checkpoint skip and clean lint and format.
The initial standalone IR test failures and the change to the warp fixture
are recorded above. D1 and D2 have measured positive controls, with formal
physical timeline and release evidence still open.

### Clean WP2 replay

The independent build of dfc6965 used CUDA_VISIBLE_DEVICES=1 with
`OUT=/tmp/jqa2/views-data bash reports/m5.3.1/experiments/typed/run.sh`.
The [full evidence](results/typed) contains the input and final IR, kernel
source and 18 plan records from one clean checkout. Each record carries
the experiment command, UUID, file hashes and build revision. Run
`bash reports/m5.3.1/experiments/verify.sh --views` to check the exact file
links, publication witnesses, independently enumerated waits, addresses,
record identities and output correspondences. The maximum absolute
deviation was 0.00390625 on W1 and 0.015625 on W5. Each case passed its
own BF16 reference test on the device. The compressed logs allow comparison
of output digests, without a second copy of the output tensors.

| Entry family | Full K early / Down leases | Two parts | Same two parts at +64 elements |
|---|---:|---:|---:|
| W1 | 0 / 608 | 26 / 1216 | 37 / 1216 |
| W5 | 0 / 416 | 16 / 832 | 13 / 832 |

Early means that a required subset's issue preceded a mark outside that
subset. This includes the three input cases per family. The additional
split work and different legal interleavings prevent interpreting these
counts as a latency difference. The [CPU replay](results/coverage.json)
ran on the same revision over 300 archived plans. It found 119744 shorter
dependencies among 309464 routed Down leases, 9513880 merged intersections
after lease unions, 11871744 per-unit notifications, 14955392 source
contributions and 47520 shared leases. Missing, extra and duplicate counts
were each zero. The old data cannot resolve early release.

## WP3 • Worker binding and group permissions

Capabilities::bindWorkers now verifies the opcode domain for chain, feed,
combine and control, chain dimensions, operand type, split and controller
indices, register caps and allowed work. WarpToSched commits the feed vector
and allowed combine groups. ObjectEmitter checks that materialized bindings
still agree. The full or reduced participant set is checked before launching.
One ticket elects one short-work owner. Spares may borrow once, cannot service
a second feed and must rejoin the collective before reusing the mailbox.
The claim record uses the variant byte for its effective mask and executors
for its election width. A completion and a separate post-barrier record
identify the same physical warp. This observation is diagnostic-only.

The first build found a missing device annotation on capability(). The
next gate caught the old test_item_trace assumption that disabling loans
requires a fixed warp ordinal. The failing invocation produced 379 passes
and one optional skip. The new test requires matched election, completion
and rejoin with borrowing off, without assuming an ordinal. The first
attempt to read a development build raced its final assembly. No incomplete
results were merged. Running tests/e2e/worker_claims.py after the build
completed exercised both providers and disjoint combine permissions on
W1 external and W5 internal. All eight development cases passed. Counts
are excluded from comparison pending the WP4 resolver. The 29 typed
negative tests and ten default suffixes in experiments/contracts/suffix.py
were exercised on the in-progress pricing tree. Their original feed
offset calculation counted the controller and failed to inject. The
corrected formula includes only worker load slots. Schedule probes,
clean measurements after repricing, exhaustive lifetime checks and
physical resource isolation remain open. The next work package is WP4.

The replacement WP3 gate ran in the isolated bind worktree on GPU 2.
The source and tests were compared with the primary tree. The command
`scripts/check.sh` passed 30 lit files, 36 CUDA tests and 380 Python tests,
with one optional checkpoint skip. Lint and both formatting checks passed.
The optimized Python 8-case archive self-test and the offline view replay
also passed. This gate tests worker semantics before the price update.

## WP4 • Resolve the actual service

RuntimeTables::resolve uses the selected entry ranges and the immutable
measured coordinates embedded by CostModel::services. The source object
contains the depth and K subset, plus predictor grids. The compiled schema
is now 9. The price domains of earlier artifacts cannot be updated in place.
The layout search requotes supply with the selected activation for layouts
with a spare supplier. The final resolver uses the actual group shapes, K,
preissue and supply fields from either the schedule or typed opcode. It
regenerates page, extra Up source, fixed and merge words, the variant mode
benefits and predictions. A service edit refreshes default cut targets,
minimum, prefetch, hysteresis and threshold. Explicit lease targets remain a
schedule control. Counts greater than zero address routed work. On shared
entries the otherwise unused record at zero is the row S=1 stream service
for that entry's widest width. Its two fixed terms exclude split overhead.

The public update command stages files and backs up the old inodes before
replacement. The owner must serialize updates and calls. Python validates
in a private directory and uploads in place outside capture after draining
previous readers. A failed schedule validation touches neither live words
nor the compiled files. A system crash during multiple file renames or a
device failure during DMA is outside the transactional guarantee.
The current CLI verifies the prior service bundle on each update before
reusing it for changes unrelated to pricing. It recomputes the price grid
for a service change. This adds host update work outside timed launches.
No extra work is added to a normal invocation for validation.

The development commands were contracts/defaults.py, contracts/run.py,
tests/e2e/price_controls.py and the targeted test_mechanisms, test_pair,
test_token_m and test_plan_matrix runs. All ten defaults reproduced,
all four suffixes matched per default, 41 cases failed with their intended
diagnostic, and two provider changes compiled and updated successfully.
A completed synthetic prime grid and its single-hole twin test C1 without
depending on which unrelated service is absent on a given GPU. The
initial fixture did not remove the stale prices in test_phase_pages when
requesting a new page width. Schedule import correctly rejected it.
The corrected test checks that diagnostic, recompiles with the requested
geometry and validates both phase extents. The first build also exposed
a lifetime error in temporary JSON keys and a stale output in an incremental
lit directory. The keys now own their strings. Runtime updates refresh
compile_report.json. The stale test output was isolated before retesting.

The first full gate produced 380 passes, one failure in test_phase_pages
and the optional checkpoint skip. The corrected standalone test passed.
The nine targeted provider, mode, pair, graph and shared tests passed.
Negative price controls do not constitute a latency claim. The W5 24-point
time comparison, shared owner isolation across rotations and a fixed-owner
supply comparison remain due. WP5 will test the full executor boundaries.

The corrected service gate ran on GPU 2 in the isolated resolve worktree.
Production and test sources matched the primary tree byte for byte.
`scripts/check.sh` passed 30 lit files, 36 CUDA tests, 381 pytest cases,
one optional checkpoint skip, lint and formatting. The optimized offline
archive self-test passed. D3 and D4 still need the repriced device replay.
