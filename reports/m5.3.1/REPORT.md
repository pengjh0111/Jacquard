# M5.3.1 • EP1 BF16 acceptance ledger

**Partial handoff at the requested stopping point.** See the
[cutoff summary](#cutoff-summary) and [reproduction commands](experiments/README.md#cutoff-packet).
Implementation safety failed the detector gate. G0 attribution, performance
promotion and G1 remain open. A3 is deferred. The latest changes affect
diagnostics, process supervision and reporting. They do not change the
automatic production choice. No new holdout seed was registered.
The starting tree was clean at R53, 4b6cd998b714e8811beabb1af2ebc9f89146fbad.
There was no source delta. R52 is 7043f769e26fe49626d0b33e9bd4ccf0764aa5ac.
All historical measurements are controls only.

To read earlier M5.3.1 sections offline, use the [recovery commands](experiments/README.md#earlier-observations)
for the [64 earlier members](results/earlier-attribution.json),
[30 additional controls](results/earlier-calls.json) and
[15 historical members](results/earlier-windows.json). The current
negative G0 packet, partial regression and their offline checks need no
historical checkout. The two completed comparisons with R52 and R53
remain separate from any incremental experiment.

## Task ledger

| ID | Requirement | Consumer or test | Status and remaining evidence |
|---|---|---|---|
| A33 | Equivalent dialects and installed keys | WP0, WP8 | PARTIAL · A1 rename retained, final regression pending |
| A01 | Input identity and graph boundary | WP0, WP1 | PARTIAL · 2,930 diagnostic graph calls at 951b7f1, release pending |
| A02 | Strong tuned controls | WP1, WP5 | PARTIAL · 240 admission cases at 8f61210, 76 rejected, release open |
| A03 | Read-only descriptor replay | WP5 L4 | PARTIAL · shared replay repaired, 71 keys plus 26 bridges repeated at 8f61210 |
| A04 | Direct and fixed queue | WP5 L4 | PARTIAL · six matched budgets and 97 mechanism keys with call records at 951b7f1, physical attribution open |
| A05 | Physical timeline | WP1 P01–03, WP5 | PARTIAL · 15 clock rotations and 157 order comparisons at 951b7f1 with overlap, peer attribution open |
| A06 | Linked record identity | WP2 D2 | PARTIAL · 30 traces repeated at 8f61210, release linkage pending |
| A07 | Physical address and layout | WP2 D2 | PARTIAL · offset, pitch and two disjoint panels repeated at 8f61210, aligned panels only |
| A08 | Coverage and publication | WP2 D1 | PARTIAL · 120 early issues over 9216 Down leases at 8f61210, lifecycle open |
| A09 | Primitive contracts | WP3 D3 | PARTIAL · 43 probes and 13 late rejections repeated at 8f61210, reachability open |
| A10 | Executable binding | WP3 D3–4 | FAIL · disjoint combine groups repeated at 951b7f1, unresolved synchronization |
| A11 | Same few-row algorithm | WP5–6 L0–5 | PARTIAL · 18 earlier full-layer controls, 300 hot projection points at 8f61210, independent CTA body tested, automatic L5 open |
| A12 | Service resolution and sharing | WP4 C1–3, WP6 X1–2 | PARTIAL · v9, 24 W5 repeats at 8f61210, 12 X1 keys, 32 X2 pairs, automatic crossover open |
| A13 | Split and placement | WP6 X3 | PARTIAL · six controls and five default endpoints, wider scope open |
| A14 | Last arrival and acknowledgements | WP6 X4 | PARTIAL · 10 four-arm keys, 35 repeated Direct keys at 8e0ca8f, automatic selection open |
| A15 | Reachable resource budget | WP6 X5 | PARTIAL · 15 X5 keys at 2acf65e, broader budget scan open |
| A16 | First issue and exit | WP7 | PARTIAL · six start and departure traces at 8f61210, controlled withdrawal pending |
| A17 | Window rotation | WP7 | PARTIAL · 92 reserve withdrawals and 24 page controls, detector failure open |
| A18 | Continuous work and locks | WP7 | FAIL · earlier retry controls, unresolved native racecheck repeated at 951b7f1 |
| A19 | Independent eligible work | WP3 D4, WP7 | PARTIAL · loan claims and rejoin on two seeds, 92 migration controls, attribution open |
| A20 | Release and regression | WP8 | PARTIAL · two 92-key native sessions, 240 complete keys and an interrupted W4 stratum at 8f61210, final releases open |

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
| M5.3.1-D07 | WP4, service binding | Host path, raw device overrides or compiled price coordinates | Keep the measured fragment subset for the compiled depth and K values and the predictor grids in an immutable schedule section. Rerun RuntimeTables on selected ranges, provider and preissue changes | C1 omitted coordinate, C2 provider, test_phase_pages and schedule roundtrip | Version 9. Recompile after layout changes. Reject contradictory derived prices. Serialized updates drain readers and keep the graph device pointer | 1d1077e |
| M5.3.1-D08 | WP4, shared projection | Routed price at valid, new table or unused slot zero | Encode the entry's widest S=1 stream row at count zero for shared work. Both static placement and lease creation read the same price | test_bootstrap and C3 with only the shared Up service perturbed | No extra device words. Static work has no split surcharge. Predictions count real shared K and channel blocks | 1d1077e |
| M5.3.1-D09 | WP4, W5 intervention | Rebuild a historical launcher or change the four charged service words | In an isolated engine copy the routed service at valid into the otherwise static slot. Compare that proxy to the original price with identical cubin, active variants and input tensors | shared/sweep.py, shared_check.py and 24 keys per session | Isolates the current price choice. No public schedule override. Does not measure the whole R53 change | aea7816 |
| M5.3.1-D10 | WP5, read-only geometry | Replace the plan pointer, add a second loop or specialize the bootstrap | Compile the identical generated entry with a benchmark-only capture and replay header. Bind each layer to a checked descriptor suffix | descriptors.cuh and paired_plans | Opening, projection, normal plan logging and epilogue stay in place. Descriptor loads and local issue remain in F0. No production mode | aea7816 |
| M5.3.1-D11 | WP5, common resources | Infer equality from grid shape or observe a common ceiling and native images | Retain maxntid and replace the one-CTA minimum with a diagnostic maxnreg limit. Read assembler, SASS and driver residency for each actual image | diagnostics/resources.py, physical allocations in each pair | A common ceiling may still give unequal allocations. Never include a capped image in release ranking | aea7816 |
| M5.3.1-D12 | WP5, shared opening | Bind replay addresses in build or at entry | Construct the suffix view before Expert::begin. Restore the ordinary descriptor after the changed-input graph check | W5 smoke failure at aea7816 and repeated two-layer development replay | Covers shared launches before routed placement. Restricted to the benchmark header | 91908a8 |
| M5.3.1-D13 | WP5, phase and lifetime | Match timestamps across launches or emit a per-ticket identity on drain | Join allocation, claim, drain, publication and retirement on a physical CTA and ticket in one invocation. Check K endpoints, disjoint live pages and phase transitions | diagnostics/timeline.py and causality.py | Detailed builds avoid the light observer's forced first prime. Measured perturbation is separate from production timing | 91908a8 |
| M5.3.1-D14 | WP5, projection controls | Compare unrelated primitives or use one kernel body at different grids | Use identical tile, page, and epilogue templates for L0 to L3. Bound the cross-projection grid by actual residency and reset the per-block count at last consumption | diagnostics/projections.cu and projection_check.py | A hot single-expert probe isolates grid and lookahead changes. No claim about the full routed distribution or a new production primitive | 91908a8 |
| M5.3.1-D15 | WP5, ordinary graph nodes | Profile extra launches or query the live capture | Inspect the CUDA graph between calls in the separate copy-free admission capture. Record actual function names, grid, block and dynamic bytes | diagnostics/nodes.py and the W1 two-entry pilot | Detects added copies, memsets and wrong launches per call. Node enumeration does not imply temporal order. No observer in timed calls | b8cb45e |
| M5.3.1-D16 | WP5, external bridge | Recompute a router answer or preserve the first accepted output | Save the actual internal replay at layer zero after admission. Join its X, IDs, probabilities, state, device and seed to the independent single-layer external pair | measure.py capture_routing and archive.check_suite | 26 additional controls. No internal/external ratios or changes to the 71-key denominator | b8cb45e |
| M5.3.1-D17 | WP5, peer selection | Use the nearest key or search the installed grid | Add explicit shape search with raw event arrays and exclusions. Treat native graph errors as exclusions and check tuned entries against the grid | tune.py, peers/collect.py and qualification.py | Tuning and collection are separate. An absent or failed peer cannot win a point | b8cb45e |
| M5.3.1-D18 | WP6, single-row projection | Direct global loads with 32 lanes per row or an octet on each swizzled panel | Use the latter in one WarpDot body for all four warps, with an FP32 sum across panels and the existing partial and epilogue ABI. Expose only a full-compile phase probe with frozen row8 prices | test_warp_dot, lit/warp/single_row, levels and single_row | Keeps asynchronous page retirement and F0/F1/F2 comparable. Changed lane mapping requires new measurements. No automatic eligibility or inherited A1 times | 26b0052 |
| M5.3.1-D19 | WP5, peer identity and repetition | Abort a suite on the first mismatch or keep each independent exclusion | Require all numerical and input checks. Record differing fields for equal-input replays and exclude that key. Identify bundled DeepGEMM by the loaded extension and its owning wheel. Preserve native TensorRT-LLM router outputs in the same call | qualification, observations, frameworks and peer_archive | No second top-k or alternate timing path. The off-grid winners are checked against the complete search and installed tables | 5840d71 |
| M5.3.1-D20 | WP6, physical hit evidence | Retain only a hit count or keep the identity packets | Store every ticket, claimant, unit, coordinate and dot hit in little-endian words. Cross-check the reconstruction against the full observation before packing | single_row/index.py, selftest and single-row-26b0052 | Rechecks phase eligibility, placement, order and counts within the budget. Full timing histories still require regeneration | 9eb3ed8 |
| M5.3.1-D21 | WP7, repeated Direct selection | Rebuild every retry or retain unissued geometry | Diagnose reuse of the current lease only for the same head under exclusive control, invalidating at reset. Always reacquire readiness and request pages | Dispatch::start, test_dispatch, retries/check.py | No additional shared storage or change to Queue. Default code is unchanged. Any promotion requires an uninstrumented comparison and resolution of safety risks | d6f8beb |
| M5.3.1-D22 | WP7, one-factor comparisons | Assemble each runtime choice or reuse the same immutable cubin | Resolve Queue action requests with jq-compile --runtime-only and check the exact changed word against device bytes. Keep reserve eligibility in a separate diagnostic assembly | diagnostics/intervention.py, tail_check.py, development/queue-intervention.json | Source equivalence alone admitted different images. Distinct binaries now invalidate each runtime-only contrast | 8bd2a8d |
| M5.3.1-D23 | WP7, action visibility | Infer borrowing from a mode bit or record handoffs | Measure offers, eligibility, dispatch, completion and group return on each physical warp in a separate image | Expert::run, diagnostics/loans.py and loans.py | A zero-claim action is explicit. Execution counts and uninstrumented samples remain separate | 8bd2a8d |
| M5.3.1-D24 | WP8, disputed decode | Replay routing after the fact or sample actual method arguments and results | Observe softmax selection and expert calls in an isolated diagnostic process. Copy before a possibly in-place expert call. Stamp capture and count on device and read only the last step after the matching history | service/prefix_layers.py, service/audit.py and service/check.py | The ordinary profile remains independent of diagnostic copies. A Graph-enabled worker can execute eager prefill. Score ties and layer errors can be evaluated separately | 98688a8 |
| M5.3.1-D25 | WP7, evidence capacity | Drop rotations or share identical records | Use a per-point dictionary and losslessly restore raw binary32 events, denominators, plans and all loan decisions. Keep standalone dispatches outside loans by count and digest. Validate the full protocol before extraction and again on read | compact.py, loans.py, bundle.py and selftest.py | Complete clock samples stay available. Standalone dispatch order requires regenerating the diagnostic run | f75f086 |
| M5.3.1-D26 | WP7, frame order | Treat the epilogue as completion or measure marker skew separately | Compare adjacent physical ticket lifetimes, check ordered retirement in CUDA and report only instrumented skew | rotation/read.py, test_dispatch.cu and rotation-5840d71 | Avoids charging concurrent execution to the critical path. Completion store times remain unobserved | f75f086 |
| M5.3.1-D27 | WP2, routed hidden matrix | Extend the external tensor ABI or pad a real internal matrix | Use the common typed row stride as the physical descriptor width and the store leading dimension. Retain logical K for arithmetic and dependency cuts | views.mlir, typed_access.py and relations.py compare shifted and padded layouts | Adds only the declared internal storage. No policy change, schedule change or new user layout | a59edf2 |
| M5.3.1-D28 | WP3, execplan and warp line closure | Trust disjoint intervals or verify the entire launch and storage contract | Derive the required storage and projection bindings once for both lowering and verification. Bind trace presence, target, scheduling fields and launch range at each kernel | storage.mlir and 13 extra stage-10 interventions in contracts/suffix.py | Reject stale and unsupported placement, waits, counts and pitches before emission. New execplan snapshots require an explicit trace bit. Runtime ABI stays at v9 | f429b6a |
| M5.3.1-D29 | WP7, native histories and action evidence | Merge independent sessions or classify repeated pairs | Require two different captures with identical input, UUID and source. Preserve any residual drift and classify resource and work changes separately. Store each loan transaction once with an exact inverse | regressions.py, compact.py and the seed 919 20-key action matrix | Keeps action costs separate from executable policy. Unresolved repeat or release requirements stay open | 30ca2ed |
| M5.3.1-D30 | WP6 X3, diagnostic Direct ranges | Compile three kernels or share the ordinary and instrumented images across arms | Keep both images fixed. Vary one partition word and a private permutation word in separate comparisons. Rotate only ordinal ownership of the second part within its projection | placement/check.py, cyclic.cuh and the 60-key R52 census | Distinguishes physical overlap from locality and equalizes page load by worker. No production schedule override or automatic policy change | 717f46f |
| M5.3.1-D31 | WP6 X1, activation supply and WGMMA | Infer data traffic from a strategy tag or observe actual calls | Observe each supply page, compact destination and resident claim in a diagnostic build. Require inlining on the collective visitor to keep WGMMA inside its caller | sources/check.py and W5 diagnostic C7510 during development | Ordinary execution has no observation branch. Schedule prices and initial owners may vary. Report those differences. Keep assembler rejection active | 1b87572 |
| M5.3.1-D32 | WP4, service changes with explicit runtime controls | Infer intent by a value difference or use the request's field set | Preserve each explicitly supplied control for this update. Validate every declared price against the new grid. Derive omitted controls on a grid change | test_service_transaction, test_pairs and the rejected X2 development comparison | Same schedule schema and device layout. A stale price equal to the active table now fails on an incompatible grid. No persistent override state | 6bd55b9 |
| M5.3.1-D33 | WP6 X2, coupled fragments | Select independent prices by copying the pair or use real prices for each legal family | Hold self supply, one frame and unit target in the first comparison. Keep compiled supply and the resolved split rules in the second. Compare the paired Up and the independent Down separately | pairing/check.py, test_pairs and test_service_transaction | Keeps prices, placement and actual participation visible. Does not authorize automatic coupling | 21f6aaa |
| M5.3.1-D34 | WP1 and WP6, archive capacity | Truncate records, split the archive externally or losslessly transpose integer columns | Preserve raw samples and integer histories. Encode reversible differences in each column and check the exact member digest after reconstruction | columns.py, bundle.py and pairing/pack.py | Leaves the per-file and total size limits intact. Wider records use a variable suffix without losing their original field order | 21f6aaa |
| M5.3.1-D35 | WP6 X4, mixed-width Down publication and retirement | Couple all changes or withdraw each independently | Keep the production queue. Compare per-panel arrival with fused credits, limit outstanding tickets separately and delay release in a third control | CombineUnit::arriveWide, test_combine_unit and ack/check.py | No mode switch or production default change. Wide counters count producer panels including shared. Queue depth, ticket use and the lifetime of each frame are distinct | 46f61d5 |
| M5.3.1-D36 | WP6 X5, resident activation storage | Infer exclusion from the current strategy or require an explicit build budget | Accept zero bytes only with unreachable resident input and charge positive reservations in full. Compare the trimmed image with and without launch padding | ChooseCapabilities, Capabilities::validate, test_resident_budget and storage/pack.py | Preserves default capacity and v9. A zero allocation gives up future resident updates on this image | 2acf65e |
| M5.3.1-D37 | WP2 D2, physical segments of routed H | Split the descriptor table or map each aligned panel through the two endpoints | Require identical logical ends and physical bases on the Up and Down contracts. Apply one verified column map at SwiGLU store and at each TMA panel | views.mlir, typed_access.py and relations.py | Preserves K cuts, events, prices, partial layout and shared input. Reject gaps, physical overlap, misalignment and mismatched endpoints | c912339 |
| M5.3.1-D38 | WP1 projection event storage | Retain decimal arrays or predict ticks and escape every inexact value | Preserve binary32 CUDA events and call counts, verify the exact canonical record on expansion | event_codec.py and both projection archives | Removes duplicate normalized decimals without changing a sample | ee16a08 |
| M5.3.1-D39 | WP7 repeated losses | Replace a drifting session or report supplementary observations separately | Keep the primary denominator fixed. Join two further priority sessions only after checking inputs, rotations, captures, source and UUID | regressions.py and tails-8bd2a8d | A repeated opportunity is insufficient for a causal claim | ee16a08 |
| M5.3.1-D40 | WP3 synchronization diagnostics | Modify the worker or isolate initialization and queue access in diagnostic builds | Keep the production protocol unchanged. Compare single-thread initialization and an isolated lock with independent controls | barriers/run.sh and barriers-2acf65e.json.xz | Retains sanitizer failures and their scope. Neither diagnostic supplies a production barrier | ee16a08 |
| M5.3.1-D41 | WP6 X4 wider validation | Repeat all three withdrawals or isolate normal versus wide over all five workloads | Retain the original four-arm evidence and add a separate seven-size two-arm sweep including 512 and 1024 | ack/collect.py and ack/pack.py | Measures sensitivity to large shapes before any automatic selection. No change to the default | 8e0ca8f |
| M5.3.1-D42 | WP8 peer eligibility | Assume a single tuned peer or derive candidates from independent admission | Qualify each workload on both routing boundaries. Preserve successful native libraries, exclude explicitly disabled tuners from ranking and require all eligible methods in both directions | peers/catalog.py and qualification-c912339.json.xz | Adds per-call node checks to release admission. Mechanism contrasts retain their fixed reference | dcaf0d5 |
| M5.3.1-D43 | WP8 Torch Grouped router | Compile projection and softmax together or materialize the declared logit tensor inside the graph | Pass the BF16 projection result to the compiled route and experts. Preserve automatic tuning and the same operations in the timed graph | rounding/observe.py and rounding-c912339.json.xz | Affected peer must qualify again. The change does not alter Jacquard or any installed competitor | dcaf0d5 |
| M5.3.1-D44 | WP1 and WP8 release statistics | Sign a seed alone or bind input generation, eligibility and reduction to one revision | Bind qualification, source, calibration, policy, tuning files and statistics before generating holdout inputs. Repeat semantic checks before ranking and retain per-key drift and input equivalence | freeze.py, archive.py, release.py | Prior pilot data cannot pass the release gate. An external provenance system would be needed to authenticate coordinated rewrites | dcaf0d5 |
| M5.3.1-D45 | WP6 X4 repeat linkage | Treat both runs as separate samples or pair each repeated key | Recheck both sweeps, match device, operands, executable SASS, schedules, ticket order and outputs, then resample the 35 paired keys | ack/repeat.py and wide-8e0ca8f.json.xz | Separate compilations retain distinct cubin digests. Natural Direct coverage alone cannot establish automatic promotion | WP6 repeat |
| M5.3.1-D46 | WP5 observation linkage | Match by shape or by the measured execution | Require the same native revision, UUID, tensors, replay results, generated template and ordinary SASS. Record each physical WG stream apart from the CTA ticket order | gates.py, order/check.py and physical-dcaf0d5.json.xz | Keeps different legal interleavings visible and excludes unmatched clocks from causal use | 7c92843 |
| M5.3.1-D47 | WP5 resource controls | Treat a shared flag as a resource match or intervene on the compiler ceiling | Measure two more ceilings across the same six inputs. Require actual allocation and a drift-free pair for each contrast | isolation.py and smoke-dcaf0d5 | Intervention can change instructions. Keep each cap separate from the native estimates | 7c92843 |
| M5.3.1-D48 | WP5 projection population | Extrapolate from isolated rows or replay all experts | Reconstruct each layer from the measured graph, verify slot order and compare every complete projection with its reference | distribution/collect.py and distribution/check.py | Removes the one-expert sampling assumption. Separate expert launches and dense input still differ from the worker protocol | 7c92843 |
| M5.3.1-D49 | WP1 and WP8, competing GPU work | Inspect PIDs only or also account for invisible allocations | Observe NVML before and during each command. Require five clean samples, pin the UUID and stop the measurement on foreign clients or unexplained memory | jqbench.guard, test_guard and the interrupted W5 shard | Adds no operations to a graph. Polling cannot prove uninterrupted exclusivity between observations | a172809 |
| M5.3.1-D50 | WP6 X4, external and Queue coverage | Extrapolate from natural Direct or repeat each withdrawal within each dispatch | Pair normal and wide at three sizes on all four routes with independent Direct and Queue builds. Check matched work and count actual acknowledgements | ack/cross.py and ack/pack.py | Estimates each within-dispatch change separately. No automatic selection or causal dispatch claim | 71fbe1c |
| M5.3.1-D51 | WP3 and WP8, detector results | Trust a status or read each original summary and exit | Require the exact native and control populations with source and fixture checks. Reject native failures in G1 even if the ledger reports success | barriers/check.py and barriers-2acf65e.json.xz | Retains positive controls and unresolved failures separately from the ordinary test suite | 71fbe1c |
| M5.3.1-D52 | WP7 and WP8, regressions outside the frozen 92 | Use only a historical list or discover new losses per release | Recheck both full releases and repeat the native and five intervention groups on each additional loss twice. Join the original 92 to the regression seed alone | followup.py and regressions.py | Keeps drift and resource flags and enforces matching UUID, input and rotation. No new performance rule | 71fbe1c |
| M5.3.1-D53 | WP3 detector isolation | Infer that every race report is a lock error or vary the publication protocol outside the worker | Check 65 generations with block-scope release and acquire, ordinary arrivals, asynchronous arrivals and a block control | visibility/exchange.cu and visibility/observe.py | Diagnostic only. Neither a successful payload nor a detector limitation establishes safety of the full worker | 71fbe1c |
| M5.3.1-D54 | WP1 storage of complete diagnostics | Discard old packets or encode clock and event columns separately | Retain all values and require byte equality after rebuilding each original array file and fixed-provider record | timeline/records.py, bundle.py and the 91908a8 capture | Archival NPZ reconstruction requires a compatible NumPy and zlib writer. Mismatched bytes are rejected | 71fbe1c |
| M5.3.1-D55 | WP8 mixed peers | Pass a UUID directly to every installed backend or verify the ordinal first | Resolve the monitored UUID to one ordinal in a separate process and check enumeration before worker creation | ordinal.sh and the W5 graph admission failure | Preserves the peer environment, device and method list. A disagreeing mapping aborts the invocation | 71fbe1c |
| M5.3.1-D56 | WP6 and WP7 evidence | Accept a coverage state or recompute the withdrawals | Bind the X1 through X5, rotation, retry and single-row contrasts to the native revision and check exact study membership | withdrawals.py and the individual study readers | Missing or stale interventions invalidate G1. Different historical revisions remain separate | 71fbe1c |
| M5.3.1-D57 | WP5 projection mismatch | Keep only flat indices or recover the individual grouped operands | Preserve the failing record, invert the original concatenation and recompute only failed rows on CPU for localization | distribution/diagnose.py and distribution-failure-dcaf0d5.json.xz | No corrected value enters admission. A failing call still raises the original error | 71fbe1c |
| M5.3.1-D58 | WP1 and WP5, descriptor setup | Copy each map on the default stream or upload a host table on the allocation stream | Batch activation maps in the native constructor and all six maps in the projection harness. Complete weight pointer and map writes on the current PyTorch stream during setup | test_projection_descriptor_order, test_native_descriptor_reuse and streams/measure.py | Preserves graph addresses and submission order. No extra launch, device barrier or copy in forward. Repeat affected diagnostics | 373a43e |
| M5.3.1-D59 | WP3 and WP7, frame publication to the priming warp | Transfer just the index or also order the frame stores | Use one common shareFrame helper to synchronize only the participating warp on a successful allocation, before the first read in opening and steady-state control | test_worker.cu and frames/observe.py | Establishes intra-warp memory order. Affects worker instructions and requires new graph, resource and timing evidence. Does not resolve the inter-warp detector reports | 8f61210 |
| M5.3.1-D60 | WP1, WP3 and WP4, evidence integrity | Trust reported outcomes or recheck the suffix, price words and physical work | Freeze the probe stage and diagnostic independently. Derive charges from live intervals and join a feed to its actual chain and completion | protocols.py and eleven additional mutations in selftest.py | Rejects a changed executor, charge or compiler path even with an intact summary. Does not authenticate a coordinated rewrite | 1287448 |
| M5.3.1-D61 | WP1 and WP8, intermediate evidence | Keep all iterations in the current results directory or retain superseded runs at a fixed Git tree | Keep older layout, segmented, worker and fixed controls at 8f61210 with member digests in earlier.json. Keep active gate inputs local | Byte comparison after git archive and the offline self-test | Preserves the previous runs for historical reproduction within the current report size budget. No acceptance depends on an external checkout | 1287448 |
| M5.3.1-D62 | WP5, partial diagnostic coverage | Wait for 97 keys or independently test the projection cases with parents in smoke | Share the population decoder between four smoke overlaps and the complete six population requirement | gates.smoke_populations, distribution.check and verify.sh | Intermediate checks cannot satisfy G0. Each retained population still needs its own parent capture | 1287448 |
| M5.3.1-D63 | WP5, logical and physical order | Compare only the CTA ticket order or preserve every per-group sequence | Store group assignments per CTA ticket, plus explicit permutations for nonmonotone streams. Compare both exact and group-renamed sequences | order/streams.py and the 174 rotations of dcaf0d5 | Shows the confound even with matching allocation order. Structural timing checks cannot replace raw trace replay | 1287448 |
| M5.3.1-D64 | WP0 and WP1, progress reconstruction | Trust the indexed status or rebuild the progress ledger | Reopen native inputs, layer domains, tests and all referenced studies. Compare each field and the companion captures. Keep the original fault-run stamp during reindexing | inventory.py, ledger_rows.py and four changed ledger rows | A reproducible progress report can still contain failures. Release checks have separate evidence paths and do not inherit progress status | bc4f34d |
| M5.3.1-D65 | WP1 and WP5, partial mechanism coverage | Infer coverage from available folders or freeze a workload slice | Derive each slice from the full matrix. Require the natural parent for every external bridge. Bind supplemental clocks and projections to their own parent graphs | archive.mechanism_keys, gates.additional and order.streams | Early repeats are independently inspectable. The full gate still requires 97 keys. Superseded protocol evidence is retained by the D61 method | bc4f34d |
| M5.3.1-D66 | WP1 and WP4, runtime identity | Check selected switches or reconstruct every device word | Independently decode schema 9 ranges, active and unused variants, shared and routed prices, gains, providers and controller fields from the resolved schedule | schedule_words.check and 21 mutations on W1 and W5 | Detects an inconsistent payload after a digest update. Does not by itself establish the origin of the calibration or prove a GPU read | bc4f34d |
| M5.3.1-D67 | WP5 and WP6, projection drift | Repeat a drifting phase or repeat every width for that row count | Record the entire second sweep once, in original order, with state snapshots outside timing. Reconstruct the trigger from the raw events and retain both attempts | levels/measure.py, projection_check.py and two W1 counterexamples | The earlier shape sweep is exploratory. The complete gate requires the observation metadata and any necessary retry | bc4f34d |
| M5.3.1-D68 | WP1, independent device observation | Keep only the final exit or retain every monitor sample | Bind each accepted native observation to a successful interval by source, UUID and UTC time. Require disjoint intervals per device and recheck isolated attempts separately | monitors.py and windows-8f61210.json.xz | Exposes attribution failures between admission and timing. Monitoring is sampled and cannot establish continuous exclusive access | bc4f34d |
| M5.3.1-D69 | WP1 and WP5, staging | Require a completed holdout to inspect G0 or isolate the shared evidence | Package the four attribution suites and their native protocols independently. Rebuild the task ledger from the verified records and bind the fault run to its actual reader revision | archive.py, inventory.py and the missing release dependencies of an earlier G0 invocation | A partial attribution packet can expose failures before selection or registration. G1 still requires both releases and every intervention | 951b7f1 |
| M5.3.1-D70 | WP1 and WP5, graph identity | Infer graph nodes from qualification or observe the actual diagnostic graph | Collect call boundaries during independent admission of every attribution arm. Check library identity and tuning against the native qualification. Recount missing observations separately | measure.py and the 8f61210 smoke archive | Earlier mechanism timing is usable for diagnosis. A linked peer catalog cannot substitute for missing call boundaries | 951b7f1 |
| M5.3.1-D71 | WP5, reporting matched resources | Take an arm's fastest measurement or follow the suite definition order | Inspect native, bounded, ceiling160, ceiling192 in order and use the first budget with clean matching allocations in both pairs. Publish every alternative | isolation.evaluate, six matched keys and the W1 width difference | A descriptive diagnostic after inspection. Different SASS and physical schedules remain confounders. No production rule or winner selection | 951b7f1 |
| M5.3.1-D72 | WP3 and WP7, last reader | Infer page safety from outputs or inspect the empty barrier before the final credit | Rotate the last reader across all participating warps in a standalone test. Compare copy and initialization independently in temporary includes | test_page_reuse.cu and page_reuse/observe.py | A one-page run excludes cyclic overwrite. The full detector results remain binding. No production synchronization or dispatch changes | 907f334 |
| M5.3.1-D73 | WP8, lifetime of the installed TensorRT-LLM comparison | Keep its context across keys or close it after each complete comparison | Use one fresh native process per release key for the TensorRT-LLM adapter on every workload. Keep the same process for admission, both directions and any retry. Leave the other methods and their order intact | W4-oom-8f61210.json.xz and test_comparison_workers.py | Bounds cross-key state outside GPU events. Increases setup time. The interrupted shard must start anew. No release is approved by the host test | f2db639 |
| M5.3.1-D74 | WP1, WP5 and WP8, incomplete study | Keep summaries alone, duplicate full packets or index identical bytes | Retain the complete failed G0 packet through a member map. Keep the four complete 60-key strata and verify the interrupted prefix separately. Apply the same safety failure to the progress and native ledgers | reassemble.py, interrupted.py, inventory.py and the 8f61210 captures | Independent readers can reproduce the two gate failures. Earlier controls use the D61 Git archive procedure. The entire failed workload needs a fresh run | c269e11 |
| M5.3.1-D75 | WP1 and WP8, provenance | Trust acquisition alone or enforce suite identity when reading the archive | Require a clean measurement driver, matching invocation, one script digest per driver revision and globally distinct captures across formal studies. Bind holdout to the registered script. Preserve the explicit ceiling exception | Resealed smoke, mechanism and regression faults in selftest.py | Standalone historical reductions can still display unstamped data. No formal gate accepts it. Coherent forgery of the entire collection cannot be excluded by internal checks | f933148 |
| M5.3.1-D76 | WP3 and WP7, empty page credits | Change production, dismiss the findings or isolate the reporting thread and tool version | Compile each probe once. Move the representative between lanes, then count the same readers individually in a diagnostic build. Keep the native detector failure | retirement/check.py, the four-version logs and matching instructions at c269e11 | Distinguishes version sensitivity, isolated refill and full executor findings. No production credit, policy or acceptance change | d5522b0 |
| M5.3.1-D77 | WP5 L0 and L1, projection boundary | Treat a capped grid as persistence or compare distinct bodies on the same tasks | Share one full reduction and epilogue. Run one tile per CTA at one and two frame allocations in the same standalone image. Run the loop at the same grid and two frames before applying the grid cap. Check captured launch parameters and matrix instructions | test_projection_stream.py, distribution/check.py and the W1 task counts | Separates allocation from grid changes. Register use and loop code still vary together. No production change or timing claim | 9495646 |
| M5.3.1-D78 | WP1 and WP8, process supervision | Terminate the first group or supervise every live member of the experimental session | Before accepting the leader exit check for live descendants. On rejection signal session members individually through Linux PID descriptors, then check for termination. Pin digests of previous acquisition revisions | test_guard.py and the three isolated qualification attempts | Prevents subsequent captures from overlapping abandoned workers in a separate timeout process group. Retains the original device accounting and rejection rules | 3e9ec6f |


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
The [full evidence](https://github.com/pengjh0111/Jacquard/tree/907f33465945d9297b14f2f1ef8c19896b0780de/reports/m5.3.1/results/typed-dfc6965) contains the input and final IR, kernel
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

### Clean replay of WP2–4 on 1d1077e

The services worktree used a fresh native build. The commands below used
separate idle devices for independent diagnostics. Each invocation contains
its own UUID. The records are not combined into a single execution timeline.

```sh
exp=reports/m5.3.1/experiments
CUDA_VISIBLE_DEVICES=1 OUT=/tmp/jqa2/service-contracts bash "$exp/contracts/run.sh"
CUDA_VISIBLE_DEVICES=2 OUT=/tmp/jqa2/service-views bash "$exp/typed/run.sh"
CUDA_VISIBLE_DEVICES=3 OUT=/tmp/jqa2/service-claims bash "$exp/workers/run.sh"
bash "$exp/verify.sh" --views
bash "$exp/verify.sh" --protocols "$(git rev-parse 1d1077e)"
PYTHONOPTIMIZE=1 bash "$exp/verify.sh" --self-test
```

The [typed replay](https://github.com/pengjh0111/Jacquard/tree/907f33465945d9297b14f2f1ef8c19896b0780de/reports/m5.3.1/results/typed) passed 18 checks, with 100 of 5120 Down
issues preceding a pre-release mark outside the requested interval.
The [contract inventory](results/contracts) covers the ten entry points,
40 suffixes, 41 expected rejections and two successful provider edits.
The self-test removes a real typed trace and substitutes the old C2 table
in separate copies. Both fail at the intended checker with Python assertions
disabled. Removing a shared timing event also fails. The complete gate is open.

| Probe | Measured word or lease price before and after | Routed owner changes / matching leases | Scope |
|---|---|---:|---|
| C1 | 967 to 1208 | 3 / 1512 | W1, synthetic completed prime grid. The single-hole twin fails before publication |
| C2 | 1102 to 1151 | 0 / 4760 | W2, measured provider services. A changed word need not move work |
| C3 | 26280 to 32584 | 358 / 2432 | W5, isolated shared Up perturbation. Routed packed price stays at 973 |

The [worker logs](https://github.com/pengjh0111/Jacquard/tree/8f612105c3f524a80a986fad75c886b8a7162c4c/reports/m5.3.1/results/workers) bind supply to 1512 W1 external and
2712 W5 internal actual chains. Self supplied all chains locally. Delegate
ran one feed per chain in both cases. Each restricted group executed all
432 W1 or 800 W5 combines, with matched completion and rejoin records.
The two groups were disjoint. Excluding both was rejected. These are
repriced D3 and D4 observations. They do not isolate fixed ownership,
general credit pressure, arbitrary register mappings or all cancellation cases.

### W5 price-only reversal

From the clean 1d1077e worktree, the script was invoked by absolute path
with CUDA_VISIBLE_DEVICES=1 and OUT=/dev/shm/a2-shared-1, then repeated
in new directories. The [driver](experiments/shared/sweep.py) is identified
separately by its SHA-256 in the stamp. The clean worktree provided all bench
helpers and production code. The [raw events](https://github.com/pengjh0111/Jacquard/tree/c269e11cea11b5254473531e53e5694fe954c48d/reports/m5.3.1/results/shared) and
[second session](https://github.com/pengjh0111/Jacquard/tree/c269e11cea11b5254473531e53e5694fe954c48d/reports/m5.3.1/results/shared-repeat) retain the clocks, attempts, graph
checks, input and table hashes, placement pairs and all output witnesses.
`bash reports/m5.3.1/experiments/verify.sh --shared "$(git rev-parse 1d1077e)"`
reconstructs both price rows, verifies static costs, checks the full rotated
layer set and recomputes drift, medians and ratios. The proxy copies four
routed service fields at valid into slot zero on one private device table.
The second engine uses the unmodified production table. The cubin is common
within each pair. Neither graph contains tracing or a table copy.

All 24 seed 7301 keys used two rotations and had identical paired outputs,
cuts and static owners. Changing the static row changed 22241 of 47786
routed initial owners on layer zero. Including 21600 static leases gives
the historical denominator 69386. Across both layers the corresponding
routed count is 44448 of 95550. R53's 17690 was observed under different
service semantics. These measurements do not estimate the total R53 to N
change. The proxy and production prices were both resolved on 1d1077e.

The geometric mean of proxy time divided by production time was 1.00951
for session one and 1.00439 for session two. Session one repeated one key
after drift. All retained attempts met the direction threshold. The first
session had six improvements over 3 percent, the second five. Natural 4,
hot:8 64 and zipf:1.2 1024 crossed that band both times. Four slowdowns
crossed it both times, uniform 256 and 1024, zipf:1.2 64 and natural 1024.
Changing the price is a correctness fix. These sessions provide no basis
for promoting a performance policy or for reverting to an incorrect price.

The second invocation first failed require_idle before any measurement.
A new directory was used after the device was available. In the completed
second session uniform 4 changed from about 360 to 1000 microseconds on
both arms, with 144 of 200 retained samples above 1.5 times the minimum.
The direction drift test did not flag that simultaneous change.
The [third session](https://github.com/pengjh0111/Jacquard/tree/c269e11cea11b5254473531e53e5694fe954c48d/reports/m5.3.1/results/shared-monitor) used the same UUID and seed
with a separate nvidia-smi process sample every half second. The
[485 samples](https://github.com/pengjh0111/Jacquard/blob/c269e11cea11b5254473531e53e5694fe954c48d/reports/m5.3.1/results/shared-monitor/device.gz) reporting a process all
identify the experiment PID. Uniform 4 returned to 359.772 and 361.612
microseconds. The cause of the earlier anomaly is unknown. All original
samples remain archived. The third geometric mean was 1.00419, with all
four prior repeated slowdowns and the same three repeated improvements.
The independent compilations have distinct binary hashes. Only pairs
within one invocation share an image. These runs reuse one seed.

```sh
PYTHONPATH=reports/m5.3.1/experiments python - <<'PY'
from pathlib import Path
from subprocess import check_output
from shared_check import describe, shared
sha = check_output(["git", "rev-parse", "1d1077e"], text=True).strip()
for name in ("shared", "shared-repeat", "shared-monitor"):
    describe(shared(Path("reports/m5.3.1/results") / name, sha))
PY
```

The repriced D3 pair itself moved 2 of 1512 W1 initial owners and 109
of 2712 W5 owners. An [additional intervention](https://github.com/pengjh0111/Jacquard/tree/8f612105c3f524a80a986fad75c886b8a7162c4c/reports/m5.3.1/results/fixed) therefore
held all prices and placements fixed on the self cubin. The services
checkout ran the fixed/run.sh driver by absolute path with CUDA_VISIBLE_DEVICES=0,
CLAIMS=/tmp/jqa2/service-claims and OUT=/tmp/jqa2/fixed-1. Substituting
only the typed delegate mask yielded 1512 and 2712 matched feed events
respectively. The self controls had zero feeds. In each pair the domain,
owners, unit costs and outputs were identical. The offline checker decodes
both tables and joins physical providers and consumers. These traces
isolate the branch and handoff, without a timing claim.

## WP5 • Full diagnostic executor

The paired driver captures the direct geometry separately for each layer
and refreshes it for changed X. A diagnostic pre-include supplies the
capture and replay types. The runtime suffix holds counts, prefixes,
intervals, goals and immutable leases only. The normal plan pointer is
untouched. Upload and capture occur outside Graph timing. F1 and F2 use
the same overrides with dispatch changed. The normal N and R53 entries
come through prepare. A separate per-layer plan observation is joined to
the corresponding graph result. It is a different invocation from the
timed events. Local order is unknown until a physical trace is joined.

The first development checks used the W1 natural 1 and W4 hot:8 1024
smoke pilots. No pilot is in the release matrix. The W1 native F0 and
F1 allocations differed. Passing a global maxrregcount did not constrain
this launch-bounded entry. A diagnostic PTX limit produced a common
allocation for the W1 construction pair, while F2's actual use was
different in the bounded selection pair. On W4 the first unconstrained
200-register diagnostic failed the resident grid check before launch.
This invalid pilot was discarded from comparison. The driver now checks
the file budget per thread and the register quantum before assembly.
A fresh W4 assembly and module load at 168 showed one resident CTA for
both direct images, with no stack or spills. No production behavior
changed. The raw Graph archive now uses lossless XZ across adjacent
JSON lines. It keeps all directions and rejected first attempts. The
G0 and G1 obligations still include independent admission across all
peers, local order, L0–L5, the complete matrices and the regression audit.

The WP5 bench gate ran `CUDA_VISIBLE_DEVICES=2 scripts/check.sh` in
the isolated ab build. It passed 30 lit files, all 36 CUDA tests and 381
pytest cases in 1363.18 seconds of pytest time. The one optional checkpoint
case skipped. Lint and formatting passed. The gate does not cover the new
diagnostic bench tools. Their separate checks passed ruff, clang-format,
normal and optimized verifier tests, and the targeted device checks above.
Formal six-point results and the release gate remain outstanding.

### WP5 • Bootstrap failure and incomplete clean smoke

At aea7816 the clean smoke sweep used one idle H800 per shard, W1 on
CUDA_VISIBLE_DEVICES=0, W4 on 1 and W5 on 2. Use the commands below with
the native environments in experiments/README.md. The [five completed
points](https://github.com/pengjh0111/Jacquard/tree/c269e11cea11b5254473531e53e5694fe954c48d/reports/m5.3.1/results/smoke-aea7816) are exploratory. The sixth [failure
record](https://github.com/pengjh0111/Jacquard/blob/c269e11cea11b5254473531e53e5694fe954c48d/reports/m5.3.1/results/failed-aea7816.json.xz) contains the initial comparison and
the aborted W5 F0 invocation. See its [CUDA error](https://github.com/pengjh0111/Jacquard/blob/c269e11cea11b5254473531e53e5694fe954c48d/reports/m5.3.1/results/failed-aea7816.json). Do not use this set as the six-point gate.

```sh
exp=reports/m5.3.1/experiments
bash "$exp/run.sh" --suite smoke --seed 919 --workload "$w" --out "$LAB/smoke/shard-$w"
PYTHONPATH="$exp" python - <<'PY'
from archive import check_suite, Path
from matrix import SMOKE
print(check_suite(Path('reports/m5.3.1/results/smoke-aea7816'), 'smoke', SMOKE[:5], 919))
PY
```

Last-attempt medians in microseconds per call, ordinary allocations.
The two F1 columns come from separate pairs. The W1 single-token peer
still exceeded the 3 percent drift band after the retry.

| Key | F0 | F1 with F0 | F1 with F2 | F2 | R53 | N | SGLang Triton |
|---|---:|---:|---:|---:|---:|---:|---:|
| W1 natural 1 | 108.51 | 132.04 | 132.07 | 145.22 | 131.22 | 132.07 | 48.40 |
| W1 natural 16 | 467.92 | 519.47 | 519.97 | 552.30 | 512.22 | 517.86 | 292.27 |
| W1 natural 64 | 655.63 | 696.63 | 696.30 | 733.76 | 699.50 | 698.24 | 405.24 |
| W4 natural 1024 | 6347.58 | 6367.16 | 6368.41 | 6369.85 | 6370.74 | 6365.40 | 1939.24 |
| W4 hot:8 1024 | 5488.45 | 5508.65 | 5509.65 | 5522.93 | 5499.84 | 5507.82 | 1928.95 |

Deviation D12 affected the replay-only header. The shared Up path in
Expert::begin can consume a descriptor before bootstrap.build. An
uninitialized address caused an illegal memory access. The diagnostic
constructor now binds the runtime suffix at entry. A development rerun
on the failing input completed admission and all comparison groups.
Recheck all six points together on a clean revision. No retry changed the
failed comparison to a different method.

### WP5 • Physical trace and projection controls

The detailed build emits the CTA, warp, invocation, lease, ticket, unit,
participant, K page and slot phase in one trace. A first-MMA timestamp
precedes the first step. Last MMA denotes completion of the final drain.
The H brackets straddle publication. The acquire observation follows
the readiness decision. Neither mark measures a memory visibility latency.
The page verifier checks generation on the first storage unit of each
page and prohibits overlapping live allocations. Slot storage survives
frame release until combine and grid departure. Per-class interval unions
overlap and cannot be summed. The cross-chain gap includes other activity
on the same physical group. It is not an idle cycle counter.

Deviation D13 uses paired timing outside that invocation for perturbation.
The light observer can force a first prime. The detailed build suppresses
that override. Tag 58 does not cover every opening enqueue, so allocation
and chain claims carry the ticket coverage check. Additional wait reasons,
peer kernels and progress stress are open. Deviation D14 compares an
isolated, dense expert with true projection dimensions and BF16
epilogues. L3 uses whole-K cross-CTA release and acquire. Split and band
controls, distributed row counts, cold rotation, and actual L4/L5 joins
remain open. These controls cannot establish a few-row promotion.

The WP5 timing gate used `CUDA_VISIBLE_DEVICES=3 scripts/check.sh` in
the isolated causal checkout. It passed 30 lit files, 36 CUDA tests,
381 pytest cases in 1333.45 seconds and lint and format checks. The
optional checkpoint case skipped. The benchmark and report scripts
also passed ruff and the new CUDA sources passed clang-format. Normal
and optimized self-test, --views, and --protocols at 1d1077e passed.
Development timeline runs used indices 0, 3, 5 and 6 and each passed
three-arm analysis. The single-token trace also passed missing-file,
generation, part and layer fault injection. Bidirectional W1 and W4
projection probes passed offline reconstruction in development mode.
The next step is clean smoke, physical timing, and the remaining G0
controls before attributing gains.

### WP5 • Six-point replay after the shared opening repair

The [raw six-point archive](https://github.com/pengjh0111/Jacquard/tree/907f33465945d9297b14f2f1ef8c19896b0780de/reports/m5.3.1/results/smoke-91908a8) and [derived
comparisons](https://github.com/pengjh0111/Jacquard/blob/907f33465945d9297b14f2f1ef8c19896b0780de/reports/m5.3.1/results/paired-91908a8.json) use a fresh clean build of
91908a8518120e10b9b5530060a5edd0a2298d5c, seed 919. W1, W4 and W5
used idle H800 indices 0, 1 and 2 respectively. The actual UUID is in
each point. Native R53 and SGLang interpreters were separate from this
build. All five comparison groups completed on all six keys. The 13
weight rotations agreed across arms in the checks of logical result,
decomposition, placement and provision. Timing groups have separate
physical observations. This is an exploratory control group.

| Key | F0 | F1 with F0 | F1 with F2 | F2 | R53 | N | SGLang Triton |
|---|---:|---:|---:|---:|---:|---:|---:|
| W1 natural 1 | 108.24 | 132.03 | 132.49 | 145.54 | 131.23 | 132.07 | 48.40 |
| W1 natural 16 | 467.10 | 519.69 | 520.05 | 552.26 | 512.74 | 520.70 | 292.31 |
| W1 natural 64 | 633.29 | 701.44 | 703.83 | 733.95 | 700.09 | 699.69 | 405.22 |
| W4 natural 1024 | 6337.38 | 6365.99 | 6366.36 | 6370.11 | 6367.87 | 6366.70 | 1856.50 |
| W4 hot:8 1024 | 5494.03 | 5509.64 | 5508.13 | 5521.95 | 5499.28 | 5507.84 | 1937.43 |
| W5 natural 1024 | 2258.82 | 2487.94 | 2488.32 | 2465.29 | 2400.06 | 2491.88 | 547.18 |

Times are pooled medians of the last attempt in microseconds per call.
The sample unit for the descriptive bootstrap is a paired key in each
reported slice. It does not describe variance across machines. First
attempts, all last attempts, pairwise drift filtering and whole-key
filtering remain distinct. W1 natural 1 and W4 natural 1024 still
show peer drift after retry. The geometric mean of F0/peer is 2.4629
over six and 2.3253 over four after that exclusion. F1/F0 is 1.0890,
F2/F1 is 1.0321 and second/first F1 is 1.0012 over all six. R53/N is
0.9900. These differences include resource and instruction changes.
W1 native construction allocations differ. Under the common ceiling the
three W1 construction pairs match in the recorded allocation fields and
the F1/F0 ratios are 1.2251, 1.1250 and 1.1048. The native W1 selection
pairs match. W4 construction and selection ratios are all within 0.5
percent of unity, even though substantial residuals remain. W5 changes
direction for selection under a register ceiling. No isolated component
latency follows from these ratios.

A [separate W1 repeat](https://github.com/pengjh0111/Jacquard/tree/907f33465945d9297b14f2f1ef8c19896b0780de/reports/m5.3.1/results/repeat-W1-91908a8) used index 3 because
the initial detailed traces were on that device. No cross-UUID pairing
was used to price instrumentation. The [single-token trace](https://github.com/pengjh0111/Jacquard/tree/907f33465945d9297b14f2f1ef8c19896b0780de/reports/m5.3.1/results/timeline-91908a8)
retains all nine physical streams of records, one file per arm and
rotation. Across the three layers the detailed F1 first routed step
followed F0 by 19.104, 16.928 and 16.928 microseconds from their
respective CTA origins. The unobserved/light/detailed F1 medians were
131.864, 131.712 and 147.643. Descriptor replay retains lookup and local
issue. The independently compiled ordinary binaries have different file
hashes across sessions. The W1 repeat and the ordinary trace controls
matched in SASS, allocations, schedule, inputs and checked outputs.
These joins do not identify the same invocation.

### WP5 • New tail risk

On [repeat W5](https://github.com/pengjh0111/Jacquard/tree/907f33465945d9297b14f2f1ef8c19896b0780de/reports/m5.3.1/results/repeat-W5-91908a8) on the original UUID, N rose
to 2496.136 from R53 at 2424.668 microseconds. Both sessions were
slower, by 3.83 and 2.95 percent. Only one crossed the descriptive band.
We tested a price-only intervention at the same seed and B in two more
sessions on that UUID, [first](https://github.com/pengjh0111/Jacquard/tree/c269e11cea11b5254473531e53e5694fe954c48d/reports/m5.3.1/results/price919-1) and
[second](https://github.com/pengjh0111/Jacquard/tree/c269e11cea11b5254473531e53e5694fe954c48d/reports/m5.3.1/results/price919-2). The probe changes four private words in
the same cubin. The proxy is not R53. Each session changed 4280 of
16538 initial routed owners across eight layer instances. For natural
both rotations changed 517 of 1984 each. The two natural proxy/actual
pairs were 2442.012/2485.208 and 2455.444/2494.160. Uniform changed
the same number of owners and cost 2187.728/2363.576 and
2205.952/2370.056. Neither zipf nor hot had a consistent direction.
The price correction has a reproducible cost here. It does not identify
all of the N versus R53 loss. The production resolver keeps the measured
service. Placement under uneven shared loads needs further investigation.

### WP5 • Projection and peer evidence

The [projection sweep](https://github.com/pengjh0111/Jacquard/tree/907f33465945d9297b14f2f1ef8c19896b0780de/reports/m5.3.1/results/projections-91908a8) used index 3 for
all five workloads. Each of 240 combinations passed per-phase checks,
counter reset and replay bit checks. Of 2160 paired diagnostic timings
10 exceeded the drift band. The level driver records both directions
without retry. These hot diagnostics are outside the release protocol.
The following are connected L3 medians. TokenM covers 64 live slots at
most, with 128 physical output rows. Row8 covers 8 slots and 64 output
rows. Its activation requests per output set double. At 38 rows it
requires five token blocks and repeats the weight requests five times.

| Shape | Rows | TokenM / row8 microseconds | TokenM / row8 live activation bytes | TokenM / row8 matrix FLOP |
|---|---:|---:|---:|---:|
| W1 | 2 | 39.20 / 24.82 | 147456 / 294912 | 603979776 / 75497472 |
| W1 | 38 | 37.74 / 31.72 | 2801664 / 5603328 | 603979776 / 377487360 |
| W4 | 2 | 256.86 / 228.15 | 5505024 / 11010048 | 22548578304 / 2818572288 |
| W4 | 38 | 237.99 / 830.08 | 104595456 / 209190912 | 22548578304 / 14092861440 |
| W5 | 2 | 46.11 / 28.06 | 270336 / 540672 | 1107296256 / 138412032 |
| W5 | 38 | 43.54 / 51.98 | 5136384 / 10272768 | 1107296256 / 692060160 |

The byte and FLOP columns count projected requests and padded matrix
work from geometry. There is no hardware bandwidth inference. The
single-expert projection run does not authorize a default change.
The G0 controls still need full route populations, a dedicated resource
variant, the 71 keys and independent peer qualification. G1 and A3
remain open.

D15–17 development tests exercised both W1 entries on the actual
ordinary Graph at 1, 8, 64 and 1024, with one matching kernel in each
call. SGLang Triton at W1 and vLLM Triton at W1 and W5 passed the
B=8,64 uniform and natural probes. SGLang triton-kernels failed to
compile at all four W5 probes and passed W1. These pilots are excluded
from formal qualification. Reproduction and verification commands
follow the [experiment guide](experiments/README.md).

The WP5 qualification gate ran `CUDA_VISIBLE_DEVICES=0 scripts/check.sh`
in the isolated query checkout. All 30 lit files, 36 CUDA tests and 381
pytest cases passed. The optional checkpoint case skipped. Pytest took
1342.26 seconds. Lint and formatting passed. The gate does not exercise
the benchmark and report code. The separate optimized offline self-test,
all five compressed projections, repeated shared-price checks, paired
smoke comparison and the real clock-trace fault injections passed.

## WP5 physical clocks and WP6 single-row implementation

The complete seven-case index of 91908a8 is in
[clocks](https://github.com/pengjh0111/Jacquard/blob/907f33465945d9297b14f2f1ef8c19896b0780de/reports/m5.3.1/results/clocks-91908a8.json.xz). The retained logs include
the two directions of each timing treatment, per-layer admission,
physical resource queries, trace hashes and reductions. Rebuild with
`clock_index.py` from the seven raw trace folders. The index allows
the perturbation calculation and checks the links across arms.
Only the retained [W1 trace](https://github.com/pengjh0111/Jacquard/tree/907f33465945d9297b14f2f1ef8c19896b0780de/reports/m5.3.1/results/timeline-91908a8) permits local
recomputation of the entire event sequence without a new capture.
The index cannot replace a mandatory raw trace for a gate.

F1 results in microseconds follow. Ordinary, light and detailed columns
are the pooled Graph medians. First routed math and tail are medians
over the separately traced single calls, with tail measured from the
last recorded math drain. Early counts use individual Down units whose
ready observation preceded the final band in their block.

| Key | Layers | Ordinary | Light | Detailed | First routed math | Tail | Early / Down |
|---|---:|---:|---:|---:|---:|---:|---:|
| W1 natural 1 | 3 | 131.86 | 131.71 | 147.64 | 54.75 | 24.67 | 0 / 768 |
| W1 natural 16 | 2 | 518.44 | 519.09 | 575.64 | 61.30 | 21.78 | 0 / 2800 |
| W1 natural 64 | 2 | 696.04 | 694.99 | 773.96 | 66.32 | 29.74 | 0 / 3984 |
| W4 natural 1024 | 2 | 6367.88 | 6365.34 | 6449.22 | 77.62 | 60.59 | 35 / 4608 |
| W4 hot:8 1024 | 2 | 5509.18 | 5507.29 | 5586.88 | 55.06 | 84.34 | 18 / 4608 |
| W5 natural 1024 | 2 | 2492.28 | 2486.93 | 2579.19 | 549.10 | 136.27 | 0 / 6144 |
| W3 hot:8 1024 | 2 | 1871.54 | 1872.56 | 1939.31 | 63.28 | 141.12 | 0 / 5504 |

The W5 first routed observation includes concurrent shared work.
Different calls and instrumentation levels preclude subtracting the
columns to obtain an uninstrumented component time. In particular the
W1 detailed observer adds roughly 12 percent at B=1. A shorter logical
predecessor set does not guarantee an earlier observed issue.

### A11 implementation and deviations

The old independent full-global GEMV and the old in-page vector probe
used different reduction orders. D18 introduces a new common body.
Each group of eight lanes reads eight aligned 16-byte BF16 chunks
of one 64-element panel. Each lane accumulates four output stripes.
Every warp contributes 16 output coordinates across each panel.
A three-step FP32 shuffle reduction per stripe and an exchange into
the original accumulator coordinates precede the existing final store.
The reduction tree differs from WGMMA. The tests compare the result
against an independent reference and require deterministic replays
within each method. The matrix and dot results need not be bit-identical.

The capability probe binds `single_row_impl` on the row8 S1 chain.
The verifier checks participation, handoff, geometry, symbol and phase
set. The phase bits are consumed by the generated Expert specialization.
Only a routed block with one live row, no pair and a bound projection
takes this implementation. Every other block retains its declared math.
The same Pipe supplies pages and retires them after the last shared
memory read. A warp barrier precedes the elected arrival. All four warps
participate. Dot execution has no outstanding WGMMA group. The ordinary
default compiles with a zero phase mask. A probe has no calibrated
service and must stay out of the automatic chooser and release ranking.

The first W4 development override forced width 8 for every count and
was rejected with a 32-bit phase price overflow at projection zero.
The actual experiment uses a single-row interval and a distinct packed
TokenM interval for larger counts, held constant across all masks.
The original rejection was retained. There is no retry with a different
policy in the driver. The first build also exposed an absent phase
constant in Region. That independent calibration wrapper explicitly
uses the original math. These corrections affect diagnostics only.

Development exercised internal W1, external W4 and internal W5 Graph
outputs and exact guard checks for single and double panels. The paired
collector uses both natural B=1 and a constructed two-token external
route with one repeated expert across tokens. Rotation is recomputed
from the actual weight traffic. The latter case tests mixed execution
in one kernel. The physical hit tag is correlated with the ticket,
projection, executor and full-page observation. Each mask must produce
the same work, placement, local issuance order, supply, device table
and schedule within the arm. Resource use may change and is recorded.
See [driver and verification](experiments/README.md). The tests and
diagnostic path do not establish automatic selection, G0 or G1.

The WP6 single-row code check ran `CUDA_VISIBLE_DEVICES=3 scripts/check.sh`
in an isolated build. All 31 lit, 37 CUDA and 381 Python tests passed.
The local checkpoint test skipped. Pytest took 1400.72 seconds. Lint
and formatting passed. The separate optimized evidence self-test, clock
index and W1 timeline fault checks passed. The developer ran
`compute-sanitizer --error-exitcode=99 --tool TOOL build/tests/lib/test_warp_dot`
with memcheck, racecheck, synccheck and initcheck. All returned zero.
This scope covers the direct arithmetic fixture only. Removing the
hit tag from an actual F1, F2 or F0 developer trace triggered the
single-row coverage diagnostic. Replacing it with a duplicate claim
triggered the repeated event diagnostic. Clean measurement is next.

## WP5 peer qualification, tuning and exclusions

The [native archive](https://github.com/pengjh0111/Jacquard/tree/907f33465945d9297b14f2f1ef8c19896b0780de/reports/m5.3.1/results/peers-b8cb45e) records clean b8cb45e
collection. Each method used its own process and a fresh output tree.
Run the qualification and tuning commands in the
[guide](experiments/README.md) with the actual native interpreters.
The checks cover two passes, two diagnostic replays, normal consecutive
replay and a changed X. These are admission cases at seed 919. There is
no performance ranking in this archive.

| Method | Accepted / expected | Interpretation |
|---|---:|---|
| JQ installed default | 40 / 40 | B=1,8,64,1024, both entries, all shapes. One matching function, grid, block and dynamic allocation per ordinary graph call |
| JQ R53 | 20 / 20 | B=8,64, both entries |
| SGLang Triton | 20 / 20 | Installed 0.5.5 |
| vLLM Triton | 20 / 20 | Installed 0.11.0 |
| SGLang triton-kernels | 16 / 20 | Four W5 graph failures |
| Torch grouped | 20 / 20 | Standalone graph checks |
| Torch eager | 0 / 20 | Graph capture errors, excluded |
| TensorRT-LLM Vanilla | 0 / 20 | Worker cleanup failed after capture failure |
| DeepGEMM | 0 / 20 | Harness metadata error before invocation. No operator judgement |

The initial FlashInfer and TensorRT-LLM CUTLASS sweeps stopped at
the first equal-input output digest mismatch. The incomplete runs are
excluded. D19 preserves all repeated outputs, reruns the element
checks before classifying changed fields, and restarts a failed
worker for the next independent input. An unreported mismatch or
an inconsistent exclusion record fails verification. No admission
threshold changed. A synthetic changed-digest test initially assigned
the same value as the fixture. Flipping a bit now reliably exercises
the mismatch diagnostic even with assertions disabled.

TensorRT-LLM 0.21.0 in the local environment calls its supplied
routing method in both Vanilla and CUTLASS. The harness now returns the
actual native apply result alongside the layer output and retains
no additional per-call tensor after use. It also reports capture
errors before allocator cleanup. No third-party source changed.
The DeepGEMM library belongs to sgl-kernel 0.3.16.post5 in the SGLang
environment. The loader records the wheel that owns the actual binary
and its digest. Earlier failures came from looking up an unrelated
distribution name. Development rechecks on the revised observer
admitted 20 DeepGEMM probes, 4 FlashInfer probes and 4 TensorRT-LLM
CUTLASS probes. Each of the latter two had 16 output repeatability
exclusions despite passing the elementwise test. These pilot counts
need a new clean run. TensorRT-LLM Vanilla continued to fail Graph
capture. Eager times cannot replace any missing rows.

### Explicit missing-key search

Each of the following searches used 864 configurations, 856 admissible
and eight resource exclusions. The archive contains every exclusion and
every accepted ten-event series. The independent checker re-enumerates
the ordered product, verifies the input shapes and digests across the
two frameworks, and checks the first minimum against both the recorded
choice and checked-in configuration. The four new entries per backend
leave all previous tuning keys unchanged. Seed 42 uses uniform routes
for tuning. The two searches ran on different UUIDs and provide no
paired comparison of backend performance.

| W1 batch | SGLang selected M,N,K,G,warps,stages | vLLM selected M,N,K,G,warps,stages |
|---:|---|---|
| 30 | 16,64,128,1,4,3 | 16,64,128,1,4,3 |
| 31 | 16,64,128,1,4,3 | 16,64,128,1,4,3 |
| 46 | 16,128,128,1,8,3 | 16,128,128,1,8,4 |
| 47 | 16,64,128,1,4,3 | 16,128,128,1,8,4 |

Next steps are fresh qualification of affected peers and the 71-key
mechanism suite with 26 separate captured external controls. G0 and G1
remain open. The installed competitors, policies and target specifications
have not been modified.

The WP5 peer audit gate ran `CUDA_VISIBLE_DEVICES=1 scripts/check.sh`
in a separate installation. All 31 lit, 37 CUDA and 381 Python tests
passed, with one optional local checkpoint skip. Pytest took 1383.02
seconds. Lint and formatting passed. Separate checks covered the bench
and report sources, the optimized offline self-test, the tuner and
all nine archived method domains. The four domains containing
exclusions returned nonzero with the expected exclusion diagnostic.

## WP6 • Single-row measurements at 26b0052

The clean reduction worktree used the driver loops in
[experiments/README.md](experiments/README.md#wp6-single-row-projection).
The [dense records](https://github.com/pengjh0111/Jacquard/tree/907f33465945d9297b14f2f1ef8c19896b0780de/reports/m5.3.1/results/dense-26b0052) cover all five workloads,
12 row counts, five implementations and nine forward/reverse contrasts.
The [whole-layer packets](https://github.com/pengjh0111/Jacquard/tree/d5522b0bbb42a5702d3c49e5dd475d547f2b8181/reports/m5.3.1/results/single-row-26b0052) retain the measured
execution identities and all ABBA samples. Both reductions passed with
Python optimization enabled. Removing one observed hit while retaining
its unit and mask fails with "physical single-row eligibility".
The four sanitizer modes on test_warp_dot reported zero errors and
racecheck reported zero hazards. This coverage applies to the standalone
CUDA fixture only. See [tool output](results/single-row-26b0052/sanitizer.txt).

### Dense one-row medians in microseconds

Each cell gives packed row8 followed by WarpDot. These are hot diagnostic
projections with independent checks. The L3 probe has a dense H boundary.
It cannot establish cost at a routed split or cross-CTA band publication.

| Shape | L0 Up | L0 Down | L1 Up | L1 Down | L2 prime Up | L2 prime Down | L3 |
|---|---|---|---|---|---|---|---|
| W1 | 16.58/16.83 | 8.75/8.85 | 16.61/16.88 | 8.73/8.88 | 56.48/57.08 | 24.45/24.86 | 24.97/25.27 |
| W2 | 28.75/29.31 | 12.81/13.12 | 28.68/29.26 | 12.78/13.35 | 105.21/107.14 | 40.78/41.86 | 44.03/45.57 |
| W3 | 16.56/16.82 | 10.80/10.21 | 16.56/16.78 | 10.81/10.26 | 56.40/57.00 | 29.74/30.69 | 26.13/26.62 |
| W4 | 82.22/82.71 | 101.61/105.97 | 125.38/127.85 | 101.66/105.94 | 125.47/127.94 | 373.35/389.41 | 226.95/234.45 |
| W5 | 16.64/16.78 | 12.06/12.32 | 16.59/16.78 | 12.08/12.33 | 56.48/57.07 | 37.87/38.98 | 28.26/28.60 |

Across 2,700 contrasts, 10/1/1/4/3 exceeded the directional drift band
by workload respectively. None in the one-row table did. These shape
scans retain the two directions without a drift retry. They are exploratory.
The W3 Down advantage at L0 and L1 disappears at L2. All five L3 medians
increase. No additive breakdown follows from different grids or added work.
The dot function has LDS.128, FFMA and shuffle instructions without HGMMA.
Each other function has matrix instructions. For W1 at two and 38 rows,
the token-axis matrix path requests 147456 and 2801664 activation bytes
and issues a nominal 603979776 matrix FLOP at each size. Row8 requests
294912 and 5603328 bytes and schedules 75497472 and 377487360 matrix FLOP.
Dot has those same logical activation requests, 9437184 and 179306496
scalar FP32 FMA, zero matrix FLOP and 18874368 and 358612992 requested
weight bytes. All are shape accounting before cache effects. The dense
dot grid repeats the weight traversal for each row.

### Whole-layer withdrawal

Natural is internal B=1. Mixed is external B=2 with one common expert
and both singleton and multirow work. Each sequence follows masks
0/1/2/3 for the row8 control, Up only, Down only and both. Other routed
counts use packed TokenM throughout. Times are uninstrumented microseconds
per graph call. Hits are observed Up/Down executions across independent
layers in the detailed both-phase case. The last column is the largest
normalized error across all four masks and all replayed outputs.

| Input | Arm | Median µs | Registers | Hits | Error |
|---|---|---|---|---|---|
| W1-mixed | F1 | 228.57/233.81/232.01/231.44 | 247/244/244/244 | 1344/1792 | 0.28818 |
| W1-mixed | F0 | 191.33/194.31/190.04/192.22 | 247/244/244/244 | 1344/1792 | 0.28818 |
| W1-mixed | F2 | 257.82/259.50/258.10/262.82 | 249/245/245/245 | 1344/1792 | 0.28818 |
| W1-natural | F1 | 158.27/159.34/156.06/155.69 | 255/243/243/243 | 1152/1536 | 0.32680 |
| W1-natural | F0 | 123.66/126.10/124.00/123.09 | 247/243/243/243 | 1152/1536 | 0.32680 |
| W1-natural | F2 | 174.91/177.16/177.96/177.79 | 255/255/255/255 | 1152/1536 | 0.32680 |
| W4-mixed | F1 | 595.97/607.91/602.44/617.25 | 168/168/168/168 | 3584/512 | 0.28653 |
| W4-mixed | F0 | 556.98/578.31/568.55/588.98 | 168/168/168/168 | 3584/512 | 0.28653 |
| W4-mixed | F2 | 619.10/633.93/630.36/642.02 | 168/168/168/168 | 3584/512 | 0.28653 |
| W4-natural | F1 | 564.66/592.78/574.51/604.89 | 168/168/168/168 | 3584/512 | 0.31056 |
| W4-natural | F0 | 542.92/564.72/556.47/576.62 | 168/168/168/168 | 3584/512 | 0.31056 |
| W4-natural | F2 | 574.29/587.06/584.94/597.54 | 168/168/168/168 | 3584/512 | 0.31056 |
| W5-mixed | F1 | 271.51/283.37/277.22/278.80 | 247/244/244/244 | 1760/1280 | 0.33223 |
| W5-mixed | F0 | 227.56/233.09/230.98/234.64 | 247/244/244/244 | 1760/1280 | 0.33223 |
| W5-mixed | F2 | 310.18/316.54/315.51/314.80 | 249/245/245/245 | 1760/1280 | 0.33223 |
| W5-natural | F1 | 211.86/212.44/209.72/210.43 | 255/255/255/255 | 1056/768 | 0.37736 |
| W5-natural | F0 | 171.82/175.05/174.79/174.74 | 255/255/255/255 | 1056/768 | 0.37736 |
| W5-natural | F2 | 240.92/243.28/242.90/241.27 | 255/255/255/255 | 1056/768 | 0.37736 |

None of the 72 final full-layer medians had over 3% directional drift.
All plans matched the frozen price table, routed work, initial placement,
local ticket order and input identities. The uninstrumented graphs had
one kernel per call. The W1 natural F1 reduction of 2.58 µs coincides
with 12 fewer registers. W4 natural F1 increases by 40.23 µs at equal
register count, and withdrawing Up removes most of that increase. All
three W4 mixed arms also slow down. There is no broad advantage against
row8 to promote. The ordinary N comparison, cold independent projections,
measured calibration and automatic L5 selection remain open. No result
here estimates the old standalone GEMV gain or the impact of changing
the automatic baseline. Regenerate the full raw timelines to study time
ordering beyond the retained packet projection.

## WP5 • Paired mechanisms at 5840d71

[Graph records and original CSV](https://github.com/pengjh0111/Jacquard/tree/907f33465945d9297b14f2f1ef8c19896b0780de/reports/m5.3.1/results/mechanisms-5840d71) came from
five workload shards at seed 919. Each used a clean native R53, the
A2 installation and the installed SGLang Triton interpreter. The worker
held one workload per process. Each key stayed on a single UUID. W1
used 701b606f, W2 used 344fa712, W3 and W4 used 5b5e235a sequentially
and W5 used 73c1a37e. Between-model differences include this hardware
assignment. There were 148 independent layer instances across the 71
regular keys. A separate 26 single-layer external controls retained the
first internal replay's X, IDs, scores and weights. All 97 SGLang rows
used an exact tuned configuration. All required replay indices,
descriptor bindings and graph events passed the paired reader.

Each metric divides per-call medians within one key and then takes a
geometric mean. F1a is measured with F0 and F1b with F2. The interval
resamples paired keys 10,000 times within the specified population.
Rows from a given graph are never independent replications. The table
shows means for the first attempt, the prescribed final attempt, the
58 keys with no final directional drift anywhere, and the metric-specific
subset excluding drift of either method. The interval is for the final
attempt on the 71-key empirical population.

| Metric | First | Last | No drift | Pair clean (n) | Key bootstrap 95% |
|---|---:|---:|---:|---:|---|
| F0/SGLang | 2.08571 | 2.09192 | 2.10940 | 2.10184 (60) | 1.95204–2.24723 |
| F1a/F0 | 1.11790 | 1.11866 | 1.10554 | 1.11891 (69) | 1.10361–1.13434 |
| F2/F1b | 1.05554 | 1.05537 | 1.04911 | 1.05569 (70) | 1.04781–1.06305 |
| F1b/F1a | 0.99793 | 0.99806 | 0.99726 | 0.99789 (69) | 0.99344–1.00086 |
| R53/N | 0.99815 | 0.99751 | 0.99618 | 0.99751 (71) | 0.99149–1.00378 |
| N/SGLang | 2.32917 | 2.33589 | 2.32694 | 2.30684 (61) | 2.17780–2.50815 |

| Stratum | F0/SGLang | F1a/F0 | F2/F1b | F1b/F1a | R53/N |
|---|---:|---:|---:|---:|---:|
| W1 | 2.1260 | 1.1360 | 1.0629 | 0.9950 | 0.9883 |
| W2 | 1.8411 | 1.0580 | 1.0309 | 0.9993 | 0.9951 |
| W3 | 2.4891 | 1.1501 | 1.0610 | 0.9995 | 0.9866 |
| W4 | 1.8330 | 1.0471 | 1.0216 | 1.0001 | 1.0020 |
| W5 | 2.0961 | 1.1242 | 1.0596 | 1.0006 | 1.0110 |
| B=1–4 | 2.0102 | 1.1751 | 1.0897 | 0.9995 | 0.9958 |
| B=16–256 | 1.7598 | 1.1031 | 1.0481 | 0.9966 | 1.0025 |
| B=1024 | 3.4313 | 1.0724 | 1.0211 | 0.9996 | 0.9878 |
| External bridges only | 1.8913 | 1.1210 | 1.0531 | 1.0011 | 0.9949 |

The 71 keys have no B=8 point. Matching registered resource budgets
and physical allocations leave 60 construction pairs (1.11854), 29
selection pairs (1.04615) and 18 keys with both (F0/SGLang 1.99434).
The matching fields include registers, stack and spills from the entry
resources, static and dynamic shared memory, local memory, resident
blocks and barriers. Code size and instruction sequences still differ.
The plans match their normalized units, assignment, supply and outputs
on all rotations. Local ticket order is unknown in this collection.
The geometric means therefore describe paired executor effects.
Descriptor reads, bootstrap, queue, code layout and overlapping work
cannot be assigned separate absolute times from these ratios.

Nine regular seed-919 keys had N above 1.03 times R53. These are W1
uniform at 256 and 1024, zipf at 1024 and hot at 256 and 1024, W3 hot
at 1024, W5 natural at 256 and uniform at 256 and 1024. W1 hot at 256
was worst with R53/N 0.91416. They remain investigation targets,
separate from the 52 historical R52 comparisons at seed 7301. Two
bridge regressions are also recorded. This study omits the strongest
legal specialized arm and cannot certify strict G0 or a release.

The [clean peer rechecks](https://github.com/pengjh0111/Jacquard/tree/c269e11cea11b5254473531e53e5694fe954c48d/reports/m5.3.1/results/peers-5840d71) reproduce all four
pilot admission counts. DeepGEMM passed 20/20. Both FlashInfer and
TensorRT-LLM CUTLASS passed 4/20 and differed on 16 equal-input
replays each. TensorRT-LLM Vanilla failed native Graph capture on
20/20. The excluded domains deliberately return nonzero. These
results do not by themselves establish a fastest eligible peer.

Reproduction uses the mechanism and qualification commands in
[the driver notes](experiments/README.md#paired-mechanism-archive).
Next steps are the common-budget intervention and physical handoff
measurements, followed by individual tail interventions.

The WP5–6 archive gate ran `CUDA_VISIBLE_DEVICES=0 scripts/check.sh`
in a separate installation with a fresh build directory. All 31 lit,
37 CUDA and 381 Python tests passed. The optional local checkpoint
test skipped. Pytest took 1408.01 seconds. Lint and formatting passed.
The report drivers passed separate lint and formatting. Optimized
verification passed --self-test, --paired mechanisms with the original
summary, all six --single-row and all five --projections --dot inputs.
The peer exclusions returned code 2 with "excluded admission points".

## WP7 • Direct retry control

At 91908a8 the direct dependency check repeated the search for an expert,
the split geometry, tile coordinates and owner-local cost even after an
unsuccessful check of the same head. The pre-intervention counts below
use the raw clocks regenerated by timeline/run.sh and analyzed with
retries.check.inspect. Each CTA has one control item. The decoder pairs
tag 54 with 55 or 56 in one warp, sorts the resulting intervals by CTA
and device globaltimer within one invocation, and requires exactly one
tag 59 per selected head after its final successful check. Every repeat
in this sample followed a failed readiness check. A different physical
warp can take control between attempts.

| Key | Attempts | Repeated | Repeats after control moved |
|---|---:|---:|---:|
| W1 natural 1 | 2270 | 926 | 155 |
| W1 natural 16 | 5661 | 761 | 418 |
| W1 natural 64 | 5920 | 940 | 371 |
| W4 natural 1024 | 15760 | 5768 | 2574 |
| W4 hot 1024 | 14152 | 4160 | 1675 |
| W5 natural 1024 | 11668 | 20 | 12 |
| W3 hot 1024 | 7499 | 1995 | 1438 |

**Prediction.** Retaining geometry should reduce retry cost where a
large number of requests block. A faster loop can retry more often,
and any added branch can cost more on a workload with few retries.
W5 is the low-opportunity control. Count ratios alone do not predict
layer time. The timing observer perturbs the retry rate.

**Ownership and invalidation.** A Direct range is disjoint, ordered
and never receives a migrated lease. Reset initializes the current ID
outside the legal domain. During opening, the block lock serializes
allocation and a CTA rendezvous precedes control publication. After
opening, the unique control item transfers cursor ownership via the
queue lock. A failed dependency or page grant leaves the head pending.
The first successful grant advances the range before any subsequent
locate can edit this descriptor. No issued ID can return in this
invocation. The probe rechecks every acquire and request, including
after a failed allocation. Queue retains the original lookup. This
test grants no new credit, changes no capability and adds no launch
to the measured call.

**Validation.** test_dispatch holds every page, delays one required H
arrival, checks two blocked attempts, publishes the missing arrival,
checks an allocation failure and releases the unused window. The fourth
attempt must issue the same head exactly once. The independent decoder
rejects mismatched tickets, missing tag 119, overlapping ownership and
an issue timestamp before its successful check. The two-arm graph
driver records all layers in normal and instrumented images, verifies
ticket order, operands, output digests, resource manifests and replay
errors, then measures normal ABBA, with one retry of the pair for drift.

**Sanitizer deviation.** In development, the focused retry kernel passed
racecheck. The full test_dispatch executable passed memcheck, initcheck
and synccheck but failed racecheck. The line-info baseline at 5840d71
also reported hazards including ready.cuh push/take and dispatch.cuh
retire/expand. The isolated transfer.cu probe uses only shared-memory
release/acquire for a cross-warp handoff. Compute Sanitizer 2025.1
reported a conflict between the atomic store and load even with the
expected payload. This limits attribution of the warnings. It does
not dispose of every hazard or establish the safety of unrelated
frames. The full racecheck result stays open and no sanitizer result
is used to promote the optimization. The first filter invocation used
an unsupported spelling and failed before launch. The corrected filter
is documented below. The measured implementation remains unchanged
unless a diagnostic image explicitly requests retention.

The WP7 retry gate used `CUDA_VISIBLE_DEVICES=1 scripts/check.sh`
in a separate installation. All 31 lit, 37 CUDA and 381 Python
tests passed with one optional local checkpoint skip. Pytest took
1308.70 seconds. Lint and formatting passed. The archive and
retry readers also passed the merged optimized self-test. The
extra racecheck failures above are outside scripts/check.sh.
Formal withdrawal runs on the resulting clean code are still required.

## WP5 • Same-code six-point repeat and clocks

The [six keys](https://github.com/pengjh0111/Jacquard/tree/c269e11cea11b5254473531e53e5694fe954c48d/reports/m5.3.1/results/smoke-5840d71) and
[seven timeline records](https://github.com/pengjh0111/Jacquard/blob/c269e11cea11b5254473531e53e5694fe954c48d/reports/m5.3.1/results/clocks-5840d71.json.xz) use 5840d71
with the same commands as the earlier samples. Times use two passes
through each rotation per Graph replay. On six keys F0/SGLang is
2.44320 (2.48931 on five after excluding W1 natural B=1 with peer
drift). N/SGLang is 2.66364 and R53/N is 0.99251. F1a/F0, F2/F1b and
F1b/F1a are 1.09029, 1.03250 and 1.00039. The diagnostic register cap
gives 1.08986, 1.03280 and 1.00002. The resource match for construction
holds under the ceiling on all three W1 keys, under either build on both
W4 keys, and without the ceiling on W5. Selection has a match without
the ceiling at every key. The intervention does not isolate instruction
layout or match every phase simultaneously in one binary.

The following F1 medians are diagnostic microseconds. The first three
columns are whole calls under three observation levels. The last three
are per-invocation physical marks relative to entry, or relative to the
last MMA for the tail. Medians across rotations and across Graph events
have different populations. Do not subtract them.

| Key | Ordinary | Light | Detailed | First routed MMA | Last MMA | Tail |
|---|---:|---:|---:|---:|---:|---:|
| W1 natural 1 | 133.09 | 133.27 | 147.19 | 55.9 | 126.8 | 24.0 |
| W1 natural 16 | 517.08 | 518.59 | 584.06 | 62.2 | 571.6 | 22.1 |
| W1 natural 64 | 700.42 | 701.44 | 786.23 | 66.0 | 750.9 | 32.0 |
| W4 natural 1024 | 6373.90 | 6375.68 | 6455.01 | 76.8 | 6434.4 | 82.1 |
| W4 hot 1024 | 5513.57 | 5512.60 | 5595.50 | 54.9 | 5526.3 | 83.4 |
| W5 natural 1024 | 2495.20 | 2493.47 | 2575.38 | 544.9 | 2432.4 | 111.9 |
| W3 hot 1024 | 1878.93 | 1884.22 | 1943.24 | 63.0 | 1718.0 | 154.1 |

Only the W4 F1 observations contained early Down consumption relative
to the last band of the block, 51/4608 natural and 29/4608 hot. W5
has shared opening work, so the late first routed mark cannot be
classified as idle. Full clocks are regenerated by the driver. The
compact record retains all ordinary and observed time series, trace
digests, physical resources and the reductions checked at collection.
The coverage applies to these seven keys only.

## WP7 • Direct withdrawal at d6f8beb

The [two independent sessions](https://github.com/pengjh0111/Jacquard/tree/907f33465945d9297b14f2f1ef8c19896b0780de/reports/m5.3.1/results/retries-d6f8beb) ran the same
seven keys with fresh processes, images and inputs at seed 919. W1 and
W3 used GPU 701b606f, W4 and W5 used 5b5e235a. The second session
reversed the per-device key order. Each cell gives the original and
retained-head medians in µs per call. Retry counts are from separate
instrumented calls. Every observed repeated attempt in the retained arm
carried the physical reuse witness. None in the original arm did.
All observed retries followed a readiness miss. The independent
allocation failure is exercised in the CUDA test.

| Key | Session A | Session B | A retries | B retries | Registers both |
|---|---:|---:|---:|---:|---:|
| W1 natural 1 | 131.40/129.50 | 131.54/129.38 | 930/1571 | 839/1507 | 255 |
| W1 natural 16 | 516.68/516.40 | 516.34/517.65 | 767/944 | 718/963 | 255 |
| W1 natural 64 | 701.06/693.33 | 695.76/704.41 | 948/1257 | 945/1296 | 255 |
| W4 natural 1024 | 6361.06/6358.36 | 6360.18/6355.10 | 5817/8169 | 5776/7961 | 168 |
| W4 hot 1024 | 5509.42/5520.55 | 5511.29/5522.33 | 4164/5747 | 4182/5845 | 168 |
| W5 natural 1024 | 2489.52/2423.68 | 2487.58/2421.96 | 40/72 | 17/29 | 255 |
| W3 hot 1024 | 1886.41/1854.08 | 1884.06/1858.62 | 1616/2127 | 1656/2666 | 247 |

All final forward and reverse medians were within the directional band.
W1 B=16 and B=64 changed direction between sessions. W4 natural moved
less than 0.1% despite the most observed retries. W5 moved about 2.6%
with very few retries. This contradicts a simple retry-volume explanation.
The control also changes first-attempt code layout. The probe stays
diagnostic pending independent isolation, wider coverage and progress
validation. No production speedup is claimed.

[Clean safety rerun](https://github.com/pengjh0111/Jacquard/blob/907f33465945d9297b14f2f1ef8c19896b0780de/reports/m5.3.1/results/retries-d6f8beb/safety.json) records
commands, outputs and exits. Memcheck, synccheck and initcheck passed.
The isolated retry passed racecheck. The complete dispatch fixture
returned 1 with 456 reported errors. The atomic transfer probe returned
1 with one hazard in the atomic operations. The clean rerun supersedes
a failed log collection that assumed sanitizer messages always used
stderr. This is an unresolved validation failure.

## WP7 • Historical controls and action evidence

The new historical selector reopens A1 raw release rows, verifies the
seed, actual code, complete key domain and finite positive times, and
derives the 52 keys from the last medians. Their union with the 80
tail keys contains 92 points. The priority set is W3 hot 1024,
W2 hot 1024 and W3 zipf 128. R52, R53 and N each use their own native
interpreter, package and cache. Each native version decodes its own
plan. The archive reader checks the common device fields and version
without adding an old schema to the compiler.

The initial development contrasts separately compiled the Queue
controls. Equal CUDA source yielded distinct cubin hashes. The
reader rejected those comparisons. The first runtime-only attempt
also failed because the resource reader required the original ptxas
log. [Development exclusions](results/development/queue-intervention.json)
retain the differing artifacts and the failure. Copying the immutable
resource log with the code fixes the observation. Only a resolved
runtime table changes under migration, borrowing, scanning or mode.
The protected-reserve withdrawal deliberately uses a different image.
It retains the reserve and changes its eligibility only. Loan observations
are separated from all ranked timings. The driver rejects a second
control owner in the same loan, a feed or chain claim, a mismatched
ticket or a missing return. Clean priority, action and full two-session
historical runs remain required. Their new driver and archive commands
are in [the experiment notes](experiments/README.md#historical-and-action-controls).

The WP7 intervention gate ran in an isolated native checkout with
`CUDA_VISIBLE_DEVICES=1 scripts/check.sh`. It passed 31 lit, 37 CUDA,
381 Python tests (1313.44 s), one optional skip, lint and format.
The final observer log copy and archive checks additionally passed
`bash reports/m5.3.1/experiments/verify.sh --self-test`, Ruff lint and
format across bench/compare and the experiment drivers. The dirty W2
priority pilot exercised all three contrasts and was excluded from timing.

### WP7 • Three priority comparisons at 8bd2a8d

[Raw events, plans and summaries](results/priority-8bd2a8d) come from
`bash reports/m5.3.1/experiments/run.sh --suite priority --seed 7301 --workload "$w" --out "$LAB/priority/shard-$w"`.
W3 ran on 73c1a37e and W2 on 5b5e235a. The independent pack and
`verify.sh --study priority --seed 7301` checked three native
interpreters and packages, every layer, all three groups and all 21
method observations. No direction exceeded the drift threshold. Values
are last-attempt µs per call. The two Queue observations are independent.

| Key | R52 | R53 | N | F1 | F2 | Q off | Q migrate | Migration records |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W3 hot 1024 | 1646.3 | 2069.4 | 2097.3 | 2108.7 | 2139.6 | 2138.0 | 1753.0 | 148 |
| W2 hot 1024 | 3929.4 | 4865.4 | 4870.9 | 4861.2 | 5028.8 | 5027.7 | 4086.4 | 319 |
| W3 zipf 128 | 725.9 | 927.3 | 980.1 | 973.2 | 999.9 | 1000.0 | 755.4 | 38 |

All three historical directions recur in the first session. W3 zipf
also crosses the new regression threshold. Queue selection alone costs
time in these pairs. Enabling migration in the same Queue cubin reduces
the median by 18.0%, 18.7% and 24.5% respectively. Every pair retains
the domain, initial owners, feed and costs and changes one device word.
The action counts come from separate observations. These are CTA lease
movements. This comparison cannot explain the entire R52 difference
or establish a warp benefit. A second native session, independent
action groups, negative controls and the remaining keys are open.

## WP8 • Synthetic service investigation

A development run used a clean d6f8beb wheel and the unmodified local
vLLM 0.11.0 installation. It reproduced the third decision after tokens
125, 9, 0. Observing only a forced prefill missed Graph replay. The
diagnostic now captures actual selected IDs, probabilities, expert
inputs, expert results and raw vocabulary scores in a worker process.
It observes both a fixed prefill and the fourth decision after ordinary
decode. The original profiling and fixed-prefix runs have no extra
copies. A diagnostic call records a device count and whether the writes
were captured. The first attempt to read prior observations lacked the
decode discriminator. The replacement run regenerated the prefill.
Only the drivers and controls are accepted at this step. A clean run
of the committed driver remains required. No local real checkpoint
was used. The synthetic experiment makes no serving throughput claim.

The service investigation and the three priority archives use the
8bd2a8d production sources. An isolated build with
`CUDA_VISIBLE_DEVICES=1 scripts/check.sh` passed 31 lit, 37 CUDA and
381 Python tests in 1391.22 s of pytest, with one optional skip.
Lint and formatting passed. The report-only additions separately passed
`python -O reports/m5.3.1/experiments/verify.py --self-test`, the
priority checks, service reader on the diagnostic pilot and Ruff.

### WP8 • Installed service result at 98688a8

The [synthetic replay](results/service-98688a8.json.xz) was generated by
`CUDA_VISIBLE_DEVICES=0 OUT=/dev/shm/a2-98688a8/service bash reports/m5.3.1/experiments/service/run.sh`
on 73c1a37e. Recheck with
`python -O reports/m5.3.1/experiments/verify.py --service "$(git rev-parse 98688a8)" --results reports/m5.3.1/results/service-98688a8.json.xz`.
The wheel-only overlay ran four ordinary batches (1, 3, 2, 1).
Plugin eager and its read-only subprocess agreed. The uninstrumented
generation regions contained 48 Jacquard expert calls, 44 carrying Graph
node IDs, and no native fused expert kernel. Native generation contained
96 fused projection calls and no Jacquard call.

After 125, 9, 0 in request three, the independent plugin replay chose
110 and continued with 65, 238. Native chose 238 and continued with
125, 238. The four-step diagnostic verified the same prefix for all
three requests. Both Graph decode paths showed four physical rows for
three live requests, four method calls per layer and a capture marker
on the fourth. The 36-row forced prefill had no capture marker. Its
scores at the disputed position agree with the decode decision.

| Observed decoder | Score 110 | Score 238 | Top token | Layer 0 IDs | Layer 1 IDs |
|---|---:|---:|---:|---|---|
| Native Graph | 2.328125 | 2.34375 | 238 | 3, 5 | 4, 3 |
| Plugin Graph | 2.34375 | 2.34375 | 110 | 3, 5 | 4, 3 |
| Native eager | 2.328125 | 2.34375 | 238 | 3, 5 | 3, 4 |
| Plugin eager | 2.328125 | 2.34375 | 238 | 3, 5 | 4, 3 |

The earliest observed divergence was the first expert output. In
Graph decode the inputs, all router logits, IDs and weights were
identical at layer zero. In the last request 1262 output elements
differed, maximum 0.00390625. Layer one received different activations
(maximum 0.015625 for that request) and different router logits, but
the same selected IDs and probabilities on that row. Its expert
outputs differed by up to 0.005859375 there. The plugin top log
probabilities tied at −3.6343281269. Native separated them by 0.015625.
This isolates a changed decision under a score tie. It does not locate
the individual instruction responsible for rounding.

Across eight diagnostic processes, 16 layer outputs and 312 live
token-layer observations, every observed selection and probability
passed the independent router bounds. Reconstructing each layer
from its original logical checkpoint, actual X and observed route
gave no nonfinite or outside elements. The largest normalized error
was 0.457899, the largest absolute error 0.00439453125. No deployment
selection changed. A real checkpoint remains untested.

### WP7 • Two-frame order and storage

The CUDA dispatch fixture adds depth 2 and 3 under Direct and Queue.
Two blocks separate the release orders. An earlier frame can free
its run while its sum remains outstanding. The next request takes
back the low run, cancels a shorter allocation, and reuses the full
run without consuming the old numerical ticket. In the reverse order,
the finished successor stays behind the head, including when a feeder
still owns the head. Page barrier phase cycling and partial pages
remain in test_page_pool. Targeted ctest passed both executables.
The initial sanitizer filter used unsupported regex syntax. With
`--kernel-name kns=retirement`, memcheck, synccheck, initcheck and
racecheck passed in the isolated development build. This narrow
test cannot clear the full dispatch racecheck failure.

The [marker analysis](https://github.com/pengjh0111/Jacquard/blob/c269e11cea11b5254473531e53e5694fe954c48d/reports/m5.3.1/results/rotation-5840d71.json.xz) reopens all
45 physical traces of the seven-key [clock study](https://github.com/pengjh0111/Jacquard/blob/c269e11cea11b5254473531e53e5694fe954c48d/reports/m5.3.1/results/clocks-5840d71.json.xz).
Verification binds input identities, trace digests, schedule geometry,
the frame denominator and one extremal example per layer where present.
Recompute all counts with the original NPZ files using rotation/run.sh.
A frame is live from tag 53 to 87. Its final observed work marker is
the later of tags 73 and 92 when a feed exists. Both precede the
corresponding release stores. A reversed pair has a later ticket whose
last work marker precedes the earlier ticket's last marker during an
overlap. Skew uses the union within one invocation. Neither marker
proves the exact instant of completion or the duration of a stall.

| Arm | Frames | Adjacent live pairs | Low run reacquired | Reversed pairs | Largest single skew ns | Largest within-call union ns |
|---|---:|---:|---:|---:|---:|---:|
| F0 | 83104 | 73225 | 32657 | 636 | 11040 | 54368 |
| F1 | 83104 | 73795 | 33185 | 571 | 9728 | 32896 |
| F2 | 83104 | 74007 | 33342 | 556 | 9344 | 34976 |

All observed releases were ordered. The two W4 keys had no reversal
in F1. The markers bound the interpretation of the reservation
experiment. They do not authorize general out-of-order retirement.

The first two complete eight-group action records contained 39,244,468
and 44,681,532 JSON bytes. Full lossless column separation and event
reconstruction reproduced both sources byte for byte. Even this layout
cost 109424 and 117896 compressed bytes for two keys. D25 stores the
complete loan protocol and the digest and count of unrelated dispatches
separately. This limits independent analysis of standalone work outside
the loan protocol. All timing observations remain lossless. The decoder
rejected an altered denominator sample, an inexact binary32 conversion
and a missing physical column. The priority summary remained byte
identical before and after packing. Repacking earlier A2 diagnostic
families with shared dictionaries preserved every uncompressed payload.
The first shared replay used a leaf where the CLI expected a root and
correctly rejected the absent population. Calling shared() on each
actual leaf verified all 24 points in each of the three sessions.
The optimized self-test still removes a typed trace and substitutes
stale C2 prices in temporary copies. The A1 report was untouched.

The WP7 rotation commit passed `CUDA_VISIBLE_DEVICES=2 scripts/check.sh`
in an isolated build with 31 lit passes, 37 CUDA passes, 381 pytest
passes and one optional skip in 1345.31 s of pytest. Lint and both
formatters passed. The completed experiment scripts separately passed
`ruff check reports/m5.3.1/experiments bench/compare`,
`ruff format --check reports/m5.3.1/experiments bench/compare`,
`python -O reports/m5.3.1/experiments/verify.py --self-test` and
`git diff --cached --check`. Final clean-tree checks are still required.

## WP2 • Physical H row stride

The initial two-sided edit of the 256-column fixture to offset 64
and stride 320 failed at tileview.contract even though the storage
is private to the lowered layer. D27 makes this one storage shape
explicit. The producer, the descriptor and the allocation consume
the same pitch. K and the two equal page intervals remain logical.
Unaligned, short, one-sided and oversized pitches are rejected.
The shared matrix still has its own dense layout.

`CUDA_VISIBLE_DEVICES=0 OUT=/dev/shm/a2-pitch-dev bash reports/m5.3.1/experiments/typed/run.sh`
completed all 24 development diagnostics. This working tree cannot
supply a release observation. Each check reads the actual grouped
slots, compares every active hidden row to its independent projection,
checks the padding and final output, and contrasts against an incorrect
base. Only the pitch changes from shifted to padded. Offline comparison
also joins the full hidden-row digest and probability on (t,j,e),
independently of the grouping order. General segmented descriptors,
arbitrary user strides and last-reader proof remain open.

The WP2 pitch commit passed `CUDA_VISIBLE_DEVICES=0 scripts/check.sh`
with 31 lit tests, 37 CUDA tests, 381 pytest passes and one optional
skip. Pytest took 1284.56 s. Lint, formatting, `git diff --check` and
the optimized evidence self-test passed. The typed archive writer
rejected the development run as dirty before publishing a destination.
The next clean suffix replay must include the additional WP3 layout
checks. The earlier 18-trace archive remains a separate observation.

## WP3 • Late changes to worker lines and execplan storage

Thirteen additional interventions used the compiler before D28.
All reached EmitCuda with exit zero. No malformed cubin was launched.
On the W1 external entry a smaller launch grid was ignored in favor
of schedule values. A changed interval, target architecture or shortened
event or workspace region could reach the manifest or generated code.
A shortened shared-memory page region and the unimplemented static
placement request were also accepted. A generic overlap check could
not establish the required region extents.

The W5 internal controls deleted a static placement, changed its worker
count, added an unimplemented predecessor, changed a grouped stride or
band count, or deleted routed Down. Deleting Down in an explicitly cut
fixture already failed because read_parts was nonzero. The normal
unspecified-cut entry accepted deletion. The new tests use that default
for the line-closure check. They are separate from the 43 A1 probes.

| Typed edits | Required rejection |
|---|---|
| launch_grid, wrong_interval, wrong_target, static_policy | Kernel::verify checks grid, logical range, target and supported static placement |
| signal_extent, group_extent, panel_extent | Kernel::verify compares complete events, workspace and smem with deriveStorage |
| absent_down, missing_static, static_count | bindLines requires one Up and Down per present projection domain, each static line placed once over the scheduled workers |
| late_stride, late_bands, extra_edge | bindLines checks record stride, routed band indexing and the exact representable predecessor set |

The first rebuild used bool as part of an LLVM dense-map key. The
toolchain rejected its unsigned conversion. The corrected key uses
unsigned. A replay of old snapshots without the new trace field
failed on that missing field and was discarded. Rebuilding stages
08–10 from ten stage-07 inputs and running all four suffixes locally
passed, including 29 original IR edits and all 13 new semantic
rejections. This was a host development check. The remaining 14
historical schedule and pricing probes require the new installed run.
No launch policy or measured price changed. The required new replay
is `OUT="$LAB/contracts" bash reports/m5.3.1/experiments/contracts/run.sh`.

The WP3 layout commit passed `CUDA_VISIBLE_DEVICES=0 scripts/check.sh`
in an isolated build. All 32 lit and 37 CUDA cases passed. Pytest
took 1349.23 s with 381 passes and one optional local checkpoint skip.
Lint, formatting, optimized self-test and staged diff checks passed.
Final progress stress, clean graph admission and all performance gates
remain open.

## WP7 • Independent action measurements, seed 919

The [20-key archive](https://github.com/pengjh0111/Jacquard/tree/d5522b0bbb42a5702d3c49e5dd475d547f2b8181/reports/m5.3.1/results/actions-919-8bd2a8d) uses the clean
8bd2a8d installation with one UUID per model. Each key is B=1024.
The workload order on devices 0 through 3 was W3, W1, W5 and W2/W4.
The driver ran `bash reports/m5.3.1/experiments/run.sh --suite actions --seed 919 --workload "$W" --out "$LAB/actions-919/shard-$W"`.
The [reader commands](experiments/README.md#repeated-native-comparisons-and-isolated-interventions)
recompute paired summaries. Ratios above one favor the second method.
Intervals resample keys within workload, retaining each pair. They
describe this key set, which contains repeated W4 input content.
The 50 observations in a direction are timed graph replays.

| First / second | Geometric mean | Paired 95% interval | Clean pairs | Second faster / slower beyond 3% |
|---|---:|---|---:|---:|
| Direct / Queue | 0.9783 | 0.9728–0.9833 | 20 | 0 / 9 |
| Queue / migration | 1.0736 | 1.0572–1.0901 | 20 | 14 / 0 |
| Queue / borrow | 1.0022 | 0.9945–1.0103 | 20 | 2 / 1 |
| Queue / scan two | 1.0017 | 0.9962–1.0087 | 20 | 2 / 0 |
| Queue / auto modes | 1.0000 | 0.9986–1.0013 | 19 | 0 / 0 |
| Protected / rotation, Direct | 0.9752 | 0.9638–0.9865 | 20 | 5 / 13 |
| Protected / rotation, Queue | 0.9758 | 0.9591–0.9922 | 20 | 5 / 11 |
| Direct / joint | 1.0526 | 1.0361–1.0694 | 19 | 14 / 3 |

The table uses the last attempt even when drift remains. With drift
excluded the mode and joint ratios are 0.9995 and 1.0599. Mode
diagnostics observed zero switches. The table therefore cannot
measure the benefit or cost of a register transition.

| Model | Queue / migration | Changed executor | Queue / borrow | Loan claims | Protected / rotation, Direct |
|---|---:|---:|---:|---:|---:|
| W1 | 1.1381 | 438 | 0.9992 | 16332 | 0.9266 |
| W2 | 1.0999 | 964 | 1.0071 | 60479 | 0.9962 |
| W3 | 1.1344 | 477 | 1.0143 | 12162 | 0.9224 |
| W4 | 0.9823 | 1010 | 1.0034 | 91058 | 1.0910 |
| W5 | 1.0224 | 135 | 0.9873 | 17246 | 0.9495 |

Migration changed 3024 lease executors across all 20 keys.
W4 exhibits the opposite timing direction despite its 1010
transfers. Of 5509599 eligible offers under borrowing, 197277
short claims completed, comprising 192380 control and 4897 combine
items. All offers rejoined. Disabled borrowing made no claims.
The measured ratio for borrowing is close to one. Neither these
counts nor the joint contrast identify the time of an individual
action. No automatic policy changes follow from this study.

The first ad hoc postprocessing command misplaced its here-document
terminator after completing archive construction and verification.
The new CLI packages and rereads the immutable rows without that
shell step. Transaction coding reduced this archive from 2028841
bytes to approximately one MB. Full selected packets round-tripped
exactly, and the independently verified JSON summaries were byte
identical. The first action-summary CLI shadowed shared_check.describe
and failed the optimized self-test. Distinct import names fixed it.
On the second seed the idle check refused a W2 start at 6% and a
W4 start at 13%. Neither invocation created a point. Both were
restarted only after the idle check succeeded. This first-seed
table does not incorporate those runs.

The repeat classifier separates session drift, changes in the
actual binary instructions or allocation, and changes of work
from repeatable threshold crossings. It does not infer a cause
from the sign of a pair. The final release, full intervention
population, holdout and treatment of newly observed losses are open.

The WP7 repeat and inventory commit passed `CUDA_VISIBLE_DEVICES=1 scripts/check.sh`
in an isolated build. The compiler, runtime, library, Python package, tests and
scripts matched the submission. All 32 lit and 37 CUDA cases passed. Pytest
completed in 1386.22 s with 381 passes and one optional checkpoint skip.
Lint, formatting, `ruff check reports/m5.3.1/experiments bench/compare`,
optimized evidence self-tests and the staged diff check passed.

## WP2–4 • Installed suffixes and service controls after D28

The [new archive](https://github.com/pengjh0111/Jacquard/tree/8f612105c3f524a80a986fad75c886b8a7162c4c/reports/m5.3.1/results/layout-f429b6a) comes from the clean
f429b6a installation on device 2. The [commands](experiments/README.md#installed-layout-and-service-replay)
rerun the readers. The typed driver first stopped at 12% GPU utilization
between assembly and execution. No observation existed. With the same
clean tree and unchanged assembled files, the repeated idle check passed.
The remaining command was
`PYTHONPATH=bench:tests timeout --kill-after=10s 10m python -u tests/e2e/typed_access.py "$LAB/views"`.
The ordinary contracts, workers, fixed and shared run.sh scripts ran
with fresh output paths. All 10 defaults, 43 historical cases, 13 late
semantic rejections and three service interventions passed their readers.

Across 24 traces, 134 of 7168 routed Down leases issued before the last
H band. The changed pitch preserved the per-slot content, all guard
regions and the output. These observations establish early issue for
this invocation set. They cannot establish latency saved. Under the two
typed providers, W1 external had 1512 chains and W5 internal had 2712.
The delegated arms supplied every chain, the self arms supplied none
through the feed queue. The two eligibility masks moved every one of
432 and 800 independent combine claims, respectively. The W5 count
differs from earlier captures. Each reader uses its own observed chain
domain. The additional fixed control uses the same ownership for both
providers.

| Control | Device price before and after | Initial owners changed / compared |
|---|---:|---:|
| C1, packed preissue | 967 → 1208 | 3 / 1512 |
| C2, packed provider | 1102 → 1151 | 0 / 4760 |
| C3, shared Up | 26280 → 32584 | 358 / 2432 |

Prices are encoded model inputs. The W5 shared-only intervention
changed 22241/47786 first-layer owners and 44448/95550 over all
rotations. Across 24 Graph pairs, proxy/actual had geometric mean
1.00411, four wins and four losses outside the descriptive band,
with zero drift retries. At B=1024 the four-key mean was 0.98625.
Natural B=1024 rose from 2439.060 to 2533.468 microseconds per call.
Static pricing remains necessary for consistency. No performance
promotion follows.

## WP7 • Independent action measurements, seed 7301

[All 20 keys](results/actions-7301-8bd2a8d) used the same 8bd2a8d
installation and device mapping as 919. The invocation substituted
`--seed 7301` and new per-workload output paths. Each seed remains a
separate experiment. The last attempt includes keys with residual
drift. The clean column drops any such pair.

| First / second | Geometric mean | Paired 95% interval | Clean pairs | Clean mean | Second faster / slower beyond 3% |
|---|---:|---:|---:|---:|---:|
| Direct / Queue | 0.9592 | 0.9286–0.9808 | 18 | 0.9747 | 0 / 11 |
| Queue / migration | 1.0844 | 1.0277–1.1369 | 19 | 1.1049 | 13 / 1 |
| Queue / borrow | 1.0062 | 0.9992–1.0137 | 20 | 1.0062 | 1 / 0 |
| Queue / scan two | 0.9948 | 0.9931–0.9966 | 19 | 0.9945 | 0 / 0 |
| Queue / auto modes | 1.0000 | 0.9992–1.0008 | 20 | 1.0000 | 0 / 0 |
| Protected / rotation, Direct | 1.0173 | 0.9717–1.0999 | 20 | 1.0173 | 6 / 12 |
| Protected / rotation, Queue | 0.9846 | 0.9773–0.9935 | 20 | 0.9846 | 5 / 13 |
| Direct / joint | 1.0727 | 1.0483–1.0971 | 20 | 1.0727 | 14 / 1 |

| Model | Queue / migration | Changed executor | Queue / borrow | Loan claims | Protected / rotation, Direct |
|---|---:|---:|---:|---:|---:|
| W1 | 1.1562 | 415 | 1.0196 | 16540 | 0.9371 |
| W2 | 1.1111 | 1056 | 1.0140 | 61582 | 1.2171 |
| W3 | 1.1487 | 493 | 1.0042 | 12074 | 0.9292 |
| W4 | 0.9816 | 999 | 1.0064 | 90700 | 1.0879 |
| W5 | 1.0350 | 138 | 0.9869 | 17269 | 0.9450 |

The migration arm had 3101 changed executors. Borrowing completed
193319 control and 4846 combine claims over 5954370 eligible offers.
Every offer rejoined. Mode switches remained zero. W4 again shows a
cost for migration. Direct rotation on W2 differs substantially by
seed and merits separate examination. The data cannot support a
workload-name rule. Repeated native histories, the larger tail set and
treatment of new regressions remain separate obligations.

The [inventory](results/ledger.json) and [fault log](results/self-test.log)
are a snapshot generated at 30ca2ed, before these additions. They link
21 tasks, 9 packages, 29 named tests and 43 historical contracts.
`bash reports/m5.3.1/experiments/verify.sh --inventory` verifies this
snapshot. The installed replay above has a separate revision boundary.

## WP6 • X3 split and placement controls

The R52 reader reconstructed 26470 complete pairs over 60 keys.
22873 pairs had the same initial owner and 22621 executed on the same
CTA. The new [driver](experiments/placement/run.sh) measures actual
frame identities and intersects first-MMA through drain intervals on
the same invocation. Those intervals include stalls. They do not
measure simultaneous instruction execution.

D30 uses a diagnostic Direct range. An ordinal q maps to q modulo
the worker count. One arm keeps the second half local. The other
rotates only the second halves by one or two ordinals, choosing a
nonzero worker displacement both with and without wraparound.
Each worker retains the same per-projection page count. A separate
pair keeps the ordinal rule and compares one complete K interval
against two equal halves. This changes partial traffic and the
reduction tree. The use of a cyclic range precludes generalization
to automatic placement. Production Direct retains its interval rule.

**Deviations.** Initial development builds used different register
budgets, so their latency contrast was discarded. An initial reuse
attempt also produced different cubins when an omitted default and
an explicit false argument yielded distinct cache keys. Normalizing
the call and building the parent first fixed the mismatch. Pilot
validation checked every frame and rejected corruption of the
placement word with refreshed file hashes, the overlap count,
the mask order, timing identity and the number of events. The
pilot is ineligible for published measurements. Full six-point
collection requires the committed binary and a clean installation.
No conclusion about automatic split thresholds follows from this test.

The placement commit passed `CUDA_VISIBLE_DEVICES=1 scripts/check.sh`
on an isolated copy with identical compiler, runtime, library, tests
and package sources. All 32 lit and 37 CUDA cases passed. Pytest
finished in 1250.10 s with 381 passes and one optional checkpoint
skip. Additional lint and format checks covered bench/compare and
the experiment drivers. The optimized self-test, installed protocol
replay, historical census and staged diff checks passed.

## WP6 • Actual placement and split observations at 717f46f

The clean [six-key study](results/placement-717f46f.json.xz)
used device 2 with a new installation, seed 919 and all W1
natural rotations. The exact commands follow the
[placement instructions](experiments/README.md#matched-split-and-placement-controls).
The timing image was identical across all 18 arms, with 255
registers, 16 barriers, 229376 dynamic shared bytes, zero local
bytes and one active CTA per SM. Each diagnostic observation used a
separate common image. Median times are microseconds per call.
The two local columns are independent forward and reverse pairs
against different interventions. All 12 comparisons were drift clean.

| B | Unsplit | Local vs unsplit | Local vs remote CTA | Remote CTA | Pairs | Two local groups | Local windows intersect | Remote windows intersect | Peak pages by layer |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 30 | 627.76 | 953.09 | 949.72 | 977.67 | 5992 | 2763 | 511 | 541 | 476, 488 |
| 31 | 650.26 | 991.08 | 992.02 | 1008.95 | 6272 | 2710 | 500 | 565 | 520, 520 |
| 32 | 665.73 | 1030.29 | 1030.29 | 1044.72 | 6440 | 2670 | 475 | 548 | 532, 520 |
| 46 | 727.24 | 1107.93 | 1107.55 | 1124.21 | 6888 | 2843 | 518 | 523 | 576, 564 |
| 47 | 702.15 | 1074.84 | 1074.71 | 1094.08 | 6692 | 2582 | 491 | 579 | 532, 564 |
| 64 | 755.43 | 1146.29 | 1145.97 | 1186.27 | 6972 | 2893 | 491 | 568 | 576, 576 |

For each of partition and placement, all 6 requested controls were
legal, selected, emitted, actually different and executed. Each had
two rotated layers. Both split arms covered 39256 pairs with one
winner each. The second half won 38198 local and 33255 cross-CTA
merges. Computed FP32 partial payload across these 12 layer instances
was 114688000 bytes written and the same read per split arm, counting
each invocation once. This is an address-domain calculation, with no
hardware traffic counter. The unsplit arm has no partial payload.

The geometric means were 0.65492 unsplit/local and 0.97902
local/cross-CTA. All six forced splits cost over 3% against the
unsplit control. Only 2986 of the 16461 pairs on different local
groups had intersecting computation windows. Increasing cross-CTA
window intersections to 3324 did not recover the split cost. Cut
count also changed the number of leases, page handoffs and merge
obligations. The total difference cannot isolate any one of these.
The cyclic experiment remains diagnostic. The automatic policy is
unchanged.

### Default boundaries and X1 source controls

The six batches in the table do not guarantee a default split.
The added driver examines each B from 1 through 80 plus five larger
checks. It joins each plan to the same layer of the replay diagnostic.
The dependent comparison uses the union of adjacent B pairs where
the presence of a split changes in a common layer and projection.
An extra rotation on one side cannot create a transition by itself.

D31 compares three complete native Direct calls at the same row
geometry for expert counts 1–8. Larger counts always use packed
TokenM with 128 output rows. This explicit population is independent
of model and benchmark outcome. The diagnostic trace logs each K
page at the actual supply invocation. It also records the compact
slot, gather row, physical packed offset and resident staging owner.
The independent reader checks every descriptor row, original route
association, page set, numerical result, runtime price word, input,
graph boundary and raw timing sample. Requested bytes are derived
from observed geometry. They do not constitute hardware counters.
Each source has its own legal prices. Changed initial placement must
be reported separately. Independent A/B orientation, arbitrary
segments and lifetime stress remain open.

**Deviations.** W5 initially hit C7510 during assembly of the source
diagnostic. No such image was executed. The collector instantiates
the same explicitly inlined collective visitor in both images. The
rejection remains active. A flat width-eight W4 proposal failed
the 32-bit phase-zero bound. The new experiment specifies the same
wide upper range for every arm before compilation and preserves the
rejection for the invalid proposal. One development recheck named
the wrong Git revision. It failed the session comparison. Running the
updated reader with the original development SHA passed the 12 pilot
keys and four targeted corruptions. No pilot supplies release timing.
The new visitor requires fresh final-code measurements.

The input diagnostics change passed scripts/check.sh on an isolated
build at 717f46f plus the patch. All 32 lit and 37 CUDA tests passed.
Pytest reported 381 passes and one optional skip in 1320.54 s.
Lint and formatting passed. Rechecking the archived six-key study
with verify.sh --placement at its recorded revision also succeeded.

## WP4 follow-up • Explicit controls during service resolution

**Failure and scope.** During X2 development, the W1 external Queue
driver submitted a one-range lease target of 1 twice, first with
width 16 and then with an outer width of 8. In the second update
the requested first word reverted to 37264. A scratch runtime-only
reproducer added minimum 7, pool threshold 99, hysteresis 98 ns
and prefetch 0. The old resolver replaced these with 6, 37264,
23124 and 1 on both changes. We exclude the entire development
comparison from performance evidence. The six recorded X3 controls
start from separate compiles and check the actual cut words. X1
requests no fixed lease target. Neither uses this repeated patch.

**Repair.** Capabilities::patch records presence in the request before
passing the resolved fields to RuntimeTables::resolve. Values equal
to the current grid still express user intent. Five scheduling controls
are independent. Derived prices always have to match the selected
services, including a stale old value explicitly resubmitted on a new
grid. No additional launch, schema field or persistent host state is
needed. A later typed supply rewrite without an override request
uses the defaults of its own grid.

**Regression.** Run
`pytest -q tests/e2e/test_mechanisms.py::test_service_transaction tests/e2e/test_pair.py`.
Both tests failed against the prior compiler. The repaired pair test
checks repeated targets through both sharing modes. The service test
decodes all five values, compares the live table to a full compilation,
rejects an old Up source price, checks Graph output after rejection
and recovers the original defaults by omission. The first test reader
included controllers in the device load vector. It detected the
first variant two words early. Counting only workers corrected that
test. Both focused tests then passed. The CLI reproducer retained
[1, 7, 99, 98, 0] on both updates. These are development checks.
The new offline inventory was generated on clean 1b87572 with
`python -O reports/m5.3.1/experiments/inventory.py` and checked
with verify.sh --inventory. It covers 21 tasks, 9 packages, 29
named behaviors and 43 probes. Coverage alone confers no acceptance.

The follow-up passed scripts/check.sh on an isolated build at
1b87572 with the identical compiler and test patch. Lit passed
32 cases, CUDA passed 37 and pytest passed 381 with one optional
skip in 1337.33 s. Lint and formatting passed. The development
rerun of experiments/contracts/run.sh completed ten defaults,
43 probes and 13 layout mutations. The initial owner differences
in C1, C2 and C3 were 3, 0 and 358 respectively. These match the
previous measured direction. A clean revision repeat is pending.

## WP6 • Default cut transitions and measured source changes at 1b87572

The [edge study](results/edges-1b87572.json.xz) ran 85 W1 batches
on one idle GPU. Two common layers lost Down splits at 8 to 9.
The first layer lost Up splits at 13 to 14 and the second at 14 to 15.
We recompiled the three matched Direct controls on the five distinct
endpoint batches. The geometric means were 0.68726 for unsplit over
two local parts and 0.98938 for two local over two remote parts.
All five unsplit controls were faster, with no final drift flag in
either comparison. These are forced plans under cyclic placement.
The actual default transitions come from the independent plan census.

The [activation study](results/sources-1b87572.json.xz) compares
three ordinary images with equal SASS at each point. Provider
assignments matched in all cases. The default and source runs used
the clean native package, seed 919 and the commands in the experiment
README. No explicit price or repeated control was supplied. These
measurements precede the subsequent resolver repair.

| W | B | Stream µs | Packed µs | Resident µs | Eligible rotated rows | Initial owners equal |
|---|---:|---:|---:|---:|---:|---|
| W1 | 1 | 116.811 | 118.397 | 146.613 | 24 | Yes |
| W1 | 4 | 283.052 | 285.916 | 283.516 | 64 | Yes |
| W1 | 16 | 618.452 | 625.152 | 605.656 | 256 | Yes |
| W1 | 64 | 864.600 | 863.464 | 936.840 | 955 | No |
| W4 | 1 | 583.180 | 566.716 | 592.172 | 4 | Yes |
| W4 | 4 | 1423.368 | 1365.488 | 1383.300 | 16 | Yes |
| W4 | 16 | 2131.172 | 1982.196 | 1995.632 | 64 | Yes |
| W4 | 64 | 1307.428 | 1312.972 | 1309.612 | 0 | Yes |
| W5 | 1 | 174.336 | 176.604 | 193.228 | 12 | No |
| W5 | 4 | 326.580 | 327.392 | 330.712 | 48 | No |
| W5 | 16 | 626.120 | 619.036 | 627.656 | 192 | No |
| W5 | 64 | 747.200 | 742.232 | 887.628 | 641 | No |

None of the twelve keys had a final drift flag. W4 at 64 never
entered a source-specific range. Among the other eleven, stream
over packed was 1.01026 and stream over resident was 0.95562.
The six keys with equal initial owners gave 1.01821 and 0.97873.
W1 at 1 requested 2,359,296 gather bytes or the same payload in
18,432 TMA boxes plus 98,304 bytes of compact writes. The resident
case made 399 staging claims and requested 1,634,304 gather bytes,
yet took longer. The byte counts refer to requests. Neither DRAM
traffic nor a causal time saving follows from their difference.
No default rule changed. Independent orientation and segmentation
remain open.

## WP6 • Coupled execution and evidence representation

The new X2 driver compares row16 to two row8 groups sharing
weights and a two-state Up to two groups sharing an activation.
In the latter comparison the Down participant set stays independent.
Each frame budget has one ordinary and one traced executable.
The compiler resolves all prices. A single frame uses self supply
and an explicit unit target to isolate coupling without splitting.
Two frames use the deployed service menu and automatic cut defaults.
Each artifact and every updated device table is checked before
the ordinary Graph measurement. The reader reconstructs the K range,
provider, fixed and merge cost, actual warp count, placement and
output for every layer. It reports any changed decomposition.
All eight development cases at B=7 and 65 passed with the repaired
resolver. Six content mutations were rejected. The original pilot
before the repair remains excluded. The full clean comparison is
still required.

The first attempt to compact diagnostic matrices assumed uniform
fields, but only Down leases carry some readiness observations. A
second attempt tried to read generated CUDA as JSON. The final
encoder handles the common integer prefix, retains arbitrary row
suffixes and preserves non-JSON records verbatim. All 16 worker
and 180 typed members across five bundles were restored byte for
byte with their original hashes. Only the containers and associated
inventory hashes changed. The earlier and padded view audits,
contracts, worker audit and inventory passed again under python -O.

The archive and pair change passed scripts/check.sh in a separate
build with the compiler and test sources of 6bd55b9. Lit passed 32,
CUDA passed 37, pytest passed 381 with one optional skip in 1249.87 s,
and lint and formatting passed. The optimized self-test, including
column length corruption, passed. Recompiling the original default
entry, both cut overrides and all nine source inputs on clean 6bd55b9
matched their original schedule.json, runtime.bin, compile_report.json
and kernel.cu byte for byte. This checks the specific controls in this
study. It says nothing about an unexamined caller that requested
repeated overrides.

## WP6 • X4 acknowledgement and frame retirement

D35 adds three separate full-layer diagnostic treatments alongside
the existing 64-column protocol. A 128-column counter accepts one
credit per 64-column contribution, up to two from the same finished
producer. Its target is the number of expected slot and shared
contributions times the number of real panels in the interval.
A mixed producer cannot signal a neighboring panel it has not
written. All vector stores precede the existing participant barrier.
The publishing lane transfers the item through the block queue.
The final device-scope acquire/release arrival obtains the other
slot writes before the warp sums contributions in slot order.
A 96-column CUDA fixture checks reversed shared arrivals against a
two-panel routed arrival. It verifies every rounded output and
winner count at 64, 128 and mixed widths.

A second treatment preserves the exact ticket array but denies
one outstanding ticket. Compare measured uses of the last credit
before attributing a timing difference to this limit. A third
treatment keeps the frame until its sum returns. The winner still
publishes the full row coordinates. The independent sum stores
numerical completion and releases the frame. Each live unit holds
at most one combine entry. Its sum needs the persistent token list
and output slots, with no dependency on a future frame or grant.
The worker can select that entry while expansion is blocked.
Neither treatment relaxes ordered retirement or the asynchronous
feed completion condition. The full dispatch racecheck remains open.

The W1 and W5 pilots exercised normal, wide and tight. W5 also ran
the joined treatment after independent inspection showed how often
release preceded the sum. The 96-column CUDA test and dispatch test
passed. Performance and the full ten-key comparison remain pending.
See the experiment README for commands, marker definitions and
the limits of the compact evidence.

The clean service repeat at 6bd55b9 returned the same C1–C3 owner
counts. All ten defaults, 43 archived cases and 13 layout cases ran.
Both typed supply choices and disjoint combine masks executed again.
The first protocols invocation omitted the original worker runtime
files, which the isolated fixed-price experiment leaves in the claims
directory. Verification failed on the missing W1 image. Compressing
the four corresponding unmodified runtime.bin files into the fixed
directory completed the join. The full --protocols reader then passed.
The existing f429b6a records remain the archived measurements pending
a final code repeat.

The acknowledgement diagnostic passed scripts/check.sh with
32 lit, 37 CUDA, 381 pytest passes and one optional skip in
1218.70 s of pytest. Lint, format and the optimized evidence self-test
passed. The independent build used the compiler, library and tests
corresponding to 21f6aaa plus this patch. The difference from the
preceding gate includes the mixed-width CUDA assertion.

## WP6 • Physical reuse and retirement measurements

The W1 external hot:8 pairing experiment ran on clean 21f6aaa with
seed 919 at B=1, 7, 8, 9, 16, 17, 65 and 200. The X2 commands in
the experiment README used CUDA_VISIBLE_DEVICES=0. Read
[the raw comparisons](results/pairing-21f6aaa.json.xz) with
`verify.sh --pairing 21f6aaafbdfe56c2e9317382451bbbe6e41be62c`
and the file as --results. All 32 ABBA pairs had matching work
and no final drift. Each row below covers eight pairs. Ratios are
geometric means of independent time divided by coupled time.

| Frames | Shared operand | Ratio | Matched chains | Coupled chains | Split chains per arm | Owner changes |
|---|---|---:|---:|---:|---:|---:|
| 1 | weight | 0.94258 | 60368 | 60368 | 0 | 2 |
| 1 | activation | 0.99604 | 56056 | 15288 | 0 | 0 |
| 2 | weight | 0.66642 | 61712 | 61712 | 2688 | 5 |
| 2 | activation | 0.83177 | 61240 | 19704 | 10368 | 0 |

The paired runs used the additional group on every weight chain
and only on Up for activation sharing. No feed delegation occurred.
Both arms visited the same 1,241,856 logical weight-case pages or
978,432 activation-case pages in each frame configuration. This is
a count of page work, not measured HBM traffic. The weight owner
exceptions were B=9 with one frame and B=1 and 9 with two frames.
The strongest one-frame weight ratio was 1.019 at B=1 and fell to
0.882 at B=200. Both two-frame changes lost at every size. The
second frame and the native cuts change together across rows.
There is no basis for enabling these options by default. Retain
the selectable implementation for a future measured crossover.

The X4 commands ran on clean 46f61d5, GPU 2, seed 919, with W1 and
W5 internal natural at B=1, 8, 16, 64 and 256. Use
`verify.sh --ack 46f61d5982f2fadb0a163320333e3312cfe604b4`
with [the retirement data](results/ack-46f61d5.json.xz). These are
ordinary full-graph ratios of normal over each treatment. None of
the 30 pairs retained drift.

| Workload | Wide | Tight | Joined | Baseline arrivals | Wide arrivals | Last credit uses |
|---|---:|---:|---:|---:|---:|---:|
| W1 | 1.03144 | 0.99117 | 1.01043 | 176896 | 88448 | 40 |
| W5 | 1.02536 | 0.99537 | 0.98846 | 154560 | 88320 | 75 |

Wide reduced 44,192 sum tiles to 22,096. W5 still had 22,080
shared single-panel arrivals. All variants retained the 4,976 split
winners and the same output. Tight eliminated the last credit use
out of 50,658 tickets. Joined reduced 4,382 early release markers
to zero. The narrow and joined controls do not isolate every
instruction change. Wide merits replication and broader testing.
No change to automatic selection has been made.

## WP6 • Explicit storage budget

A compile request that set resident_bytes to zero originally failed
the minimum-width check even after all strategies dropped resident
input. The chooser charged the smallest row tile independently of
the request. D36 now charges the exact allocation in resource search
and only complete rows in the cost model. Zero selects an empty C++
storage specialization. The unavailable source has no implementation
in that image. The default request retains its previous allocation.
The v9 table and ordinary entry ABI are unchanged. This choice
removes a dynamic option and requires a new compile to re-enable it.

The W1 test in tests/e2e/test_resident_budget.py passed on hardware.
It checks the exact dynamic byte delta, equal runtime.bin and the
three invalid runtime updates. It also checks the original device
table and replays the captured graph after failure with a numerical
and bitwise output check. The X5 commands in the experiment README
separate code removal at the original launch size from changing
the reservation on identical compiled code. This does not change
the compiled page depth or measure a new scan or issue policy.

A second X4 session at 46f61d5 repeated the same ten keys in
reverse workload order on the same device. The [second archive](results/ack-repeat-46f61d5.json.xz)
passed the same reader. Normal over wide was 1.03093 on W1 and
1.02418 on W5. All ten ratios exceeded one in both sessions with
zero retained drift. Tight yielded 0.99326 and 0.99457. Joined
yielded 1.01237 and 0.98878. Broad automatic selection and the
large-batch consequences of changing the arrival protocol remain
open.

The D36 build passed scripts/check.sh in an independent tree with
byte-identical compiler, Python, library, runtime, bench and test
sources. Lit passed 32, CUDA passed 37 and pytest passed 382 with
one optional skip in 1332.05 s. Lint, formatting and the optimized
evidence self-test passed. W1, W4 and W5 development pilots all
passed the storage reader at B=4. No pilot timing is included.

## WP6 • X5 resource separation at 2acf65e

The X5 commands ran in a new worktree on GPU 0. The
[raw records](results/storage-2acf65e.json.xz) can be checked with
`verify.sh --storage 2acf65e19a5b00306fd7b683406e1d999b8727b1`.
Natural B=1, 4, 16, 64, 256 gave 15 keys and 30 paired comparisons
with no final drift. Each row reports geometric means over five keys.
Base/padded holds dynamic launch bytes fixed. Padded/trimmed holds
the actual smaller cubin fixed.

| Shape | Launch bytes before/after | Cubin bytes before/after | Registers | Base/padded | Padded/trimmed |
|---|---|---|---:|---:|---:|
| W1 | 229376 / 196608 | 2492936 / 2397704 | 255 | 1.01514 | 0.99775 |
| W4 | 173056 / 107520 | 4345352 / 4133384 | 168 | 1.01204 | 0.99837 |
| W5 | 227328 / 194560 | 3014152 / 2909704 | 254 | 1.01042 | 0.99754 |

The overall ratios were 1.01253 and 0.99789. Active CTA capacity
remained one. Each ordinary arm had 16 barriers and no local memory,
stack or spill. The generated instructions changed for the smaller
build, so this does not identify an instruction-cache mechanism.
Removing the reservation alone provided no consistent improvement.
The default continues to allow future resident updates.

## WP2 • Segment the routed hidden columns

The old parser accepted a user-defined hidden_segments array on the
two routed contracts. Even two intervals both starting at physical
zero produced identical CUDA. This is a counterexample for the new
extension. The earlier interface supported a contiguous axis only.
The new typed attribute stores ordered pairs of exclusive logical
end and physical start in elements. Each end extends the previous
logical interval, the last end equals logical K, and every physical
interval fits the declared pitch. A sorted copy checks exclusive
writes. Both views must agree before a hidden dependency can lower.
A 128-byte panel stays intact. The active span remains contiguous
within each TMA transaction even across a multi-panel page.

The column map reaches both TokenM and weight-major epilogues and
the TMA load coordinate in the common self, delegated and preissue
path. Packed X and shared H use identity coordinates. No extra
allocation or event is needed. Logical split pages and their ready
bands remain unchanged. The two-segment fixture moves a 64-element
panel past the guard with an unchanged descriptor, schedule and
runtime.bin. Negative lit inputs cover bounds, overlap, incomplete
coverage, half-panel alignment, a one-sided change and shared use.

The first development attempt collided with editable package
reinstallation and produced no measurement. The second exposed a
test error on W1 external duplicate IDs. Reading contiguous data
from the wrong base could recover the leading panel of the same
token from the previous slot. The corrected oracle perturbs the
base alone and then the column map alone. It still requires both
incorrect reads to differ from the observed row. The 30 hardware
checks then passed in development, including W5 shared and the
external replay of each actual internal route. Formal counts await
a clean source repeat. The reader now requires the chip-visible
addresses of both segments, independent content hashes joined by
slot, and every displaced guard. Arbitrary unaligned or overlapping
writes and a segmented user tensor ABI remain unsupported.

The D37 build in the independent segments tree passed scripts/check.sh
on device 2. Lit passed 32 and CUDA passed 37. Pytest passed 382
with one optional skip in 1254.71 s. Lint, format, the optimized
self-test and the earlier 24-trace audit passed. The standalone
typed_access.py oracle changed during this gate. It runs outside
pytest and was exercised separately on all 30 cases. A second
independent build started after that oracle correction.

### WP2 follow-up on c912339

The clean [segmented study](https://github.com/pengjh0111/Jacquard/blob/8f612105c3f524a80a986fad75c886b8a7162c4c/reports/m5.3.1/results/segments-c912339/typed/records.json.xz)
ran on device 2 with seed 919 and two independent entry points.
The 15 W1 traces include 235 inverse records with maximum absolute
error 0.00390625. The 15 W5 traces include 175 with maximum 0.015625.
All 30 passed the independent reference checks. Of 9,216 Down
leases, 126 issued before the last band of the full row. This count
does not estimate latency saved. Moving one recorded physical panel
by 128 bytes or changing one panel hash, then regenerating the member
digest, failed at D2 segment coordinates or contents respectively.

### WP7 • Frozen losses and five controls

The [two native repeats and interventions](results/tails-8bd2a8d)
used clean 8bd2a8d, seed 7301 and the respective native R52 and R53
interpreters. Each key retains one UUID across sessions. N here
means the development build at that revision. The published release
comparison is still outstanding. Thresholds apply to each key's
last attempt, after one whole-key retry on drift. A changed binary,
resource, result, decomposition or retained pair drift between
sessions blocks classification as a stable loss.

| Population | Keys | R53 slower than R52 twice | N slower than R53 twice | N slower than R52 twice |
|---|---:|---:|---:|---:|
| Historical | 52 | 43 | 7 | 48 |
| B at least 256 | 80 | 33 | 10 | 42 |
| Union | 92 | 43 | 11 | 53 |

The remaining historical R53 versus R52 results are five unstable,
three below threshold and one confounded by drift on W3 zipf:1.2
B=128. No historical loss is certified fixed or fully explained.
The union covers 40 historical points inside the tail and 12 outside.
New losses outside this union still require the full release sweep.

| Population | Direct / Queue | Q / Q+migrate | Protected / rotation Direct | Protected / rotation Queue | Direct / joint |
|---|---:|---:|---:|---:|---:|
| Historical 52 | 0.96611 | 1.12385 | 0.94750 | 0.95563 | 1.08866 |
| Tail 80 | 0.97218 | 1.05462 | 0.98692 | 0.99870 | 1.03216 |
| Union 92 | 0.97002 | 1.06938 | 0.97980 | 0.99178 | 1.04384 |

These are geometric means of paired full-layer latencies. All
five interventions passed the recorded work checks without retained
drift. Physical allocations matched for only 32 of 92 Direct versus
Queue keys, including seven of the historical 52. All migration
pairs matched allocations. The 52 historical diagnostic plans had
5,734 transfers in the enabled arm. On 44 keys Q / Q+migrate exceeded
1.03 with observed transfers. Of these, 36 also had a repeated
historical loss. Ratios by W1–W5 in the union were 1.12702, 1.12962,
1.08499, 0.97990 and 1.00228. W4 has the opposite direction. This
intervention identifies an opportunity for CTA migration. It cannot
identify the effect of a warp loan or the cause of the native gap.

The two [supplemental](results/tails-8bd2a8d/priority-a)
[priority repeats](results/tails-8bd2a8d/priority-b) join the
[original](results/priority-8bd2a8d) using the same controls. These
pairs did not retain drift and preserve the confounded primary record.

| Key | Repeat | R52 µs | R53 µs | N µs | Q µs | Q+migrate µs | Transfers |
|---|---|---:|---:|---:|---:|---:|---:|
| W3 hot:8 1024 | a | 1642.640 | 2067.472 | 2090.464 | 2140.932 | 1752.784 | 139 |
| W3 hot:8 1024 | b | 1647.784 | 2072.868 | 2101.864 | 2142.880 | 1760.568 | 140 |
| W2 hot:8 1024 | a | 3940.076 | 4852.760 | 4859.744 | 5017.112 | 4091.008 | 263 |
| W2 hot:8 1024 | b | 3938.760 | 4868.480 | 4864.948 | 5016.948 | 4090.668 | 268 |
| W3 zipf:1.2 128 | a | 726.504 | 932.612 | 975.268 | 995.532 | 755.060 | 40 |
| W3 zipf:1.2 128 | b | 730.584 | 940.164 | 985.248 | 998.012 | 760.704 | 42 |

All three keys again exceeded 3% for R53 versus R52. Only W3
zipf:1.2 also repeated the incremental N loss. Migration did not
close the gap to R52 on any of these six sessions.

### WP3 • Sanitizer isolation and deviations

[Raw diagnostics](results/barriers-2acf65e.json.xz) retain all
39 statuses, logs and the include overlay diff. The clean native
2acf65e tests used Compute Sanitizer 2025.1.0.0. The main suite
ran on device 2. Supplementary line-info racecheck and the queue
fixture ran on device 1, with the same checkout. The script collects
both stages consecutively on a single selected device for reproduction.
The detector returned nonzero in 15 observations. Safety remains FAIL.

- Combine passed all four modes. Dispatch passed memcheck, initcheck
  and synccheck. Racecheck reported 456 errors. Expert passed
  memcheck and initcheck, with 64 sync errors and 668 race errors
  plus 56 warnings. Counts vary across launches.
- Gather, fragment and page pool failed synccheck. TMA rows passed.
  All five plain one-warp probes verified payloads. Initializing two
  objects on distinct lanes triggered 32 missing-initialization
  reports for both ordinary and asynchronous arrival. One initializer
  passed. With line info and a 128-barrier detector limit, page pool,
  fragment and expert had 1, 32 and 32 errors. Changing only the
  initialization loop in a temporary include overlay reduced these
  to zero. This sensitivity limits interpretation of the detector.
- Native and serial line-info expert racecheck still reported
  647 and 652 errors. Sites include async page writes and Ready
  items. A two-warp Ready-only FIFO test verified all 16 items and
  reproduced four reported races across push and take. The diagnostic
  rendezvous control had zero. The queue uses a block acquire CAS
  and release store around those fields. This observation cannot
  distinguish all real races from detector limitations or establish
  ordering for the other expert sites. No barrier or lock change was
  introduced in production.
- An earlier diagnostic build used a generic PTX pass that could
  not resolve regs_dec. Using the repository's native SM90a image
  flags fixed that build. Earlier exploratory logs are separate
  from the scripted run reported here.

### WP1 • Archive integrity and gate

The ten projection files expand to exactly the same canonical bytes
as the preceding commit. 540 records contain 486,000 events. The
files shrank from 2,587,484 to 602,772 bytes. Each off-grid binary32
value is retained exactly. The 32 ns encoding has no timing semantics.
The inventory will be regenerated on a clean commit after repacking.

The second independent scripts/check.sh matched c912339 across
compiler, runtime, library, Python, bench and tests. It passed 32 lit,
37 CUDA and 382 pytest with one optional skip in 1366.42 seconds,
plus lint and format. This check covers the report update. See
[reproduction commands](experiments/README.md#segmented-views-and-repeated-losses).
Remaining work includes multi-peer release admission, matched
resource intervention, synchronization safety, automatic selection
and independent final releases. G0 and G1 remain open.

### WP6 • Extend the X4 withdrawal

The new [broad experiment](experiments/README.md#x4--wider-acknowledgement-sweep)
compares the same two ordinary direct implementations over 35 natural
keys. The original 10-key experiment still requires tight and joined as
independent arms. A W4 development pilot covered both endpoints, including
the maximum batch, and passed frame, output, ticket and panel checks.
It cannot establish promotion. No default was changed. This driver
uses the same admission, ABBA, physical launch and detailed timeline
paths as the original X4 experiment.

The D41 gate used an independent ee16a08 worktree with identical
production and test code. scripts/check.sh passed 32 lit, 37 CUDA,
382 pytest with one optional skip in 1317.54 seconds, lint and
format. Both original acknowledgement archives passed the updated
reader. The broader collection remains a separate evidence step.

### WP8 • Release qualification and a router precision counterexample

The release group had been restricted to two Jacquard versions and
SGLang Triton. The reader rejected even admissible peers reporting
native provenance. The new driver derives the workload-specific
order from the entire qualification catalog and uses one isolated
process per peer. The fixed mechanism comparison still has one
reference. The reader checks raw graph observations, the identities
of both installations, calls and node lists for every rotation, tuning
entries, drift, peer membership, winner and table reconstruction.
No F0 or eager execution is admitted into a release ranking.
FlashInfer's explicitly disabled autotuner excludes that row from
the strongest-peer statistic.

The [pre-repair catalog](results/qualification-c912339.json.xz)
was captured on clean c912339. Device 0 ran SGLang Triton, vLLM
Triton, SGLang Triton Kernels and DeepGEMM. Device 2 ran FlashInfer,
TensorRT-LLM and Torch Eager. Device 3 ran Torch Grouped, R53 and N.
Each invocation checked one model at a time. The extra small and large
N samples bring the total to 240 Graph admissions.

| Implementation | Passed / required | Limitation |
|---|---:|---|
| N | 40/40 | Pre-repair installation |
| R53 | 20/20 | Historic control |
| SGLang Triton, vLLM Triton | 20/20 each | Tuned files checked by expert count and output dimension |
| Torch Grouped, DeepGEMM | 20/20 each | Additional W1 rotating input invalidated the old Torch Grouped adapter |
| SGLang Triton Kernels | 16/20 | W5 failed |
| FlashInfer, TensorRT-LLM CUTLASS | 4/20 each | Only W4 was stable |
| Torch Eager, TensorRT-LLM Vanilla | 0/20 each | No admitted Graph |

On seed 7301, W1 natural B=1, a three-layer diagnostic graph failed
on the first replay of layer 2 despite passing independent B=8 and
64 checks. The [clean counterexample](results/rounding-c912339.json.xz)
repeats the failure on device 3. The expert set is legal. Comparing
selected probabilities with softmax over the same high-precision
dot products rounded at different boundaries gives maximum errors
4.58e-8 for FP32 and 5.08e-4 for BF16. This demonstrates a mismatch
in evaluated precision. A development attempt using Inductor's
emulate_precision_casts option also failed. The repaired adapter
materializes F.linear inside the CUDA graph and passes that tensor
into the compiled routing and grouped projections. No external
installation, numerical threshold or Jacquard invocation changed.

The new adapter passed all 20 development checks. Separate multi-peer
pilots exercised W1 natural B=1, W4 natural B=8 and W5 hot:8 B=1024
including graph nodes, 7/9/6 measured methods and the additional W5
selection and migration groups. The W1 repeat retained DeepGEMM drift.
These pilots used a development collector against the pre-fix native
build. They cannot enter release statistics. Full clean requalification,
the formal paired release and fresh holdout remain open. No seed was
registered. See [commands](experiments/README.md#release-qualification-and-router-precision).

The two complete 5840d71 suites and 91908a8 smoke suite now share
the lossless paired-event encoding. All 109 original points and
three CSVs were compared byte for byte after decoding, followed
by independent equality of paired summaries. Total file size
fell from 1,955,507 to 834,995 bytes. The older incomplete smoke
suite remains unchanged and still fails full-population verification.
The ledger was generated on clean ee16a08. Its two affected source
digests track the repacked data. All 21 tasks, nine packages, 29
test groups and 43 named contracts remain indexed.

The independent adapter scripts/check.sh gate passed 32 lit tests,
37 CUDA tests and 382 pytest cases with one optional skip in
1393.81 seconds. Production, tests and bench matched the candidate.
Ruff passed on all 88 experiment and comparison files. Optimized
self-test, inventory and diff checks passed. The catalog fault
matrix removes a peer, a case, changes a key, reuses a capture,
changes a tuned config or adds an extra launch node. The release
faults cover a diagnostic entrant, disabled Graph and untuned fixed
reference. All were rejected at the expected check.

### WP6 and WP8 • Independent repeats on 8e0ca8f and dcaf0d5

[Reproduction](experiments/README.md#x4-repeats-and-independent-peer-qualification)
covers the [two X4 sessions](results/wide-8e0ca8f.json.xz).
Each session used seed 919, natural internal routing, Direct and
B=1,8,16,64,256,512,1024. W1 and W5 ran on 5b5e235a, W2 and W3
on 73c1a37e and W4 on 344fa712. Repeated inputs, outputs and
allocation ticket order matched on 72 rotations. The two sessions
had different cubin file hashes. Their corresponding ordinary and
observed instruction hashes, CUDA sources and runtime files matched.
Ordinary register, barrier, shared, local and residency measurements
also matched between arms. The wide image was 28,672 to 81,920
bytes larger. Each ratio divides ordinary 64-column time by
128-column time. No final attempt retained directional drift.

| Workload | Session a | Session b | Both above 1.03 / 7 |
|---|---:|---:|---:|
| W1 | 1.04541 | 1.04649 | 5 |
| W2 | 1.03091 | 1.02988 | 3 |
| W3 | 1.04896 | 1.04847 | 5 |
| W4 | 1.01430 | 1.01310 | 2 |
| W5 | 1.04137 | 1.04194 | 6 |
| All 35 | 1.03611 | 1.03589 | 21 / 35 |

The estimate first averages the two log ratios per key. Resampling
the 35 keys 10,000 times gives 1.03600 with a 95% interval of
1.02909 to 1.04312. The B=1 and B=1024 estimates are 1.01724 and
1.04933. W4 B=8 lost slightly in both sessions, with ratios
0.99680 and 0.99532. No key exceeded a 3% slowdown. The first
session's ticket traces imply 5,177,024 versus 2,648,704 arrivals
and record 842,752 versus 421,376 winning sums. These counts
measure different work. They cannot isolate the latency of an atomic.
External routes, Queue and automatic selection remain open. Keep
the existing default pending those checks and the safety investigation.

[The independent precision replay](results/rounding-dcaf0d5.json.xz)
on 5b5e235a passed all 14 retained output indices including the
previous failure at (0,0,2). For that case the maximum BF16
probability residual fell from 0.0005077601 to 0.0000000180.
[Requalification](https://github.com/pengjh0111/Jacquard/blob/d5522b0bbb42a5702d3c49e5dd475d547f2b8181/reports/m5.3.1/results/qualification-dcaf0d5.json.xz) kept
164 of 240 Graph cases. All 20 Torch Grouped cases passed. The
76 excluded cases were the four W5 Triton Kernels cases, 16 each
from FlashInfer and TensorRT-LLM CUTLASS, and all 20 each from
Torch Eager and TensorRT-LLM Vanilla. The catalog permits 7,7,7,9,6
implementations including R53 and N across W1–W5. Each release input
still requires per-layer admission. No holdout result is claimed.

The [isolated check](https://github.com/pengjh0111/Jacquard/blob/a61dbddccc228944c6b4f32173626da8cac83a3e/reports/m5.3.1/check.log) for dcaf0d5 started without a build
directory. scripts/check.sh passed 32 lit, 37 CUDA, 382 pytest in
1385.86 seconds, Ruff and clang-format. The optional checkpoint case
skipped because JQ_QWEN3_30B_A3B_PATH was unset. This gate also covers
this report-only change, which leaves the checked sources untouched.
The [environment](env.txt) records the GPU inventory and the denied
hardware counter permission. Earlier WP0 hardware refers to the
same pinned dependencies. The next checks join same-revision physical
diagnostics and paired resource interventions before either gate.

### WP1–5 • Same-revision graph and physical evidence at dcaf0d5

The installed package, native workers, compiler and diagnostic library are
from clean dcaf0d5. The new readers run separately. Reproduction commands
are in [the experiment guide](experiments/README.md#linking-physical-execution-to-measured-graphs).
These observations remain exploratory. The gate now derives missing suites,
unmatched allocations, timing drift and open obligations from evidence.
The complete positive gate and mandatory releases are still outstanding.

**Counterexamples and deviations.** In the [first six points](https://github.com/pengjh0111/Jacquard/tree/c269e11cea11b5254473531e53e5694fe954c48d/reports/m5.3.1/results/smoke-interrupted-dcaf0d5)
the two W5 natural B=1024 native F1 medians differed by a factor of 2.401.
The W4 hot bounded F0 and F2 runs drifted. GPU use appeared outside
the visible process lists. This observation cannot identify the source
or establish the onset. The entire batch is excluded from the following
estimates. A second W1 mechanism shard was stopped after a discrepancy
of about 15 GiB between device use and visible processes. Its partial
records stay outside the formal population. A fresh shard began after idle
checks on the same UUID. No measured method was substituted.

[New six-key observations](results/smoke-dcaf0d5) use seed 919. Each row
uses the final full attempt. Peer means the tuned SGLang Triton reference.
Every arm passed per-layer replay admission. No final pair had directional
drift. Geometric means give each key one vote.

| Workload | B | F0/peer | F1/F0 | F2/F1 | F1b/F1a | N/peer |
|---|---:|---:|---:|---:|---:|---:|
| W1 natural | 1 | 2.291 | 1.222 | 1.099 | 0.999 | 2.802 |
| W1 natural | 16 | 1.602 | 1.105 | 1.067 | 1.004 | 1.771 |
| W1 natural | 64 | 1.570 | 1.099 | 1.054 | 1.001 | 1.730 |
| W4 natural | 1024 | 3.246 | 1.005 | 1.000 | 1.000 | 3.263 |
| W4 hot:8 | 1024 | 2.894 | 1.005 | 1.002 | 1.000 | 2.908 |
| W5 natural | 1024 | 4.049 | 1.121 | 1.000 | 1.000 | 4.512 |
| Geometric mean | | 2.45542 | 1.09022 | 1.03613 | 1.00068 | 2.67618 |

The new W5 F1 ratio is 1.0002. Both W4 points have matched native
allocations in both pairs. W1 native F0 and F1 use 247 and 255
registers. W5 uses 253 and 254. A ceiling of 200 yields 200 and 196
on W1 and 198 and 199 on W5. The common ceiling therefore fails to
remove these differences. The other four construction comparisons
remain confounded. Exploratory ptxas scans using compare.descriptors.specialize
motivated ceilings 160 and 192. These settings carry no deployment claim.

[Physical records](https://github.com/pengjh0111/Jacquard/blob/c269e11cea11b5254473531e53e5694fe954c48d/reports/m5.3.1/results/physical-dcaf0d5.json.xz) cover all 13
rotations across six keys. Each ordinary sibling matched its measured
inputs, executable instructions and lease counts. The three allocation
orders agreed on all rotations. Neither comparison had an identical
ordered sequence of physical WG claims on any rotation. The reader
pairs claim and completion on the originating warp before recording
the group. Different interleavings remain permissible. W4 natural
F0 and F2 ordinary and light control times in the separate timeline
experiment drifted. Keep the affected timeline for structural checks
only. Recollect it before interpreting perturbation. These timings
are excluded from the table.

[D1 and D2](https://github.com/pengjh0111/Jacquard/tree/12874486e2874edfb46e5c12cb9ddd32ddc733ac/reports/m5.3.1/results/segments-dcaf0d5/typed) passed the segmented
reader on 30 traces. Of 9,216 Down leases, 125 issued before the
last recorded publication for the entire expert. This count does
not price the wait. [C3](https://github.com/pengjh0111/Jacquard/tree/12874486e2874edfb46e5c12cb9ddd32ddc733ac/reports/m5.3.1/results/segments-dcaf0d5/shared) changed
22,241 of 47,786 first-layer routed owners and 44,448 of 95,550
across both layers. Shared placement stayed fixed. The geometric
proxy/actual ratio across 24 keys was 1.00523 with no drift or
retries. Four ratios exceeded 1.03 and five fell below 1/1.03.
Uniform B=1024 fell to 0.93836 and zipf:1.2 B=1024 rose to 1.08401.
The denominator differs from A1. This control changes the shared price
in the current implementation and holds the other inputs constant.

Two development runs of the distribution driver checked W4 and W5
natural B=1024 including every rotation. Each rejected eight mutations.
One initial pilot used the wrong lab path and exited before collection.
W4 had substantial directional drift. The driver now repeats the entire
bidirectional menu once on drift. Neither pilot enters an estimate.
Each diagnostic graph uses one launch per active expert per layer,
including a dense shared group where applicable. It omits worker
selection, inter-expert overlap and physical scatter. L3 waits for
the full hidden tile. Costs across levels cannot be subtracted.

The clean scripts/check.sh run on a61dbdd covered the same production,
test and bench sources as this report change. It passed 32 lit, 37
CUDA and 382 pytest in 1290.18 seconds with one optional checkpoint
skip, lint and format. Optimized Python self-test, inventory, paired
smoke, segmented views, clock linkage and independent service readers
passed. The ledger snapshot uses clean a61dbdd and precedes these new
observations. Next collect physical sequence coverage for the other
mechanism inputs, matched allocation interventions and the complete
distribution runs. Safety remains FAIL. Implementation acceptance,
G0, promotion and G1 remain open. A3 stays deferred.

### WP1 and WP8 • Isolation on a shared host

The native comparison and the observer use separate processes. Run
`python bench/jqbench/guard.py --gpu 0 --slack-mib 64 --wait 21600 --out "$LAB/guard.jsonl.gz" -- bash "$exp/run.sh" --suite smoke --seed 919 --out "$LAB/smoke"`.
The supervisor pins the selected UUID, starts its child in a new session,
polls during execution and records the child's status. It does not
load CUDA or replace the runner's require_idle check. It signals only
the launched process group. A short-lived external workload between
samples may escape observation. The 64 MiB accounting tolerance is
a laboratory setting.

An unlisted allocation with no visible client blocked the six-second
development probe before child launch. All four devices later had
unexplained allocations during a reattempt. Incomplete shards and
monitor logs were quarantined. A test executable also triggered one
transient allocation discrepancy. NVML exposes the allocation and
client totals in separate calls. The monitor now preserves that first
observation and confirms excess memory after 20 ms. Visible foreign
clients still cause immediate rejection. A scratch queue script used
an unavailable interpreter for its first cleanup. These trials were
set aside manually before restarting from new directories. No aborted
shard enters timing estimates. These are development observations with
an uncommitted supervisor. The measured native binaries remain pinned
to their independent checkouts.

A separate CPU-visible build with CUDA_VISIBLE_DEVICES empty passed
32 lit tests and seven selected Python tests before the confirmation
change. The four guard tests subsequently passed in isolation. Full
GPU validation is recorded separately. Device availability and the
visibility of foreign allocations are distinct limitations.

The independent guard-gate checkout at 7c92843 with the two new
bench and test files passed scripts/check.sh. It passed 32 lit,
37 CUDA and 386 pytest in 1562.91 seconds with one optional skip.
Lint and both format checks passed. The monitor recorded child
exit 0. The surrounding scratch shell, modified while the child ran,
reported a parse error after completion. A fresh shell was used for
the next invocation. A separate W5 trial exposed an incompatibility
with UUID strings in the vLLM worker's device selector. That release
attempt failed at admission, before any ranked graph samples.
Use a verified numeric ordinal for this installation. No alternative
backend was admitted.

### WP1–5 • Repeated protocols and six resource interventions

The replay commands are in [the experiment guide](experiments/README.md#recompute-the-matched-resource-groups-at-dcaf0d5).
The native revision is dcaf0d5111459ff16c9af849eb1e4129b8ed40a6.
WP0 stays pinned. A33 continues to use the ten installed entries.
A06–10 and A12 now share a revision for the segmented views,
service controls, worker traces and probes under
[segments-dcaf0d5](https://github.com/pengjh0111/Jacquard/tree/12874486e2874edfb46e5c12cb9ddd32ddc733ac/reports/m5.3.1/results/segments-dcaf0d5). The 43 historical
cases and 13 additional final-stage rejections passed their named
checks. The ten default entries each have snapshots 01 through 10.

- D3 recorded 1,512 W1 and 2,712 W5 chains. Switching from self
  to delegate moved from zero delegated feeds to one per chain.
  Frozen-price records bind the two feed sections to one image.
  D4 moved 432 W1 and 800 W5 combine jobs between disjoint groups.
  The reader matched claim, completion and rejoin for each job.
  These controls do not establish starvation freedom.
- C1 changed the packed quote from 967 to 1,208 with a complete
  service. The missing service was rejected. Three of 1,512
  comparable initial owners changed. C2 changed the packed quote
  from 1,102 to 1,151 and delegate to self. None of 4,760 owners
  changed. In C3 the first shared Up charge changed from 26,280
  to 32,584 and the routed packed quote stayed 973. Initial owners
  changed for 358 of 2,432 comparable routed leases. These are
  encoded prices and owner counts, independent of elapsed time.
- The separate W5 comparison covered 24 keys, no retries, and
  changed 44,448 of 95,550 routed initial owners across rotations.
  Proxy time divided by actual-price time averaged 1.00523
  geometrically. Four keys improved and five regressed beyond 3%.
  No performance promotion follows from the corrected prices.

For A03–05 the ordinary requests and initial ceiling left some
register differences. Additional builds requested 160 and 192.
The table reports every key at a common allocation for the two
paired contrasts. All rows have zero final pair drift flags.
Actual registers are per thread. The reader compares all recorded
resource fields, the work, identities and both F1 images. All
budgets and mismatches are retained in the three input directories.

| Key | Requested | Actual | F1/F0 | F2/F1 | F1b/F1a |
|---|---:|---:|---:|---:|---:|
| W1 natural 1 | 160 | 160 | 1.21088 | 1.10523 | 1.00213 |
| W1 natural 16 | 160 | 160 | 1.13072 | 1.07423 | 0.99795 |
| W1 natural 64 | 160 | 160 | 1.10257 | 1.04924 | 1.00033 |
| W4 natural 1024 | 160 | 160 | 0.99823 | 1.00031 | 1.00052 |
| W4 hot:8 1024 | 160 | 160 | 1.00664 | 1.00396 | 0.99984 |
| W5 natural 1024 | 192 | 191 | 1.07136 | 1.02449 | 0.99431 |

At 192 the W1 arms used 192, 189 and 191 registers. At 160 W5
used 159, 160 and 160. Those construction pairs cannot isolate
the resource difference. W4 also matched in the other three
groups. The above comparisons restrict allocation, while code size,
instruction streams, descriptor traffic and actual issue order can
still differ. They measure within-budget layer ratios. They cannot
be subtracted as default kernel component times.

[Repeated physical traces](results/physical-repeat-dcaf0d5.json.xz)
replace only the drifting W4 natural 1024 observation in the
separate repeat. [Original traces](https://github.com/pengjh0111/Jacquard/blob/c269e11cea11b5254473531e53e5694fe954c48d/reports/m5.3.1/results/physical-dcaf0d5.json.xz)
remain available. All six repeat keys passed the clock check.
Neither comparison reproduced the exact physical WG sequence on
any of 13 rotations. An equal allowed partial order does not imply
the same physical interleaving. G0 remains PARTIAL pending the full
paired set, trustworthy projection observations and remaining
causal controls.

### WP1, WP3, WP5 and WP8 • Deviations and failures

- The clean projection population run with driver 7c92843 and
  native dcaf0d5 failed admission on W1 natural 64, seed 919.
  There were 39 outliers among 393,216 elements and a maximum
  absolute error of 1.6953125. [The original traceback and build](results/distribution-failure-dcaf0d5.json.xz)
  do not identify a rotation. The two group counts printed before
  validation are setup records. This key supplied no accepted timing.
  The next diagnostic preserves coordinates and independently checks
  affected dots on CPU. A failed admission still stops collection.
- The monitor uses 64 MiB of accounting tolerance for timed runs.
  Two non-timed test runs stopped on transient 137 MiB discrepancies
  during bootstrap. The isolated full check uses 192 MiB and keeps
  the same foreign-process refusal. This discrepancy is unresolved.
  An aborted vLLM UUID invocation remains excluded. The ordinal
  adapter now verifies the selected UUID in a child process before
  the suite starts. The installation and method list are unchanged.
- The read-only reader for 39 archived detector runs independently
  found failures in eleven native and four control runs. The native
  suite remains FAIL. The separate visibility driver checks 65
  generations across two warps, including an ordinary block control.
  Passing a payload check cannot clear a detector failure.
- Reversible column encoding retains the earlier fixed-provider
  bytes and all twelve NPZ packets from 91908a8. The reader rebuilds
  the files in a temporary directory and rejects any digest change.
  The previous archive reader and milestone directories are intact.

### WP6–8 • Withdrawal checks and next runs

A14 now has a two-dispatch, four-route withdrawal driver with
three sizes per workload. Its 120 comparisons remain unmeasured.
The Direct fixture exercises five damaged-record cases. G1 now
requires the independent A11–19 evidence, the detector records,
two sessions on the historical 92 and follow-up on additional
release losses. The verifier checks intervention versions and
identities before accepting their outcomes. These checks still need
a complete same-revision positive release. The historical observations
are insufficient for that purpose. No holdout has been consumed.

The optimized-Python self-test, inventory, protocols, shared,
timeline, clock-pairs and full isolation commands passed. The inventory
contains 21 tasks, 9 packages, 29 tests and 43 historical probes.
Both gate calls returned 2 on the intermediate archive with the
missing suite names. The full archive still needs the remaining
mechanisms, the two 300-key release matrices, same-revision
withdrawals, final ledger and safety resolution. The next work
is to fix and retest projection setup, repeat affected measurements
and continue the outstanding safety analysis. A3 remains blocked.

Pre-commit check for the repeated controls and evidence readers
used a fresh a172809 build in guard-clean, identical production,
bench and test sources, and scripts/check.sh. [Check log](https://github.com/pengjh0111/Jacquard/blob/71fbe1c7a0e4b77744f71c948cbf38a0da7e0ef9/reports/m5.3.1/check.log)
records 32 lit, 37 CUDA, 386 pytest passed and one optional
checkpoint skip in 1,425.88 seconds of pytest. Lint and both format
checks passed. Report scripts separately passed ruff check,
ruff format --check, clang-format on visibility/exchange.cu and
git diff --check. These checks exclude the supplementary detector
failures. The ledger in this snapshot is an earlier clean generation
at 7c92843. Regenerate it from the committed packet before using
the latest coverage map.

### WP1 and WP5 • Stream-ordered descriptor setup

71fbe1c was pushed after the independent full check above. The
inventory generated from that clean revision now indexes the repeated
worker and protocol evidence. The new implementation changes setup in
Engine::Engine, Engine::encodeMap, Engine::setWeight and
compare.diagnostics.projections. It leaves the plan, schedule, weight
layout, tolerance, reference arithmetic and graph kernel untouched.

On a PyTorch nonblocking stream, a released allocation may be reused
before a previously submitted read completes. A synchronous H2D copy
on the legacy default stream does not establish the required order
with that reader. In the population diagnostic, the six copies followed
construction of a GPU FP64 reference. The earlier block-sized errors
were consistent with damage to a temporary. A diagnostic rerun found
a failure on layer zero, L0 Up. Comparing each failing output against
an independent CPU dot localized the discrepancy to the reference.
This pilot used an uncommitted harness. It cannot determine the layer
of the earlier archived failure or prove which allocation was reused
in that original process.

The two new tests deliberately delay a read ahead of the setup writes.
The projection test fixes the next destination and checks both the
previous contents and the new table. The runtime test supplies a
private allocator pool and verifies the address was actually reused.
It injects the reader immediately before the native constructor. In
the ordinary Python call a blocking schedule upload precedes this
point. A control with the reader before that upload showed no
corruption. No incorrect public layer output was observed in this
investigation. The native extension still has to respect current
stream ordering independently of the Python upload.

The fix stages maps in host storage and finishes the upload on the
current device stream before returning to the caller. The existing
reader drain in setWeight remains in place. No new synchronization
is added to forward or graph replay. The graph regression captures
once and checks results after two weight replacements. The new
[paired control](experiments/README.md#descriptor-write-ordering)
requires the expected failure on the old binary and success on the
new binary, with the same tests.

A W1 natural 64 development rerun with the modified diagnostic and
unchanged native dcaf0d5 on the original UUID passed both rotations
and every projection level. The two rotations contained 125 and 124
active experts. The original failure remains in the archive. The
pilot is excluded from timing, release and attribution. A clean
rerun of the affected levels and parent graphs remains mandatory.

The W1 multi-peer regression attempts stopped on unlisted memory at
the transition to eight clients. The raw observations showed about
21.25 MiB before any clients, 60.375 MiB with seven and 65–66 MiB
with eight. Four interrupted attempts were quarantined. Subsequent
exploratory multi-peer runs used 80 MiB total accounting tolerance,
with immediate rejection of every foreign PID and the same initial
idle and utilization tests. The 64 MiB setting remains in use for
smaller timed groups. This is an experimental supervision difference
from the earlier W5 shard. It does not change method admission, the
number of samples or drift handling. A final release needs consistent
monitor settings.

The pre-commit stream-fix worktree passed scripts/check.sh with
32 lit, 37 CUDA, 388 pytest and one optional checkpoint skip in
1,192.36 seconds of pytest. Both new delayed-read regressions passed.
The monitor returned zero. All runtime, diagnostic and test files
compared byte-for-byte with the checked worktree. Lint and format,
the optimized-Python self-test and --inventory passed. A separate
parser test rejected unrelated pytest failures for each delayed
reader. Final clean build and archived control results are pending.

### WP3, WP5 and WP7 • Descriptor control and frame publication

The clean comparison on one UUID used driver 373a43e. Its two
[old tests](results/stream-order/qualified.json.xz) loaded dcaf0d5.
They reported 768 bytes overwritten in diagnostic construction and
16,384 in native activation map construction. The [fixed runs](results/stream-order/stream-clean.json.xz)
used 373a43e in a separate environment. Both reported zero and passed
the corresponding downstream checks. The delayed-read fixture forces
address reuse. This observation cannot establish a public API failure
rate or a change in forward latency. The --stream-pair command passed.

The clean two-warp [visibility control](results/visibility-dcaf0d5.json.xz)
with driver 71fbe1c verified the payload in all 12 executions. Synccheck
was clear. Racecheck reported two errors for the block-scope atomic
flag case and zero for the other three protocols. The process and
--visibility both returned nonzero as required. This narrow control
does not establish that every native hazard is a false positive.

The opening and steady-state control paths both let an elected lane
write a frame, window and cursors before broadcasting the frame index.
A shuffle transfers register data without ordering shared-memory
accesses. The subsequent warp may inspect the cursor and issue pages
from that frame. The previous intra-warp relation was incomplete.
An isolated development probe retained correct output with and without
a warp sync but detected conflicting frame reads and writes in the
shuffle-only case. This issue is independent of CPU upload ordering.

Both consumers now use shareFrame. The warp synchronizes on successful
publication only. Empty decisions have no frame to consume. The opening
lock is released first. Every participant executes the same shuffle and
observes the same successful index, so this wait cannot depend on a
different claim, consumer group, CTA or future page grant. The change
preserves the preissue depth, page waits, control ownership and
controller protocol. The new test covers 65 generations including
unsuccessful grants and alternating frame reuse. The isolated withdrawal
and the full native detector run are separate requirements. Safety
remains FAIL pending resolution of outstanding hazards.

### WP8 • W5 regression stratum before the two setup and frame changes

The [seed 7301 W5 shard](https://github.com/pengjh0111/Jacquard/tree/907f33465945d9297b14f2f1ef8c19896b0780de/reports/m5.3.1/results/regression-W5-dcaf0d5) contains
60 distinct inputs and 120 rotating layer instances per method.
Native dcaf0d5 used the verified ordinal on one monitored UUID.
The partial reader recomputed the samples, ordering, qualifications,
admission identities, CSV and winners. It rejected the same packet
as W4 and as a complete release. An exploratory scratch reduction
initially tried to read records after dictionary encoding had mutated
them. Decoding fresh records and comparing them with freshly read
source rows gave identical per-key counts, ratios and aggregates.
Neither the original measurements nor the archive were rewritten.

| Population | Keys | R53/N | N/fastest eligible peer | R53 regressions |
|---|---:|---:|---:|---:|
| All | 60 | 1.00963 | 2.32080 | 8 |
| B 1–4 | 16 | 1.0162 | 2.2586 | 0 |
| B 8 | 4 | 0.9966 | 2.1170 | 0 |
| B 16–256 | 28 | 1.0069 | 1.9644 | 4 |
| B 512–1024 | 12 | 1.0117 | 3.6613 | 4 |
| No final drift in any method | 39 | 1.00823 | 2.38392 | 8 |

The all-key 95% paired bootstrap intervals were [1.00056, 1.01868]
for R53/N and [2.17240, 2.48421] for N/peer. The resampling units
are keys. SGLang Triton won 58 keys and vLLM Triton two. The initial
attempt triggered 23 retries. All 21 final drift flags came from
DeepGEMM. Removing only drift in the compared methods or winner
kept all 60 pairs. All 16 small keys lose coverage under the strict
all-method filter. The worst loss was natural 1024 with R53/N 0.93853
and N/peer 4.60868. Additional losses occurred on natural 256,
uniform 1024, zipf:1.2 at 64, 128, 200 and 512, and hot:8 at 700.
These are observations on one earlier stratum. They do not replace
the 52-key investigation, the full release or the reserved holdout.
No default setting was changed in response to these outcomes.

### D59 pre-commit checks

The independent frame-fix build passed scripts/check.sh with 32 lit
tests, 37 CUDA tests and 388 Python tests in 1438.09 seconds of pytest.
The optional local Qwen3 checkpoint test was skipped because its path
was unset. Ruff, format and clang-format passed. The ten changed native,
bench and test files since 71fbe1c matched the candidate byte for byte.
The monitored process returned zero. Separate commands were
`python -O reports/m5.3.1/experiments/verify.py --self-test`,
`ruff check reports/m5.3.1/experiments`, the matching Ruff format check
and `git diff --check`. The post-commit detector, independent clean
build and fresh measurements remain separate obligations.

### WP1–4 • Physical evidence audit and frame control at 8f61210

The [clean check](https://github.com/pengjh0111/Jacquard/blob/12874486e2874edfb46e5c12cb9ddd32ddc733ac/reports/m5.3.1/check.log) starts with 8f612105c3f524a80a986fad75c886b8a7162c4c.
A separate worktree with no previous build directory ran
`scripts/env_report.sh` and `scripts/check.sh`. All 32 lit tests,
37 CUDA tests and 388 Python tests passed. Pytest took 1323.01 s and
skipped one optional checkpoint test with JQ_QWEN3_30B_A3B_PATH unset.
Ruff, Ruff format and clang-format passed. The following report changes
leave all check.sh inputs byte-identical. The separate checks include
`ruff check reports/m5.3.1/experiments`, its corresponding format check,
`python -O reports/m5.3.1/experiments/verify.py --self-test` and
`git diff --cached --check`.

[The frame control](results/frames-8f61210.json.xz) ran both binaries
normally and under synccheck and racecheck. All payloads passed. Both
native detectors were clean. The shuffle-only withdrawal triggered
four racecheck warnings on the producer and consumer in frameHandoff.
The narrowly scoped correction holds on this fixture.

**Safety FAIL.** [The 39 independent observations](results/barriers-8f61210.json.xz)
contain eleven nonzero native detector exits and four nonzero controls.
The native line-info dispatch and expert racechecks report 456 and
651 errors, with 56 expert warnings. The corresponding installed tests
report 468 and 649 errors. Line-info synccheck reports 1, 32 and 32
for page pool, fragment and expert. The temporary serial initialization
control removes these three findings but leaves 653 expert racecheck
errors. The standalone FIFO reports four errors without its diagnostic
rendezvous. There is no justification to suppress these reports or
introduce a CTA-wide wait into the scheduler. The detector reader exits
2 as required. This failure blocks implementation acceptance.

[The protocol archive](results/segments-8f61210) uses the actual installed
compiler and both gate boundaries. The 10 defaults, 43 historical probes,
13 storage and resource rejections, three price controls and 30 typed
traces passed the separate readers. The two typed Down decompositions
and all aligned address variants retain complete outputs. Of 9,216
routed Down observations, 120 issued before the final recorded band
of their block. This measures eligibility relative to publication marks.
It does not quantify a whole-layer gain or prove memory visibility.

W1 external and W5 internal delegated 1,512 and 2,712 chains respectively.
The self runs used no delegated feeds. Each restricted combine cohort
completed 432 and 800 items respectively. The reader checks the physical
CTA, group, slot, phase, row, K interval, source variant and unique
completion. It also checks the independent eligibility and rejoin events.
The fixed-price withdrawal is kept separately from a repriced change.
C1, C2 and C3 changed 3/1,512, 0/4,760 and 358/2,432 initial routed
owners. No grant or timing follows solely from the provider price word.

At seed 7301, replacing the shared proxy by the actual service changed
22,241/47,786 first-layer and 44,448/95,550 all-layer routed initial
owners. Shared rotation was unchanged. Across 24 W5 keys there were
zero retries, four gains and four losses outside the 3% band. The
geometric mean proxy/actual latency was 1.00544. At 1024 it was 0.99847
with two gains and two losses. This control does not establish promotion.

**Evidence defects and disposition.** Eleven additional single-field or
single-relation faults previously escaped the reader. A probe could
replace its own expected diagnostic by a parse failure, change its
suffix, claim the wrong schedule entry point or omit the failure exit.
C2 could restore only the encoded feed, repeat a lease, erase the
provider request or change a lease price. D3 could substitute the UUID,
use an out-of-domain feed warp or change its output digest. The
optimized subprocess self-test now requires the intended diagnostic
and exit 2 for each. It also deletes the supply interval, moves the
first issue beyond kernel exit and swaps a physical trace digest.
The stream reader initially confused the digest of the compact order
with the digest of the original trace. Separating those identities
restored the undamaged positive and retained the rejection.

**Deviations.** A first detector attempt and twelve typed attempts on
device 3 failed the NVML guard. [The guard records](results/quarantine-8f61210.json.xz)
show a confirmed 2,240.8125 MiB discrepancy in the detector run and
532.375–1,558.375 MiB in the typed attempts. Their partial results
were excluded. Complete reruns on device 0 used fresh directories and
the same guard rules. Contracts, worker and shared measurements used
device 1. No cross-device time differences are reported. Four older
intermediate control directories remain recoverable from the exact
tree and eleven member hashes in [earlier.json](results/earlier.json).
Each was extracted and compared byte for byte before removing the
duplicate from this revision. These are historical inputs only.
No prior milestone was edited.

### WP5 and WP8 • Earlier native repeat at dcaf0d5

These are development and regression observations before the descriptor
and frame changes. [Mechanisms](results/mechanisms-dcaf0d5) used seed
919. Each ratio is computed per key before its geometric mean. The
peer here is the tuned SGLang Triton method on the same boundary.

| Population | Keys | Layers | F0/peer | F1/F0 | F1b/F1a | F2/F1 | N/peer | R53/N |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Regular | 71 | 148 | 2.10611 | 1.11113 | 0.99951 | 1.05564 | 2.33947 | 0.99572 |
| Allocation matched in both pairs | 54 | 113 | 2.17476 | 1.10779 | 0.99948 | 1.05456 | 2.40910 | 0.99513 |
| Matched and no final drift | 41 | 82 | 2.14558 | 1.09222 | 0.99959 | 1.04734 | 2.34348 | 0.99602 |
| External layer-zero bridge | 26 | 26 | 1.90656 | 1.11453 | 1.00032 | 1.05076 | 2.12573 | 0.99366 |

The regular F0/peer key bootstrap interval was [1.96323, 2.26479].
The all-method drift filter retains 56 regular keys and 22 bridges.
The separate paired filters for F0/peer, F1/F0 and F2/F1 retain
57, 70 and 70 regular keys respectively. Their estimates are
2.09750, 1.11256 and 1.05622. The bridge excludes the gate. F0
still reads descriptors and launches local work.

[Physical claim sequences](results/streams-dcaf0d5.json.xz) cover
all 97 keys. The six overlaps bind to the corresponding separate
smoke capture. All others bind to their mechanism capture. The full
diagnostic record was checked at extraction. The compact packet
retains its digest, the per-layer trace digests, placements, domain
digests and every per-group ticket sequence. It cannot reconstruct
the full event timestamps. Those are reproducible with the timeline
and order drivers. All 174 layers had different physical streams for
each comparison, including after allowing a local permutation of
physical group IDs. Of 22,794 active CTA instances, 1,472 matched
under a permutation in F0 versus F1 and 1,153 in F1 versus F2.
A legal interleaving can differ between two runs of identical code.
These observations constrain the interpretation of the two ratios.
They cannot assign all latency changes to construction or selection.

The [W1 shard](https://github.com/pengjh0111/Jacquard/tree/907f33465945d9297b14f2f1ef8c19896b0780de/reports/m5.3.1/results/regression-W1-dcaf0d5) used seed 7301 with 60
keys and 124 layer instances per method. R53/N was 0.98456 with a
paired 95% interval [0.97945, 0.98913]. N/fastest admitted peer was
2.55846 [2.41548, 2.70870]. SGLang Triton, vLLM Triton and SGLang
triton-kernels won 49, 10 and 1 keys. There were 20 retries. The strict
drift screen retained 43 keys and the compared-method screen kept 60.
Nine losses exceeded 3% relative to R53. These were uniform at 512,
700 and 1024, zipf:1.2 at 32 and 512, and hot:8 at 24, 64, 128
and 700. The worst R53/N was 0.91697 at hot:8 700. W1 and the earlier
W5 shard together cover only 120 keys on this revision. None of these
observations closes a historical loss or selects the default.

Run the [audit commands](experiments/README.md#physical-evidence-audit)
to reconstruct each comparison. WP1–5 remain PARTIAL. The next evidence
must join the renewed six-point graph, distributed projections and
physical timelines at 8f61210, then the complete mechanism repeat.
Implementation correctness, G0, promotion and G1 are open. A3 is blocked.

### WP0–5 • Graph evidence repeat at 8f61210

The production source and the measurement checkout were
`8f612105c3f524a80a986fad75c886b8a7162c4c`. This repeat used seed 919,
independent native packages, H800 devices and the [commands below](experiments/README.md#graph-evidence-repeat).
The readers changed after collection. No compiler, default, primitive,
policy, peer or calibration changed in this report iteration. The earlier
protocol packet remains available at [1287448](https://github.com/pengjh0111/Jacquard/tree/12874486e2874edfb46e5c12cb9ddd32ddc733ac/reports/m5.3.1/results/segments-dcaf0d5).
Its [eight members](results/earlier-protocol.json) were extracted and
byte-compared before replacing that intermediate local copy. The self-test
now mutates the actual segmented packet at 8f61210.

**Historical replay and integrity.** The progress reader joins each of the
300 predecessor measurements to the two original cut records on key,
layer count and UUID. It recomputes input groups from the review hashes,
directional drift flags, regression percentages and all changed-domain
counts. The 608 historical rotations have 43 different domains over
22 keys. The historical counts at WP0 stand. Substituting a duplicate
loss for another now fails even if the total is unchanged.

The old progress index admitted a promoted A08, a C2 observation reading
“No measurements”, a D1 pointer to the self-test, and an unrelated WP8
revision. All four now exit 2 at ledger reconstruction when injected
separately into temporary copies. [The progress index](results/ledger.json)
covers 21 tasks, 9 packages, 29 named tests and 43 compiler probes.
The [fault log](results/self-test.log) records the clean run at 1287448.
Its stamp identifies those E/P observations. New offline faults have
separate reproduction commands and do not inherit that revision. Some
descriptions still reflect an explicit assessment of scope in ledger.psv.
The progress index cannot authorize a release.

The old measurement reader accepted nine individual edits to a real F2
table with recomputed file digests. The new schema 9 reader checks the
entire image. It caught 10 edits each on W1 and W5, plus the shared price
on W5. The groups were header, masks, static load, lease target, routed
price, mode, mode gain, provider, controller and hysteresis. It reconstructs
the source choice and fixed charge for each range. It does not prove
whether a particular variant ran. Native protocol traces remain necessary.
The older R52 and R53 controls do not acquire a new schema reader.

**Graph qualification.** [240 independent observations](results/qualification-8f61210.json.xz)
on device 1 include 164 accepted calls and 76 rejections. N passed 40,
including both boundaries at 1, 8, 64 and 1024. R53, SGLang Triton,
vLLM Triton, Torch Grouped and DeepGEMM passed 20 each. SGLang
triton-kernels failed native graph compilation on the four W5 points.
FlashInfer and TRTLLM CUTLASS each passed the four W4 points and had
16 inconsistent replays. TRTLLM vanilla and Torch eager each failed
20 native graph attempts. No eager measurement entered a graph ranking.
This is eligibility evidence only.

**Six ordinary graph comparisons.** [Smoke](results/smoke-8f61210)
has 13 independent layer instances per method. W1 used device 2, W4
and W5 device 0. Each ratio is computed from pooled graph medians at
the same boundary. The peer is fixed tuned SGLang Triton. A and B
identify F1 in the construction and selection pairs respectively.
Only W1 B=1 repeated the release group. All retained groups cleared the
3% directional screen. Times are microseconds per call.

| Workload and route | B | N | Peer | F0/peer | A/F0 | B/A | F2/B | N/peer | R53/N |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W1 natural | 1 | 131.8 | 46.9 | 2.30019 | 1.22254 | 0.99682 | 1.10094 | 2.81015 | 0.98962 |
| W1 natural | 16 | 522.0 | 290.4 | 1.61260 | 1.11247 | 1.00134 | 1.06010 | 1.79772 | 0.98753 |
| W1 natural | 64 | 710.0 | 404.8 | 1.60253 | 1.09381 | 0.99737 | 1.04060 | 1.75408 | 0.99454 |
| W4 natural | 1024 | 6361.5 | 1944.2 | 3.25644 | 1.00682 | 0.99799 | 0.99919 | 3.27198 | 0.99952 |
| W4 hot:8 | 1024 | 5510.3 | 1927.1 | 2.84575 | 1.00469 | 1.00008 | 1.00222 | 2.85942 | 0.99975 |
| W5 natural | 1024 | 2440.3 | 546.2 | 4.04836 | 1.10375 | 0.99280 | 1.02738 | 4.46796 | 0.99117 |
| Geometric mean | | | | 2.46256 | 1.08824 | 0.99773 | 1.03782 | 2.67989 | 0.99368 |

The key bootstrap interval for F0/peer is [1.87492, 3.23098]. Both native
resource comparisons match on the two W4 points. W1 has native selection
matches only. W5 has a bounded selection match only. The six points
are a diagnostic set. These measurements cannot isolate a standalone
construction or queue cost.

**Physical timing.** [The six observations](results/physical-8f61210.json.xz)
link each ordinary executable, inputs, routes, outputs and lease counts
to its own diagnostic capture. All 18 arms cleared the directional
screen for ordinary, light and detailed measurements. Across those arms,
light/ordinary ranges from 0.9920 to 1.0020. Detailed/ordinary ranges
from 1.0099 to 1.1313 with median 1.0832. The table reports componentwise
medians over F1 rotations in microseconds from diagnostic entry. Each
column is reduced independently. A union of gaps across groups can
overlap active work on other groups.

| Key | First issue | First routed MMA | Last MMA | Last combine | Last notify | Exit | Uncovered | Gap union |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W1 natural 1 | 40.45 | 55.74 | 123.52 | 138.69 | 140.67 | 145.02 | 48.22 | 49.86 |
| W1 natural 16 | 43.70 | 60.78 | 578.58 | 592.50 | 595.74 | 600.34 | 66.72 | 449.74 |
| W1 natural 64 | 48.24 | 65.42 | 766.35 | 791.07 | 794.16 | 800.70 | 72.46 | 632.18 |
| W4 natural 1024 | 62.75 | 78.88 | 6486.06 | 6550.94 | 6554.27 | 6560.13 | 73.60 | 5628.99 |
| W4 hot:8 1024 | 39.81 | 54.37 | 5585.92 | 5659.58 | 5662.32 | 5667.14 | 49.12 | 5057.02 |
| W5 natural 1024 | 6.82 | 548.72 | 2420.37 | 2523.63 | 2526.83 | 2531.36 | 25.98 | 2231.71 |

W5 has a first shared MMA at 101.30 µs. F0's first routed MMA at W1
B=1 is 37.34 µs. Timing disturbance and physical execution order prevent
interpreting the earlier onset as an additive saving. The two pairs each
have zero identical physical streams in 13 layers.

**Mechanism slices.** The [W1](results/mechanisms-8f61210) and
[W3](results/mechanisms-8f61210) shards cover 35 of 71 regular keys
and 14 of 26 external bridges. Each bridge matches its natural parent
at layer zero in UUID, weights, X, IDs and scores. The three W1 smoke
overlaps are separate acquisitions. All four sets below used device 2.
Retries count groups, while the final drift column counts affected keys.

| Set | Keys | Layers | Retries | Final drift | Both allocations match | F0/peer | A/F0 | B/A | F2/B | N/peer | R53/N |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W1 regular | 29 | 62 | 4 | 3 | 18 | 2.15755 | 1.11693 | 1.00046 | 1.06286 | 2.41151 | 0.98710 |
| W1 bridge | 11 | 11 | 1 | 0 | 11 | 1.80143 | 1.13228 | 1.00006 | 1.06295 | 2.04066 | 0.98980 |
| W3 regular | 6 | 14 | 2 | 1 | 6 | 2.54282 | 1.13237 | 0.99920 | 1.06410 | 2.87631 | 0.98286 |
| W3 bridge | 3 | 3 | 1 | 1 | 3 | 2.39033 | 1.16443 | 1.00081 | 1.06293 | 2.78326 | 0.99738 |

The drifting method was SGLang Triton at B=1 in each case. Matching
both allocations and excluding any final drift leaves 16 W1 regular
keys with F0/peer 2.36094 and five W3 regular keys at 2.64976.
[W1 physical streams](results/streams-8f61210.json.xz) have no
full-layer matches on either contrast across 73 layers, including after
permuting WG IDs locally. The permutation test matches 550 and 497
of 9,563 active CTAs. The [additional W3 clock](results/extra-physical-8f61210.json.xz)
at hot:8 1024 has two layers and no directional drift. The dispatch
effects remain confounded with actual placement over time within a CTA.

**Projection population.** [Four smoke overlaps](results/distribution-8f61210.jsonl.xz)
and [two additional captures](results/extra-populations-8f61210.jsonl.xz)
complete the six diagnostic populations on twelve layer instances.
All nine phase measurements in each population had two directions,
50 events each and no drift above 3%. The W1 B=64 operand set that
previously failed at dcaf0d5 on device 2 now passes for 125 and 124
active experts, with 2,988 Up tasks and 3,984 Down tasks. The W3
hot:8 point includes 64 active experts in each rotation. Hot routing
here does not restrict every token to the same eight experts.

| Key | L0 Up | L1 Up | L2 single Up | L2 prime Up | L0 Down | L1 Down | L2 single Down | L2 prime Down | L3 both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W1 natural 1 | 206.31 | 206.34 | 777.86 | 786.95 | 86.49 | 86.49 | 301.56 | 305.08 | 298.28 |
| W1 natural 64 | 3159.84 | 3159.69 | 12080.87 | 12128.75 | 1335.75 | 1335.42 | 4636.06 | 4672.80 | 4562.05 |
| W3 hot:8 1024 | 1603.08 | 1608.46 | 5534.98 | 5535.57 | 926.84 | 928.92 | 3088.54 | 3084.41 | 2516.04 |
| W4 natural 1024 | 3226.63 | 3225.73 | 3224.90 | 3243.54 | 1669.78 | 1670.62 | 3961.34 | 3967.84 | 4942.87 |
| W5 natural 1024 | 1725.59 | 1883.39 | 5758.44 | 5758.13 | 1202.34 | 1277.92 | 4093.06 | 4079.26 | 3191.45 |
| W1 captured 1 | 208.38 | 207.75 | 787.66 | 790.50 | 86.38 | 86.23 | 303.71 | 306.59 | 299.64 |

Units are µs per rotation-normalized call on the isolated graph. These
per-expert launches use dense operands. L0 and L1 can have the same
grid. The two L2 arms use a smaller matched grid to test priming.
This changes available parallelism relative to L1. The numbers cannot
be subtracted from L4 or treated as megakernel component costs.

**Shape sweep deviation.** The [W1 hot sweep](results/W1-projections-8f61210.jsonl.xz)
compares 12 effective row counts and five implementations. The older
driver omitted per-direction device state and whole-key retries. L1 Up
at 32 rows and L1 Down at 65 rows drifted for the width 32 variant.
The stricter gate rejects this sweep. The following observations are
diagnostic and do not select a crossover.

| Rows | Token axis | Matrix FLOP | FP32 dot FMA | Requested weight bytes | Effective activation bytes across tasks | L3 µs |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 64 | 603979776 | 0 | 9437184 | 147456 | 39.20 |
| 2 | 8 | 75497472 | 0 | 9437184 | 294912 | 24.66 |
| 2 | 1 | 0 | 9437184 | 18874368 | 294912 | 25.01 |
| 38 | 64 | 603979776 | 0 | 9437184 | 2801664 | 37.58 |
| 38 | 16 | 452984832 | 0 | 28311552 | 5603328 | 28.59 |
| 38 | 1 | 0 | 179306496 | 358612992 | 5603328 | 169.95 |

The 64-token row has 128 outputs. The dot variant revisits the
weights for each active row. These are calculated requests and work,
without DRAM counters. The single-row path has no proven L5 gain.

**Device windows and exclusions.** [The monitor packet](results/windows-8f61210.json.xz)
includes four interrupted W4 population attempts. Their confirmed
unattributed memory precludes using them. The fifth invocation started
from a new output directory. We kept the measured graph boundary and
64 MiB monitor allowance. The peer supervisor used 80 MiB. W2 was
also interrupted during its first release group and is absent from
the reported slices. Polling cannot exclude activity between samples.
No measured arm was changed in response to an interruption.

The accepted packet contains 22 intervals and 19,515 running samples.
No accepted interval required a second reading. The verifier checks
five consecutive idle samples before entry, internal timestamps, UUID,
revision and exit state, including the four separately rejected windows.
[W3 physical streams](results/streams-8f61210.json.xz) cover nine keys
and 17 layers. Neither comparison had a whole-layer match, even after
local relabeling. The corresponding CTA matches were 388 and 193 of
2,227. W1 and W3 together cover 49 keys and 90 layers. The W5 repeat
completed after the cut for this packet. The remaining mechanism and
resource trials are separate work in progress.

**Checks and deviations.** For the graph evidence commit, a fresh
`scripts/check.sh` at 1287448 used identical production, benchmark and
test trees. Two earlier attempts under the extra NVML guard were
interrupted during pytest and wheel construction. The clean check on
device 1 after idle admission completed with 32 lit, 37 CUDA tests and
388 pytest passes in 1,251.34 seconds for pytest. The optional checkpoint
test skipped because `JQ_QWEN3_30B_A3B_PATH` was unset. Ruff and formatting
passed. This was a correctness check without a timed observation. The
milestone log still identifies the last production build at 8f61210.
For the report code, `ruff check` and `ruff format --check` on the
experiments directory passed for 90 files. Running `python -O` on
`experiments/verify.py --self-test` and checking `--inventory` passed.
Both formal gates returned 2 for missing suites. The legacy W1 sweep
returned 2 for missing driver identity under `--complete-projections`.
A development run on device 2 exercised the new retry logic on W1.
It repeated the complete group at 1, 8, 38 and 65 rows. This used an
uncommitted measurement driver, so no performance estimate uses it.

WP0–5 remain partial. Next repeat the five shape sweeps with a clean
driver, join the remaining mechanism shards, check both resource caps
and isolate the outstanding synchronization reports. The full native
evidence ledger, the safety pass, two complete release suites and
withdrawals are still missing. Implementation acceptance, attribution,
performance promotion and G1 remain open. A3 is blocked.

### WP1 and WP5 • Independent attribution archive

**Changes since bc4f34d.** The previous archive command tried to read
the release suites before finishing a G0 packet. It also copied an
externally prepared ledger. These dependencies prevented independent
inspection before registration. The new [commands](experiments/README.md#independent-attribution-archive)
share the native protocol, projection, graph and isolation checks.
G0 takes the smoke, mechanisms and two ceiling suites. G1 additionally
takes the registration, releases, repeated regressions and withdrawals.
`inventory.native_rows` derives both indexes from their own records.
The clean fault run records its reader revision separately. The verifier
recomputes the source catalog and each row. Out-of-scope entries in a
G0 packet are blocked. An entry's coverage status cannot waive a failed
native test, establish an optimization gain or authorize A3.

**Graph identity deviation.** The old admission call set `capture_nodes`
only for release campaigns with a qualification catalog. Its diagnostic
groups recorded results on both replay graphs but omitted ordinary graph
node lists. Across the archived six smoke keys, the four model shards
and two six-key resource interventions the missing counts are 66, 616
and 48 method admissions respectively. Each observation still has an
independent output check. The new collector inspects every call of the
ordinary graph in these groups. It checks the JQ node type, name, grid,
block and dynamic shared bytes. A graph containing a copy or a second
kernel fails. Timing still runs outside this inspection. The archive
also joins actual native library identity, peer version, shared work
and tuning to the same qualification catalog. Missing nodes remain
visible in staging and fail the formal gate. The earlier graph
qualification and planning logs do not repair these gaps.

**Mechanism repeat at 8f61210.** The [W2](results/mechanisms-8f61210)
and [W5](results/mechanisms-8f61210) additions used the same source
and seed 919 as the two preceding shards. W2 ran on device 2 and W5 on
device 0. The four models cover 65 of 71 regular keys and 23 of 26
bridges. W4 remains missing from this breakdown. The fixed peer is
tuned SGLang Triton. Ratios use the last attempt, including any residual
drift. A and B are separate F1 observations. Captured bridges use their
own external controls. No two rows are subtracted.

| Population | Keys | Layers | Keys with drift | F0/peer | A/F0 | B/A | F2/B | N/peer | R53/N |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W2 regular | 6 | 12 | 0 | 1.84562 | 1.05470 | 0.99942 | 1.03470 | 1.94831 | 0.99642 |
| W5 regular | 24 | 48 | 5 | 2.09277 | 1.12952 | 1.00017 | 1.05924 | 2.36314 | 1.00806 |
| Four models, regular | 65 | 136 | 9 | 2.13500 | 1.11706 | 1.00014 | 1.05901 | 2.38537 | 0.99525 |
| Four models, captured | 23 | 23 | 2 | 1.91964 | 1.12558 | 0.99991 | 1.05755 | 2.16030 | 0.99409 |

[W2 physical sequences](results/streams-8f61210.json.xz) add 15
layers on nine keys. Neither paired comparison had a single identical
layer, including under local WG relabeling. Locally permuted matches
were 49 and 51 of 1,965 CTA instances. This brings W1, W2 and W3 to
58 keys and 105 diagnostic layers. A changed stream is an observation
of execution order. It does not establish different logical work.

**Matched resource controls.** The [160](results/ceiling160-8f61210)
and [192](results/ceiling192-8f61210) interventions supply clean matches
for the three W1 construction pairs and the W5 construction pair. For
each key the table follows D71. This is a descriptive budget comparison,
chosen after examining the study. No latency value enters the filter.
For example, the W1 192 ceiling gave 192, 189, 189 and 191 registers in
F0, A, B and F2. The W5 160 ceiling gave 159, 160, 160 and 160. Neither
is an equal construction budget. The two W4 cases match in all four
budgets. The alternative measurements remain in the original records.

| Key | Budget | Registers per thread | A/F0 | B/A | F2/B |
|---|---|---:|---:|---:|---:|
| W1 natural 1 | 160 | 160 | 1.21141 | 1.00049 | 1.11275 |
| W1 natural 16 | 160 | 160 | 1.11652 | 0.99819 | 1.08774 |
| W1 natural 64 | 160 | 160 | 1.09957 | 0.99938 | 1.06125 |
| W4 natural 1024 | Native | 168 | 1.00682 | 0.99799 | 0.99919 |
| W4 hot:8 1024 | Native | 168 | 1.00469 | 1.00008 | 1.00222 |
| W5 natural 1024 | 192 | 191 | 1.06428 | 0.99869 | 1.02948 |
| Geometric mean | | | 1.08161 | 0.99914 | 1.04792 |

The two overheads vary with workload even at matched allocations.
Allocation equality includes local and shared storage, spill, stack,
barriers, grid, worker count and residency. SASS and physical order
can still differ. These are observed whole-layer effects, with no
separate estimate for the cost of a descriptor read or a cross-chain
handoff.

**Strict W1 repeat.** The [new sweep](results/W1-strict-8f61210.jsonl.xz)
used reader bc4f34d and native 8f61210 on device 2. It covers all
60 row and width combinations. The five complete retry groups at
2, 4, 16, 63 and 64 rows are retained. L0 Down retained drift at
2 rows with width 8, at 63 with width 16 and at 64 with width 8.
L1 Down retained drift at 63 with width 16 and 64 with width 32.
No retained L3 phase drifted. The single-row dot path took 25.008 µs
at L3 for one row, versus 24.560 for width 8 and 39.288 for TokenM.
For two rows those values were 25.088, 24.736 and 39.360. For 38 rows
they were 170.008, 31.584 and 37.648. Width 16 took 28.448 at 38 rows.
The dot path repeats weight requests as row count rises. These hot
projections cannot demonstrate an L5 gain or set a firing threshold.

**Device windows.** The expanded [packet](results/windows-8f61210.json.xz)
now has 32 accepted windows with 31,448 observations and no secondary
readings inside the accepted windows. Seven rejected attempts are kept
separately, including one W2 mechanism attempt, two W4 ceiling192
attempts and the four W4 population attempts. The W1 strict scan's
first and last event brackets must lie inside its own guard interval.
The new W4 mechanism run, W5 order run, W3 shape scan and W3 regression
also experienced guard interruptions outside this packet. Only complete
new attempts are eligible. No interrupted timing or partial point enters
the table.

**Checks.** The clean `scripts/check.sh` run at bc4f34d covered the
same compiler, runtime, library, bench and tests as this reports-only
change. It passed 32 lit tests, 37 CUDA tests and 388 pytest tests
in 1,406.03 seconds for pytest. One optional checkpoint test skipped
with the same unset environment variable. Lint and formatting passed.
The report-specific checks use `ruff check` and `ruff format --check`
on the experiments directory and `python -O` on the self-test.
The self-test now requires the exact stage-specific failure on incomplete
archives and checks an extra copy node on a real positive graph. A
temporary W1-only mechanism packet failed full coverage, and the native
index now independently checks the complete ordered key sets as well.
The complete positive attribution and release packets remain untested.

**Call capture pilot and next work.** A development invocation of
`bash "$exp/run.sh" --suite smoke --pilot --seed 919 --out "$LAB/nodes-smoke3"`
used the in-progress report driver with a clean bc4f34d installation.
It exercised W1 natural B=1 in all five groups. Each of the eleven
method records had six call intervals. Each Jacquard interval contained
one kernel, and each tuned SGLang interval contained eight. This is a
functional check of the collector only. No timing from this run is
used. The independent archive commands in the README reproduced the
progress packets byte for byte. The next steps are to complete all 97
mechanism keys, repeat the affected groups with call capture, isolate
the native synchronization findings and rerun attribution. Regression
and a separately frozen holdout remain open. Neither gate passed.

### WP3 and WP7 • Last reader and delegation

**Failure model.** With one warp's credit removed from the expected
empty count, the page may appear reusable while one reader still has
its loads outstanding. A later overwrite is unnecessary to expose this
fault. [The test](../../tests/lib/test_page_reuse.cu) elects a different
last reader for each successive page. It samples the actual empty
predicate after every other warp has retired and before that reader
accesses the page. It independently checks a position-coded payload,
zero-filled rows, partial final windows and the phase on reacquisition.
Preissue and feed use distinct warps. The reader rendezvous is confined
to this test. Neither issuer participates in it.

**Scope.** Depth 2 and 3, one and two groups, preissue 0, 1 and full
depth, one and 257 pages give 24 native cases. The fixture uses actual
GatherRows copies, Pipe credit and PagePool storage. It substitutes a
single arrival for the weight transfer and ordinary loads for WGMMA.
A development withdrawal failed with one early credit and no payload
or phase difference in the first case. The diagnostic also isolates
a single page, ordinary stores and single-thread initialization.
Two development detector runs lost device isolation and were excluded.
The next step is a clean run of all controls at the test commit.
Even a successful narrow test cannot clear Dispatch or Expert.

**Checks.** A detached worktree at 951b7f1 with both test changes
applied used an empty build directory. The initial build ran while
waiting for an idle device. Then `scripts/check.sh` passed 32 lit,
38 CUDA tests including test_page_reuse and 388 pytest tests in
1,347.82 seconds for pytest. One optional checkpoint test skipped
because JQ_QWEN3_30B_A3B_PATH was unset. Lint and format passed.
The previous production image is unchanged.

**Other observations pending archive.** The 8f61210 experiment
completed all five shape sweeps and the complete mechanism and
claim populations. The W4 regression failed at natural B=32 with
CUDA allocation errors in the comparison processes. The other
four 60-key shards finished. No external method was dropped or
switched. The new call-capture run at 951b7f1 lost its initial W1
slot because the idle check timed out before the run. The full W1
workload was assigned a new idle UUID. Results remain exploratory.

### WP3, WP7 and WP8 • Detector controls and comparison lifetime

The clean test source 907f334 produced [25 observations](results/page-reuse-907f334.json.xz)
on device 3. Commands are under [Last-reader control](experiments/README.md#last-reader-control).
All four ordinary executions passed the 24 cases. The credit withdrawal
reported exactly one early credit before the first page's final read,
with no incorrect element or phase. Both collection and independent
verification failed the native detector requirement as intended. The
offline reader returned 2 for `native page reuse detector failures`.

| Copy into shared storage | Initialization | First launch racecheck | All launches racecheck | Synccheck |
|---|---|---:|---:|---:|
| cp.async | Parallel | 2 | 80 | 1 |
| cp.async | Single | 2 | 80 | 0 |
| Ordinary | Parallel | 0 | 24 | 1 |
| Ordinary | Single | 0 | 24 | 0 |

Memcheck and initcheck reported no errors for any variant. The first
launch uses depth two with one page. No slot is refilled, no preissue
occurs and there are no competing producers. The two reported conflicts
are between asynchronous writes and consumer loads. Attribution to a
cyclic overwrite alone cannot account for that finding. The ordinary
store control keeps the full and empty barriers. It still reports
conflicts over repeated generations. Serial init removes the missing
init signal without eliminating the racecheck reports. The observations
leave the validity of the complete memory protocol unresolved. They
give no basis for disabling a detector or adding a global wait.

**Release blocker.** The original [failed point](results/W4-oom-8f61210.json.xz)
retains the raw W4 natural B=32 admission and timing failure at
8f61210, seed 7301. All nine methods passed graph admission. All
nine reported CUDA allocation errors during timing. The TensorRT-LLM
CUTLASS error identifies 60.23 GiB of its own process usage, also
reported against PID 2579026 by other methods. The error reports
65.88 MiB free on a 79.18 GiB device. This establishes residency at
failure. It does not identify the retaining object inside the installed
library. The seven preceding points and this failed point cannot be
used as a complete stratum.

`bench/compare/run.py::WorkerPool.group` now closes the TensorRT-LLM
worker on leaving its comparison group, including on exceptions.
`measure.py` records only the current pool's PIDs and keeps the same
cache directory per native worker identity. The scope includes every
numerical admission, both directions and any drift retry. No timed
operation, workload rule, backend installation or tuning entry changed.
Failed groups still abort. No automatic rerun on a smaller method list
is permitted. The unit test checks repeated allocation, error exit,
cache identity, live PID sets and the shared F1/F2 process. A first
standalone pytest invocation used a virtual environment with no native
package and failed at import. Rerunning with the isolated installation
passed. The next required evidence is a full native W4 repeat including
the failed size and the previous seven points.

**D73 checks.** A separate 907f334 worktree without a prior build
ran `scripts/check.sh` on GPU 3 with the proposed worker changes and
new test. All 32 lit, 38 CUDA and 389 Python tests passed. Pytest
took 1,723.40 seconds and skipped one optional checkpoint test with
JQ_QWEN3_30B_A3B_PATH unset. Ruff, Ruff format and clang-format passed.
The checked benchmark, driver and test were compared byte for byte with
the submitted sources. Additional `ruff check` and `ruff format --check`
on bench/compare/run.py, the experiments directory and the new Python
test passed, as did `git diff --cached --check`.

### WP1 and WP5–8 • Reconstructed G0 and the interrupted release

**Scope.** These are exploratory measurements of the clean native
8f612105c3f524a80a986fad75c886b8a7162c4c implementation. The admission
and release code, the clock drivers and the projection drivers have
separate stamps. The projection repeat used the bc4f34d driver. The
951b7f1 driver staged the G0 archive. No result here changes a dispatch
or admission rule. No holdout was generated.

**Offline reproduction.** Use the [staged refusal](experiments/README.md#staged-g0-refusal-and-partial-regression)
and [source manifest](results/staged-8f61210/members.json). The exact
command that packed the lab is recorded in the manifest. The first
invocation failed on a missing timeline-0.json in the scratch input.
Restoring the existing independent reduction allowed
`bash "$exp/archive.sh" --gate G0 --lab "$LAB" --out "$scratch/g0"`
to finish. The native traces, raw samples, admission and budget records,
all 40 staged files and the original self-test run are available
offline. Reassembly copied 5,637,145 bytes and `diff -qr` against the
staging directory found no differences. This is a negative test of
the formal gate on a real study. Reassembly does not regenerate a CSV.

- `bash "$exp/verify.sh" --gate G0 --results "$scratch/g0"` exited 2.
  All 115 points lack per-call graph node evidence. Of 793 missing
  method records, 66 belong to smoke, 679 to mechanisms and 24 to
  each register ceiling. Neither a separate qualification nor a new
  graph from another version can certify the original invocations.
- The same command with G1 exited 2 on missing regression and holdout
  suites. A complete attribution packet would still have to pass the
  independent detector checks. The 11 failed native observations and
  the page controls remain unresolved. The progress index now applies
  the same safety failure to A10, A18, WP3 and WP8 as a native packet.
  The progress index and the historical staged ledger remain distinct.

**Mechanism comparison.** The [complete seed 919 records](results/mechanisms-8f61210)
contain 71 regular keys and 26 separate layer-zero external bridges.
Each ratio uses the last paired attempt and then a geometric mean.
Here peer is the fixed tuned SGLang Triton implementation. The two F1
observations are separate. Clean removes any last-attempt drift above
3 percent. Matched also requires the same allocation in each comparison.
None of these filters enforces equal instruction sequences or execution
order.

| Population | Keys | Layers | F0/peer | F1a/F0 | F1b/F1a | F2/F1b | N/peer | R53/N |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Regular | 71 | 148 | 2.107350 | 1.111664 | 1.000151 | 1.055853 | 2.343076 | 0.995653 |
| Clean | 62 | 126 | 2.110192 | 1.099801 | 1.000266 | 1.049889 | 2.321187 | 0.995970 |
| Matched clean | 47 | 96 | 2.189067 | 1.096147 | 1.000442 | 1.048740 | 2.401437 | 0.995227 |
| External bridges | 26 | 26 | 1.901152 | 1.117809 | 0.999752 | 1.053638 | 2.124467 | 0.994966 |

The regular key bootstrap 95% intervals are [1.96355, 2.26720] for
F0/peer, [1.09817, 1.12575] for F1a/F0, [0.99937, 1.00092] for F1b/F1a
and [1.04841, 1.06348] for F2/F1b. W3 hot:8 B=1024 has the largest
F0/peer at 4.46918. Three bridge keys still drift. The paired timing
does not price isolated plan construction or work acquisition.
Across [all 174 rotations](results/streams-8f61210.json.xz), neither
pair matched even one entire layer's physical claim order, including
after local group renaming. Within the 22,794 active CTA observations
the renamed streams matched on 1,475 and 1,159 instances respectively.
Execution order, descriptor reads, issue cost and different binaries
remain coupled. The six matched budget comparisons still yield 1.08161,
0.99914 and 1.04792 in the three adjacent contrasts under D71.

**Few-row projection.** The complete projection records cover 60 cases
per workload, including the same dot implementation and width controls.
The following are hot L3 microseconds for one valid row. They exclude
the rest of the layer. The full attempts preserve L0 and L1 Down drift.
No last L3 sample set exceeded the drift threshold.

| Workload | Dot | Width 8 |
|---|---:|---:|
| W1 | 25.008 | 24.560 |
| W2 | 44.992 | 43.800 |
| W3 | 26.416 | 25.976 |
| W4 | 233.768 | 229.472 |
| W5 | 28.848 | 28.400 |

At 38 rows W4 dot took 6,090.928 microseconds against TokenM at
242.584. No one-row dot point led width 8. L5 automatic selection
and a matched end-to-end withdrawal on this production revision
remain unmeasured. The hot comparisons cannot establish an L5 gain.

**Partial regression.** Four disjoint 60-key shards from seed 7301
cover 488 rotated layers per method. Here peer is the fastest eligible
method per key. N is the measured fixed default. A loss means N exceeded
1.03 times the corresponding R53 observation. The interval resamples
paired keys within workload strata. The W4 failure is excluded from
every timing statistic in this table.

| Population | Keys | No drift | Losses | R53/N | 95% paired interval | N/peer |
|---|---:|---:|---:|---:|---|---:|
| [W1](results/regression-W1-8f61210) | 60 | 39 | 6 | 0.988018 | [0.98469, 0.99121] | 2.553139 |
| [W2](results/regression-W2-8f61210) | 60 | 59 | 4 | 0.995018 | [0.99210, 0.99777] | 1.725091 |
| [W3](results/regression-W3-8f61210) | 60 | 43 | 3 | 0.989043 | [0.98545, 0.99245] | 2.573603 |
| [W5](results/regression-W5-8f61210) | 60 | 42 | 7 | 1.013807 | [1.00519, 1.02243] | 2.300734 |
| Four workloads | 240 | 183 | 20 | 0.996418 | [0.99389, 0.99893] | 2.259819 |
| B=1–4 | 64 | 20 | 0 | 1.000278 | [0.99695, 1.00370] | 2.376586 |
| B=8 | 16 | 6 | 0 | 0.995627 | [0.99125, 1.00027] | 2.117107 |
| B=16–256 | 112 | 109 | 9 | 0.996937 | [0.99356, 1.00017] | 1.924644 |
| B=512–1024 | 48 | 48 | 11 | 0.990352 | [0.98262, 0.99822] | 3.140738 |

The initial attempt gave 0.996270 for R53/N. Dropping any drifting
method gave 0.995871. All 240 N and R53 pairs were stable on the
last attempt. All 20 losses survived the stricter screen. The worst
was W3 zipf:1.2 B=128 at 0.948448. All 52 historical keys occur in
the four complete shards. Nine also lost against R53. The other 11
incremental losses were W1 hot:8 24 and uniform 200/512, W2 uniform
512/700, W3 hot:8 512 and zipf:1.2 512, W5 natural 1024 and zipf:1.2
64/128/200. This intersection compares keys only. The earlier two
R52 versus R53 sessions reproduced 43 historical losses. No additional
historical cause or repair follows from the incremental comparison.

**Deviations and remaining work.** The [seven-point prefix](results/interrupted-8f61210.json.xz)
is checked against the frozen W4 order, admission records, summary,
allocation failure and monitor exit 1. The partial shard archive
command refused it. No holdout or release can be formed from these
fragments. The [monitor packet](results/windows-8f61210.json.xz)
retains 43 completed windows with 67,543 observations and one
confirmation, plus 18 quarantined windows with 3,410 observations and
18 confirmations. The failed W4 interval is separate. The next steps
are a new native qualification and W4 comparison under D73, same-source
node observations across all four attribution suites, and independent
resolution of the outstanding synchronization reports. Implementation
acceptance, G0, performance promotion and G1 remain open. A3 is blocked.

**D74 coverage and audit.** The command block under [Graph evidence repeat](experiments/README.md#graph-evidence-repeat)
passed on the assembled observations. The optimized self-test then ran
the public G0 entry on the reassembled archive, followed by independent
D1 trace removal and C2 resolved-table substitution. Both alterations
produced the specific semantic diagnostics before the missing-node
check. The expected errors were `missing typed trace` and
`C2 stale resolved table`. The original G0 and G1 refusals reproduced.
The outer progress directory also rejected both formal gates for
missing suites. `bash "$exp/verify.sh" --inventory` rebuilt 21 tasks,
9 packages, 29 named tests and all 43 historical contracts.
The reindex operation preserved the nested packet's self-test log
and ledger byte for byte. The independent fault run for the outer
ledger retains its original clean revision and is distinct from
the expanded self-test run here.

Of 40 G0 members, 29 are identical to other current files. The index
reuses those bytes. The earlier-observation command extracted all
64 older members and checked their SHA-256 hashes. The current results
occupy 19,844,227 bytes in 181 files, with a 994,568-byte maximum.
The previous older records remain available through Git. No active
gate or self-test reads a retired file from another checkout.

**D74 build checks.** An independent worktree with no prior build ran
`scripts/check.sh` on GPU 2. It used the f2db639 check inputs, including
the worker test. All 32 lit and 38 CUDA tests passed. Pytest passed
389 tests in 1,467.24 seconds and skipped one optional checkpoint test
with JQ_QWEN3_30B_A3B_PATH unset. Ruff and clang-format passed. Separate
`ruff check reports/m5.3.1/experiments`, `ruff format --check reports/m5.3.1/experiments`,
`python -O reports/m5.3.1/experiments/verify.py --self-test`,
`git diff --cached --check` and a check of the staged file sizes passed.
The device was used for correctness only. Its prior idle-memory
observation excluded it from ordinary performance measurements.

### WP1 and WP8 • Offline provenance after c269e11

The clean acquisition path in measure.py already checked the two
checkouts. Before D75 the offline reader accepted all 14 rows of the
first archived 8f61210 smoke point after each independent change to
the driver revision, dirty bit, empty script digest or the telemetry
string Infinity. This was a verifier omission. It does not establish
that a recorded timing used a foreign program.

The command `python -O reports/m5.3.1/experiments/verify.py --self-test`
reconstructed the negative G0 packet and repacked individual changes
with new dictionary and file digests. The reader rejected three
missing or invalid stamps, a foreign revision, another seed in the
command, infinite power, a changed digest at the same revision and a
mechanism capture reused from smoke. A release stratum with the driver
removed also failed. The unmodified packet still reached the missing
node check. D1 removal and C2 replacement still produced their own
diagnostics. The new checks cannot detect all mutually consistent
substitutions or establish independent execution from a digest alone.
No production kernel, qualification or dispatch changed.

**Call-level repeat.** The [new admission and timing records](results/calls-951b7f1)
come from the clean native and measurement revision
951b7f1f522e2fac388a6ac9040f56092b2a0388. Run the
[call reconstruction](experiments/README.md#call-reconstruction)
from the repository root. This collection used seed 919, the same
71 regular keys and 26 layer-zero external controls, and its own
240-case catalog. The six starting keys and both register ceilings
are separate captures. The 2,481 distinct capture identifiers include
admission and both timing directions, including retries. All four
suites have the same script digest. The independent command
`git show 951b7f1:reports/m5.3.1/experiments/measure.py | sha256sum`
returned f42138abbc4f28d7b2357833bea5575d4e8874f2658571e276f754c839283a27.

| Suite | Points | Admission records | Graph calls with nodes | Missing records |
|---|---:|---:|---:|---:|
| smoke | 6 | 66 | 286 | 0 |
| mechanisms | 97 | 679 | 2,436 | 0 |
| ceiling160 | 6 | 24 | 104 | 0 |
| ceiling192 | 6 | 24 | 104 | 0 |

Each observed child sequence belongs to a diagnostic graph. The
separate timing graph has no diagnostic snapshots. Six of six
starting keys have matched, non-drifting construction and selection
resource comparisons. The table gives geometric means of last-attempt
latency ratios, with tuned SGLang Triton as the fixed peer. F1a and F1b
are the independent construction and selection measurements.

| Population | Keys | F0/peer | F1a/F0 | F1b/F1a | F2/F1b | N/peer | R53/N |
|---|---:|---:|---:|---:|---:|---:|---:|
| Regular, 148 rotations | 71 | 2.102708 | 1.113906 | 0.999276 | 1.057080 | 2.341087 | 0.995050 |
| Regular, no final drift | 61 | 2.092747 | 1.099696 | 0.999254 | 1.049873 | 2.300310 | 0.995596 |
| Regular, no drift and both allocations matched | 46 | 2.169186 | 1.094456 | 0.998917 | 1.049146 | 2.372200 | 0.995756 |
| B=1–4 | 22 | 2.009795 | 1.172414 | 0.999093 | 1.092402 | 2.355195 | 0.997132 |
| B=16–256 | 35 | 1.767178 | 1.100052 | 0.999780 | 1.047305 | 1.943513 | 0.998582 |
| B=512–1024 | 14 | 3.486326 | 1.060474 | 0.998303 | 1.027454 | 3.693113 | 0.983042 |
| External bridge only | 26 | 1.903395 | 1.116768 | 0.999179 | 1.051895 | 2.123045 | 0.991898 |

The mechanism matrix has no B=8. The 26 external controls had three
final drifts and their comparisons exclude the router on both sides.
Only the normal N arm is eligible for a future default comparison.
Even with the preassigned plan, the large-B residual is substantial.
The ratios include differences in instructions, physical order and
overlap. They cannot isolate a duration for planning or queueing.
This packet supplies the previously absent admission observations in
a new experiment. It leaves the 8f61210 negative packet unchanged.
The physical trace, projection, semantic, safety and regression
obligations still require independent checks. No 300-key claim follows.

**Device clocks.** The [six physical records](results/calls-951b7f1/physical.json.xz)
match the smoke observations. Across 13 rotating layers none of the
three arms drifted beyond the band in the plain, light or detailed
comparison. Neither F0 versus F1 nor F1 versus F2 matched the complete
physical workgroup order on any layer. The table gives medians over
layers in microseconds from entry to the indicated marker in the
detailed build. The final column gives separate plain graph medians.

| Key | Arm | First issue | First shared MMA | First routed MMA | Last combine | Exit | Plain |
|---|---|---:|---:|---:|---:|---:|---:|
| W1 natural 1 | F0 | 22.53 | n/a | 38.08 | 114.75 | 122.02 | 108.34 |
| W1 natural 1 | F1 | 40.19 | n/a | 55.46 | 141.12 | 149.31 | 132.21 |
| W1 natural 1 | F2 | 43.46 | n/a | 60.29 | 142.34 | 153.60 | 144.22 |
| W5 natural 1024 | F0 | 6.90 | 84.11 | 519.46 | 2466.50 | 2474.86 | 2207.63 |
| W5 natural 1024 | F1 | 7.34 | 101.09 | 548.77 | 2502.06 | 2510.21 | 2424.08 |
| W5 natural 1024 | F2 | 9.44 | 107.73 | 572.21 | 2657.70 | 2668.37 | 2479.78 |

W1 shows separation before first issue. On W5, shared work begins
well before the routed MMA marker. Counting all of that interval as
idle time would overstate the opportunity. Neither observation
isolates an overhead under identical physical order.

**Storage.** The [additional manifest](results/earlier-calls.json)
pins 30 older, superseded members totaling 1,235,942 bytes to c269e11.
Every archived member matched the local file before removal.
Current results occupy 19,690,507 bytes in 167 files. The largest
member is 994,568 bytes. The active offline checks require no network.


**Clean baseline at c269e11.** An independent native worktree with
no prior build ran `scripts/env_report.sh` and `scripts/check.sh`.
The [environment](env.txt) and [complete log](check.log) record
32 lit passes, 38 CUDA passes and 389 pytest passes in 1,645.84 seconds.
One optional checkpoint was skipped with JQ_QWEN3_30B_A3B_PATH unset.
Lint and format passed. Only correctness runs shared this device.
The supplementary detectors run separately. The progress ledger
still describes the 8f61210 packet. Its remaining gaps cannot be
cleared by copying a call log from another revision.

**D75 change check.** In a separate c269e11 worktree with this verifier
patch and an empty build, `scripts/check.sh` passed 32 lit tests,
38 CUDA tests, 389 pytest cases in 1,576.66 seconds, lint and format.
The same optional local checkpoint was absent. Documentation and
results were finalized separately. The experiment tree also passed
`ruff check`, `ruff format --check`, the optimized self-test and
`bash reports/m5.3.1/experiments/verify.sh --inventory`. The next
checks are retirement across detector versions and the remaining
951b7f1 physical and semantic observations.

### WP3 and WP7 • Empty credits and detector sensitivity

**Status FAIL.** D75 was pushed at f933148. The new
[raw records](results/retirement-c269e11.json.xz) came from clean
c269e11 on GPU 701b606f. The [guard](results/retirement-c269e11.json.guard.gz)
recorded 1,329 active samples and no confirmation or rejection.
The [reproduction instructions](experiments/README.md#page-retirement-across-detector-versions)
cover tool acquisition, execution, the separate native checkout
and an independent [instruction check](results/retirement-c269e11.json.sass.xz).
The external collector matches the committed collect.py byte for byte.
The first attempted build requested generic PTX in addition to the
SM90a image and lacked WGMMA declarations. The measured build used
the same native-only code generation flag as the library tests.

The [NVIDIA release notes](https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html)
describe changes in treatment of mbarrier addresses and asynchronous
arrivals. The experiment changes the tool while keeping each binary
fixed. All 11 ordinary executions succeeded. There were 54 detector
invocations, with 17 nonzero exits on the native page, fragment,
dispatch and expert cases. Raw detector summaries give the counts
below. Each expert racecheck also gave 56 warnings. Analyzer counts
can vary across runs and the displayed lists are capped at 100
except in the detailed refill experiment.

| Version | Sync errors, pool / fragment / expert / reuse | Queue alone / rendezvous | Dispatch | Expert / all lanes | Single page | Reuse / all lanes |
|---|---|---|---:|---|---:|---|
| 2025.1.0.0 | 1 / 32 / 64 / 1 | 4 / 0 | 456 | 652 / 667 | 2 | 80 / 80 |
| 2025.2.1.0 | 0 / 0 / 0 / 0 | 4 / 0 | 456 | 625 / 643 | 0 | 24 / 0 |
| 2025.3.1.0 | 0 / 0 / 0 / 0 | 4 / 0 | 456 | 998 / 983 | 0 | 24 / 0 |
| 2026.4.0.0 | 0 / 0 / 0 / 0 | 4 / 0 | 456 | 2156 / 2113 | 0 | 24 / 0 |

The single page has no refill. Reuse includes all 24 cases with
one or 257 pages. In the all-lane variation each of the same readers
signals empty with a count of two for one group or one for two groups.
The total becomes 256 instead of eight. Full arrivals, depth, page
layout and synchronization scope stay fixed. This is a diagnostic
include overlay. No shipped primitive, wait or threshold changed.

**One refill.** With depth two and exactly three pages, launches 3
and 9 have no preissue and one or two reader groups. The first page
has warp zero as its last reader. On 2026.4.0.0 the six detailed
reports completely enumerate the following write-after-read sites.

| Signaling lanes per warp | Bytes reported, one / two groups | Last reader lanes with reported bytes |
|---|---|---|
| Lane 0 | 992 / 992 | 1–31, 32 bytes each |
| Lane 31 | 992 / 992 | 0–30, 32 bytes each |
| All | 0 / 0 | None |

The checker reverses the row swizzle at every distinct address and
checks both physical threads. Read offsets in the depth-two images
are 0x1970, 0x1a30, 0x1a50 and 0x1a90, all shared loads. The refill
copies use LDGSTS at 0x2870 and 0x28b0 or, for the lane 31 control,
0x2880 and 0x28c0. The empty arrival is predicated in the two
representative variants and unpredicated in the third. Thus the
reported byte set moves with the signaling lane even with a warp
rendezvous in this fixture. This result cannot certify WGMMA drain,
inter-frame reuse or the asynchronous proxy in a full layer.

**Queue.** The same four FIFO pairs appear with every tool, covering
count, lease and key. In the non-rendezvous image the two CAS instructions
are at 0x180 and 0x650. Each failing branch skips the payload. The
release sequences include MEMBAR.ALL.CTA at 0x4e0 and 0x820 followed
by a strong store. The 16 returned items passed the value check.
The source uses a block-scope acquire CAS and release store on the same
lock. A successful CAS takes ownership of the preceding unlock, and
the first acquisition follows block initialization. A failed attempt
does not touch the payload. This explains the intended ordering on
this isolated queue. None of these checks proves every access in the
executor follows the ownership protocol. The full expert findings
survive the targeted change, and a block rendezvous cannot replace
the actual multi-consumer protocol.

**Offline checks.** The collector returned 1 for native findings and
the verifier rebuilt the window and summaries before returning 2 for
`native retirement detector failures`. Seven individual corruptions
were rejected at invocation, matrix, variant source, binary, launch
selection, missing hazard and wrong reader respectively. The guard
and findings remain separate from any timed study. Work remaining
includes a complete ownership audit and same-output withdrawals.

**D76 change check.** A separate worktree at f933148 with the new
verifier and collector, an empty build directory and separate interpreter
passed `scripts/check.sh` on device 3. The checks covered 32 lit tests,
38 CUDA tests and 389 pytest cases. One local checkpoint test skipped
because `JQ_QWEN3_30B_A3B_PATH` was unset. Lint and formatting passed.
This device ran correctness checks only. The report also passed
`ruff check reports/m5.3.1/experiments`, the corresponding format check,
`python -O reports/m5.3.1/experiments/verify.py --self-test` and
`bash reports/m5.3.1/experiments/verify.sh --inventory`. There are
170 local result files totaling 19,789,621 bytes.

**Acquisition deviation.** Four worker runs on device 0 and three
qualification runs on device 2 were isolated after repeated observations
of unattributed memory. None entered the comparisons. The qualification
launcher left a separate timeout process group in its session on each
interruption. The operator checked the session, command and group, ended
only those workers and verified no live members remained before isolating
the directories. This exposes an error in monitor cleanup, independent of
the memory classification. A fresh qualification and process supervision
regression are required.

### WP5 • Matching the standalone and persistent projections

D76 was pushed at d5522b0. A11 remains **PARTIAL**. The prior
distribution probe called the looping `project` body for both L0 and
L1. Its only change was to cap the grid at the SM count. In particular,
W1 natural B=1 assigns 12 Up and 16 Down tasks per active expert with
the routed TokenM shape. The cap has no effect on those launches.
The old L2 also uses a smaller grid when the task count permits it.
Subtraction of the recorded level medians cannot isolate the worker
loop or the cost of residency.

The diagnostic now shares `Projection::run` across two kernels.
`standalone` performs one complete task per CTA. The single and
budget launches of this identical image allocate one and two frames.
The looping body uses two frames at the same task grid, followed by
the capped grid and the existing consecutive and primed controls.
For each level the capture inspector records kernel names, grid, block
and dynamic shared bytes at the actual graph boundary for every
rotation and both sweeps. Node enumeration within a layer is unordered.
The checker also compares HGMMA shapes in the two disassemblies,
reconstructs the task counts and checks the allocation ratio.
Deletion of one side of the evidence is an error. The gate requires
all six standalone comparisons. A complete historical population
can still be read independently.

**Development evidence.** The GPU test used 33 rows, K=256 and 320,
nonuniform scores, both phases and five template choices. It checked
the independent double precision computation at BF16 tolerance, equal
bits across the three equal-grid launches and rejection of a short
standalone grid. Both projection tests passed. An additional local
capture check covered 13 menu entries, three expert shapes and two
passes, or 78 nodes. The routed shape used 73,728 or 147,456 dynamic
bytes, with a reported active CTA limit of three or one. Its standalone
and looping images used 94 and 96 registers. For the shared shape the
corresponding register counts were 42 and 45. These development checks
used the uncommitted changes. They do not establish production timing.
Equal shared memory budgets still leave an instruction and register
difference between images.

**Deviation.** The existing per-expert diagnostic issues one launch
per expert in its graph. Only the production layer is subject to the
single-kernel claim. The completed 951b7f1 measurements predate the
standalone image. No new L0 to L5 performance comparison, promotion
or withdrawal follows from these checks.

**D77 change check.** The separate f933148 worktree carried D76 plus
the D77 code. Its build directory and caches started empty. The
submitted sources match the checked copies byte for byte. Device 3
was used for correctness only. `scripts/check.sh` passed 32 lit,
38 CUDA and 390 pytest tests with one optional Qwen3 checkpoint skip.
Pytest took 1341.39 seconds. Ruff, Ruff formatting and clang-format
passed. The diagnostic source separately passed clang-format, and
the experiments directory passed Ruff and its formatting check.
`python -O reports/m5.3.1/experiments/verify.py --self-test` and
`bash reports/m5.3.1/experiments/verify.sh --inventory` passed.

### WP1 and WP8 • Supervisor exit and measurement identity

D77 was pushed at 9495646. During qualification at f2db639 the original
monitor rejected three windows for unattributed GPU memory. GNU
`timeout` created a second process group. The supervisor signaled only
the leader's group, so the compiler or native worker could continue
after rejection. The interrupted measurements are excluded. A separate
interruption at the reporting cutoff was operator initiated.

A host regression starts a worker in its own group, keeps it in the
monitored session and makes it ignore SIGTERM. Two cases failed before
the fix. One still had a live worker after a device rejection. The
other accepted a successful leader exit while its worker was active.
Both now pass. The guard enumerates live session members and checks
their session again after opening each PID descriptor. It waits for
termination and escalates only within that session. Idle classification,
memory budgets and the two bracketing samples are unchanged. The
launcher requires Linux procfs and PID descriptors. A process that
intentionally creates a new session lies beyond this ownership check.

`pytest -q tests/python/test_guard.py` moved from four passes and two
failures to six passes. The offline reader binds each of the four
earlier acquisition commits to the exact original guard digest. Changing
both the header and the associated capture to a new revision while
retaining that digest is rejected. This is a host cleanup and archive
integrity check. The W4 timing interruption and native safety findings
remain open.

**D78 change check.** An isolated worktree at d5522b0 with D77 and
D78 sources and a fresh build passed `scripts/check.sh`. The code
matched the submitted files. Lit passed 32 tests and CTest passed 38.
Pytest passed 392 tests in 1306.28 seconds and skipped the optional
checkpoint case. Lint and formatting passed. The optimized self-test
and inventory also passed. This run used device 3 only for correctness.

## Cutoff summary

The requested cutoff stops further experiments and implementation.
This report-only revision packages the measurements already closed.
The last code revision is recorded on the first line of [check.log](check.log).
[env.txt](env.txt) describes the isolated check. Each experiment retains
its own native revision and device. The [progress ledger](results/ledger.json)
is a verified snapshot with its original sources. It cannot authorize a
release. The [supplement](results/calls-951b7f1/supplement) is separate
from the archived 8f61210 gate failure.

### What the completed measurements establish

| Question | Measured outcome and limits |
|---|---|
| 1. Address, readiness and executor | At 8f61210 the W1/W5 view study retained 30 traces. D1 changed K ranges and publication dependencies. 120 of 9,216 Down observations preceded the final prepublication mark for the entire row. D2 changed physical H offsets, pitch and the aligned panel mapping. The reader verified real accesses and output identities. The 43 named probes and 13 late checks include missing dependencies, inconsistent source/layout, eligibility and opcode failures in the compiler suffix. D3 and D4 were repeated at 951b7f1 below. Readiness marks alone cannot certify visibility. |
| 2. Prices and placement | At 8f61210 C1, C2 and C3 changed 3/1,512, 0/4,760 and 358/2,432 routed initial owners. Provider and preissue changes invalidate table prices. Missing service is rejected. The shared-only 24-key W5 intervention changed 44,448/95,550 initial routed owners across rotations. Shared rotation was constant. The geometric mean proxy/actual latency ratio was 1.00544 with four gains and four losses outside the descriptive band. |
| 3. Residual at a known plan | At 951b7f1 the 71 regular keys gave F0/tuned SGLang Triton 2.102708, F1a/F0 1.113906, F1b/F1a 0.999276 and F2/F1b 1.057080. With both allocation matches and no final drift, 46 keys gave 2.169186, 1.094456, 0.998917 and 1.049146. F0 includes descriptor reads and dispatch. Different instructions, physical ordering, residency, phase overlap and launch geometry prevent additive attribution. |
| 4. Few-row path | The 26b0052 withdrawal observed all four masks in each of 18 full-layer arm comparisons. Against row8, replacing both phases in natural B=1 F1 reduced W1 by 2.58 µs with a register change and increased W4 by 40.23 µs at equal register count. No common gain was established. The historical L0 and L1 could be identical launches. The new standalone control has numerical and launch checks only. The largest conversion loss and automatic L5 retention are unmeasured. |
| 5. Historical losses | Two native R52 to R53 sessions reproduced 43/52 losses. Five were unstable, three below threshold and one confounded by drift. Zero were fully explained or certified fixed. All 52 lack a closed causal disposition. The 52-key Q/Q+migrate ratio of 1.12385 measures a CTA/lease opportunity. The warp evidence demonstrates a change in eligible executors without isolating a corresponding speedup. |
| 6. Acceptance | Implementation safety is **FAIL**. Strict G0 and performance promotion are **PARTIAL**. G1 and A3 are **BLOCKED**. Keep the existing Direct compute default without migration or borrowing. Its selection as the fastest safe strategy remains unproven. B would still need matched costs for page supply, migration, loans, handoff, shape and mode changes. |

### Additional evidence at 951b7f1

All entries here concern the clean native revision at seed 919 where
a seed is applicable. The clock and order populations overlap.
The independent reader is in the [cutoff packet instructions](experiments/README.md#cutoff-packet).

| Closed subset | Verified observation |
|---|---|
| W1 external and W5 internal | Self issued zero delegated feeds. Delegate issued 1,512/1,512 and 2,712/2,712 respectively. The two disjoint combine groups each completed and rejoined 432 W1 and 800 W5 items. Each workload preserved its input identity, route IDs and output digest. The fresh fixed-owner withdrawal did not run. |
| Physical order | W1, W2, W4 and W5 cover 40, 9, 9 and 30 mechanism keys, including captured bridges. Their 73, 15, 15 and 54 rotations had zero exact whole-layer WG sequence matches in either pair. The seven clock cases include W3 hot:8 B=1024, for 15 rotations with zero final drift flags. The separate full W3 order shard was interrupted. |
| Projection populations | All six prescribed inputs, 12 rotations, no final drift. These observations used the old shared loop body before D77. |
| W4 and W5 width sweeps | 60 points each. Entire width menus repeated for W4 row counts 31, 63, 64 and W5 counts 64, 65. One W4 point retained drift. No W5 point retained drift. Three other workload repeats were outside the cutoff. |
| Detector packet | Of 39 checks, 11 native and four controls returned findings. Native Dispatch racecheck reported 456 errors and the separately compiled native Expert reported 653 errors and 56 warnings. The expected verifier rejection is retained. The four-version comparison at c269e11 is a separate study. |

**Deviations and exclusions.** The complete window inventory corrects
the interim count of three worker interruptions to four. It also records
one idle timeout and three failed qualification windows. The operator
stopped the in-progress 951b7f1 typed and W3 order runs and f2db639
qualification at the cutoff. Their monitor records end in interruption.
No partial timing or incomplete protocol contributes to any table.
Queued fixed, contracts, shared, dispatch-cross and release studies were
stopped. The prior W4 OOM remains a failed measurement. The 240 keys
from the other four workloads, the historical 52 and the 71 mechanisms
cannot replace either complete 300-key matrix. No evidence from distinct
revisions has been spliced into a passing packet.

The D61 recovery procedure preserves 15 earlier files at d5522b0 with
per-file SHA-256 verification. These include the seed 919 action data,
W4 and W5 single-row withdrawals, two earlier ceiling studies and their
admission catalog. Local results contain 167 files totaling 19,971,281
bytes. The largest is 995,692 bytes. The self-test, inventory, historical
negative gate and supplemental reader work directly on local results.
The G0 and G1 invocations against the progress directory both exit 2 on
missing formal suites. The earlier complete negative G0 reconstruction
fails at missing admission nodes. No automatic fallback or benchmark
winner was introduced in this handoff.

**A3 boundary.** Retain the local source identity of each valid token
and slot, its grouped row, view version and publication interval,
supply permissions, last-reader return, frame and ticket ownership,
workspace and local drain. Future rank identity, remote visibility,
credits, returns and global termination remain contract requirements.
No EP protocol or new serving backend was added.

### Final clean check for this handoff

Code revision `3e9ec6feb631df2f6472f09638116dc6bbf94a45` was checked
in an independent detached worktree with no build directory, a separate
interpreter and fresh caches. The checkout was clean before and after
the check. Device 3 was used for correctness. The commands were
`git rev-parse HEAD`, `scripts/check.sh` and `scripts/env_report.sh`.
The [full check output](check.log) starts with the code revision.
The [environment record](env.txt) includes the native package and toolchain.

| Check | Result |
|---|---|
| Build and lit | PASS, 32/32 |
| CUDA CTest | PASS, 38/38 |
| Python and end-to-end | 392 passed in 1347.64 s. One optional test skipped because JQ_QWEN3_30B_A3B_PATH was unset |
| Ruff, Ruff formatting and clang-format | PASS |
| Optimized offline self-test and inventory with the final result set | PASS, 21 tasks, nine packages, 29 named tests and 43 contract probes |
| Supplemental reader and recovery | PASS, all 109 indexed historical members recovered and checked by SHA-256. The action, admission and four single-row inputs newly indexed here also passed their individual readers |
| Native safety and release gates | FAIL for the native detector packet. G0 and G1 remain unapproved |

The subsequent report commit changes only documentation, archived
observations and the check records. No experimental binary was built
from the report-only revision.
