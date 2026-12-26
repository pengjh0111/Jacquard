# M5.3 independent acceptance review

**Disposition, 2026-12-27.** Retain the published measurements and the EP1 fixed implementation as a reproducible reference. Keep strict G0 attribution and G1 acceptance open. The audit reproduces a decode gain, a large-batch regression and two classes of silent contract failure. It found no substitution of a different execution backend in the inspected production paths. The 300-point table supports a complete-layer comparison. It cannot prove that the compiler derives all dependencies or isolate the cost of an individual primitive.

This is a correction to the scope of the [original report](REPORT.md), particularly A07–10, A12 and A20. No production default, calibration, tolerance, framework installation, historical result or acceptance checkbox was changed. The original M5.3-D01 through D08 remain the implementation decisions. The recommendations below are review findings only.

## Basis and checks

Reviewed clean `faf75a60a5cab949eb9f08975f71e50793b05814`. Its compiler, library, runtime, Python, tests and benchmark code match the measured `20b3dfd7905f2ccedc4afd38d9ecb53889ddd622`. The comparison uses native `7043f769e26fe49626d0b33e9bd4ccf0764aa5ac`. The historical replay uses the M5.2 archives, including measurements at `8e0a91c4`. The workspace review inputs are external to this repository.

| Input | SHA-256 |
|---|---|
| Jacquard_Framework.md, design 1.1 | `6b423e89b79e7edc59c2f3cca4cfd8c71735af0080dce233875688e599e859f8` |
| Jacquard_TODO.md, implementation 1.1 | `29283c417ac168a08e30008fa2d6ca77b4e07e9cd70a7d33e96014ca116c4be8` |
| Jacquard_prompt_7.md, A-I | `f85a5fe9097ccdfe25a56843493d6e1efbe49853fa6dfb0b6ec7adffc2a1709e` |

The framework asks whether a real access determines a legal consumer and executor, how fast fixed execution can run, and which runtime decisions pay for themselves. A-I supplies fixed execution and causal controls. EP and new adaptive policies belong to A-II and B. Freezing migration in F1 is intentional. The review checks whether that decision has a visible cost and whether other decisions can be traced through Heddle.

The [repeat gate](review-check.log) on the review checkout passed 30 lit tests, 36 CUDA tests and 377 Python tests with one optional checkpoint skip. It was an incremental build. The separate [clean gate](check.log) remains pinned to the production revision. Pinned CUTLASS and LLVM revisions were `2c85f497` and `6dfe1677`. The new observations use H800, CUDA 12.8, driver 580.173.02 and Torch 2.8.0+cu128. Graph comparisons and the new timing retest used UUID `73c1a37e-d3c0-dc24-b81d-6a5563ebe677`. The independent shared experiment used `5b5e235a-09a2-fe8b-7754-916b7eb85976`. All time ratios compare methods on one device within each pair.

## Findings that block full acceptance

### 1. Unsupported IR can reach emission

[contracts.py](experiments/review/contracts.py) started from the ten native input modules and their captured target, device, policy, probes and calibration. With no schedule override, `jq-compile --dump-ir` reproduced the captured L0 `kernel.cu`, `runtime.bin` and `schedule.json` byte for byte in all ten cases. This checks that the experiment's explicit one-controller setting did not supply a hidden optimized plan.

The driver then perturbed snapshots 07–10 one field at a time and ran the remaining real `jq-opt` passes and emitter. It also tested schedule import and updates. Of 43 probes, 23 were rejected and 20 accepted. The accepted set includes legal control changes. **Fifteen IR changes left all four inspected outputs identical, including the manifest. Two changed only the manifest.** The [full records](results/review/contracts.json) give the edit, stage, diagnostic or changed files. Malformed IR was never launched. These are tests of intermediate compiler contracts. Ordinary frontend generation still supplies the expected operands, BF16 and layout.

| A-I requirement | Counterexample at the measured revision | Consequence |
|---|---|---|
| A06–07, storage, domain and index association | In W1 external, replace Up input `@x` with `@out`, change slots from pairs to tokens, change X or hidden BF16 to F16, or drop Down from the plan lines. All five compile identically. | Malformed operands, types and domain can be ignored. The emitted BF16 program does not demonstrate F16 support. |
| A07, physical layout | Change the W13 interleave group from 8 to 4 after layout. Only the manifest group changes. | `python/jacquard/packer.py` rearranges rows according to that group. The device code remains unchanged. A downstream pass could create incorrect results. `GraphLayout.cpp` constrains the original frontend path. No release error is inferred from this mutation. |
| A08, complete required edges | Delete W1 `valid_pairs` or the plan-to-Down edge. On W5 internal delete `shared_rows`, `valid_tokens` or `router_units`, change selection k from 6 to 5, or remove shared from the final combine. All seven produce identical files. | The template still implements the original behavior. Several dependencies are insufficiently verified and cannot independently control execution. |
| A09–10, execution eligibility | Remove chain eligibility from the first group, change a lease split to zero or change the token chain T to F16. All three compile identically. Remove the feed opcode and only the manifest changes. | Mode masks, split, dtype and feed bindings do not consistently constrain the generator. A declaration and the actual execution plan can disagree. |

Some safeguards are real. Removing the routed hidden producer fails with `missing hidden producer for routed Down`. Corrupting grouped mapping, record stride, slot association, reduction order, W13 predecessor, full arrival count, initial phase, chain opcode, dispatch, bands or feed offset also fails. Old schedule schema, unsupported strategy, illegal direct migration and a missing packed price encoded as zero are rejected. The rejection coverage does not close the accepted cases above.

The break is visible in [Tile.cpp](../../compiler/lib/Dialect/Tile/Tile.cpp), [TileEvents](../../compiler/lib/Transforms/TileEvents.cpp), [TileDecompose](../../compiler/lib/Transforms/TileDecompose.cpp) and [TileToWarp](../../compiler/lib/Transforms/TileToWarp.cpp). Map, pitch, version and selected effects are checked. The symbolic writer map creates several dependency kinds. The lowering loop at TileToWarp lines 175–211 specifically binds `expert_rows` and constructs the routed/shared projection lines. Other edges have no corresponding completeness check there. [WarpWorkers](../../compiler/lib/Transforms/WarpWorkers.cpp) creates opcodes by cost index. [WarpToSched](../../compiler/lib/Transforms/WarpToSched.cpp) binds chain shape and supply, validates stride and bands, then derives much of the kernel from Capabilities. [ObjectEmitter](../../compiler/lib/Emit/ObjectEmitter.cpp) consumes that configuration. The disagreement should fail before emission wherever the intermediate representation cannot drive the actual implementation.

### 2. The two IR experiments prove different things

* **Dependence.** [access.py](experiments/mutations/access.py) changes serialized `jq.capabilities` at snapshot 07. It switches `compile.hidden` between full and slice or `runtime.ablation.strategy` between auto and stream. It leaves the typed read interval and its mathematical cuts unchanged. W1 and W5 really show 27 → 324 and 50 → 1,079 publication keys. Stream removes 27 and 49 pack completions. This validates the scope and source switches. The requested independent positive experiment changing an actual View interval or layout and deriving the new coverage or addresses remains open.
* **Cooperation.** The typed supply change at snapshot 08 really changes the feed table and the trace from zero delegated tasks to 1,512 and 2,766. Arithmetic and checked work are preserved. Renaming intermediates and reordering declarations also have positive evidence. This validates the supply binding for the tested cases. It does not establish that every mode mask constrains worker eligibility or that prices follow a provider change.
* **Readiness.** `HiddenReady` uses actual K pages and bitmap publication after the final part. The archived CPU replay reduces distinct predecessor leases for 119,744 of 309,464 routed Down leases. The W1 half-read requires six merged bands on its own half. [Dispatch](../../lib/jq/l2/ctrl/dispatch.cuh) still tests the union across blocks of a lease. A ready unit can wait for an unrelated unit. The per-block control has mixed results. Neither per-page progress nor complete elimination of this delay is established. The measured full/sliced ratios of 0.9986 and 1.0068 do not establish a portable layer gain.

### 3. Pricing and forced updates fail the strict rejection rule

[RuntimeTables.cpp](../../compiler/lib/Support/RuntimeTables.cpp) has separate dense and resident Up prices. That fix is useful. Three remaining mismatches qualify the A12 and M5.3-D05 claims.

1. **Missing service.** For W1 external at depth 3, setting `runtime.pool.preissue.depth=2` fails during full compilation. Packed service key `64_3_2_128_1_1_0_1_0_1` is absent. `jq-compile --runtime-only` accepts the same change. [Engine.set_runtime_schedule](../../python/jacquard/runtime.py) uses this interface. A fresh Engine accepted the update, changed device table index 36 and retained every price, including packed 967. See [public updates](results/review/update.jsonl.gz). The audit read back the table without launching a modified layer. This is silent reuse of a stale price under a different execution setting.
2. **Provider.** Force all W2 internal providers from delegate to self. Both the compiler and the public runtime update change only `feed` among the runtime tables. Packed remains 1,102. Its original delegate calibration cell is 1,102 and the self cell is 1,151.25. The latter is a service input, not a measured layer time. [ChooseCapabilities.cpp](../../compiler/lib/Transforms/ChooseCapabilities.cpp) lines 687–710 rebuild predictions without replacing the emitted price tables. The runtime-only path patches and validates the existing schedule. Freezing prices in an isolated grid is a useful control. The public API has no equivalent distinction between that diagnostic and a newly priced schedule.
3. **Provider selection and shared work.** The initial supplier comparison at lines 213–230 uses gather source 0 for Up. The resulting routed strategy on all 300 archived default points uses packed TokenM 128, with 225 self and 75 delegated plan entries counted by point. Later dense pricing does not revisit that supplier comparison. In addition, shared execution uses a different variant from the one charged below. A speed gain from reselecting suppliers remains unmeasured.

The compiler should reject updates lacking a complete matching price or regenerate all affected tables from an authorized calibration. Diagnostics that intentionally hold prices constant need an isolated interface. Tightening only a Python wrapper would leave the compiler path inconsistent.

### 4. Shared pricing changes actual assignment

[Bootstrap::sharedPrice and create](../../lib/jq/l2/ctrl/bootstrap.cuh) read `c.byCount[c.valid]`. For W5 this is the routed packed TokenM price. The shared lease is created with `sharedWidth=32` and stream strategy. [Expert::supplyPage](../../lib/jq/l2/ctrl/expert.cuh) uses gather with dense row indices for shared Up and dense shared hidden for Down. The observed cost fields for Up/Down are 32,184/43,829. Applying the corresponding row32 table gives 29,451/31,032. These are modeled prices. The mismatch predates the fixed default.

[shared.py](experiments/review/shared.py) uses one temporary cubin per entry, with a read-only 24-byte service record. Both arms read that same location. Only its service values change. The first arm reproduces native initial owners and costs on layer zero. The second uses row32. The driver checks equal logical cuts, plan validity, oracle agreement and equality of both outputs across rotating layers before timing. The measurement uses graph ABBA over W5 × four routes × B=1/4/16/64/256/1024, seed 7301. The [24 raw pairs](results/review/shared.jsonl.gz) have no residual round drift above 3%.

**17,690 of 69,386 logged leases changed initial owner** on layer zero. The changed leases are routed because the shared round-robin owners stay fixed. Geometric mean time with the routed price divided by time with the row32 price was 1.01050. The extremes were 0.91141 at zipf:1.2 B=64 and 1.07635 at zipf:1.2 B=1024. The pricing bug changes placement. Its repair has no demonstrated uniform speed benefit. The probe shares an extra load across both arms and does not establish the speed of a final production implementation.

### 5. Execution and fallback audit

The reviewed entry chain runs from `python/jacquard/{driver,prepare,runtime}.py` through the Torch op to `runtime/csrc/{engine.cpp,launch.cpp,residency.cu}`. The CPU reference and external libraries are used for import, tests or isolated comparisons. Candidate pruning and probe batch subdivision in the compiler do not execute an alternative layer. F0's descriptor suffix appears only in the experiment. Direct and queue share the same dispatch, page and numerical implementation. No change to controller count, per-model dispatch, reintroduction of the old dialect keys, failure-triggered backend switch, split helper kernel or global phase barrier was identified in the inspected paths.

* The archived [node trace](results/nodes.json) observes ten replays per production entry, 100 `jq_moe` nodes and no other kernel, copy or memset inside the marked windows. External B=4 and internal B=16 were sampled. This is narrower than a per-node trace at all 300 points.
* [bench/compare/worker.py](../../bench/compare/worker.py) does time eager calls on a capture exception. It marks them `graph=False`. Every ranked release measurement inspected used a graph. The review retest rejects any non-graph timing. The old compiler is invoked only by a separate baseline interpreter.
* The archived [vLLM smoke](results/vllm.json) has 48 JQ hits, 44 graph nodes and zero hits with the plugin disabled. Gate is external and weights are synthetic. The original greedy divergence remains disclosed. This review did not rerun the service or infer real-checkpoint throughput from those hits.
* The accepted invalid IR and stale prices above violate the fail-early requirement even with a single fused backend. The multi-block wait is an explicit conservative protocol. It can cost time without constituting a backend substitution.
* Inherited [Expert::run](../../lib/jq/l2/ctrl/expert.cuh) lines 637–644 use `threadIdx.x % Threads >= warpSize` in a noncollective round. One warp retains the primary claim. Other warps can use only the bounded combine/control lending mask. The split also restricts the kind of work, beyond electing a leader. That is in tension with the capability-only rule. It does not give each warp a permanent role. Borrowing is disabled in the fixed default. A19 should show the same safety and progress constraints using explicit eligibility before claiming fully plan-derived independent warp assignment.

## Does the published comparison hold?

### Independent reconstruction and release-input checks

[verify.py](experiments/review/verify.py) reads the original compressed records independently of the publication reducer. It checks the Cartesian key set, admission at uniform 8/64, per-point exclusions, graph flags, versions of the two JQ checkouts, layers, device, routing boundary, trial count, drift flags, selected peer, reported p10/median/p90 and both ratios against the CSV. The original rebuild also reproduced the CSV unchanged.

The 409 attempts include 109 retries. All 818 recorded vLLM Triton and SGLang Triton configurations match the checked-in H800 tuning tables by E, intermediate dimension N and B. The fastest admitted peers were SGLang Triton 0.5.5 on 257 keys, SGLang triton-kernels on 24 and vLLM Triton 0.11.0 on 19. The second SGLang implementation uses its native path and has a distinct W5 admission exclusion. The framework wrapper passes the tuned configurations under the override context. Full kernel-internal tuning traces were available only on the profiled subset. The `torch-grouped` failures at W5 natural B=64 and 700 were excluded. W5 peers include their sequential shared MLP inside the compared boundary.

[Tensor hashes](results/review/inputs.json.gz) cover 300 input files and 12 weight files in the available seed 7301 cache. All 90 required files in the independent tail cache match by tensor shape, dtype and content. All 15 W4 hot:8 inputs reproduce the uniform X, IDs and weights exactly. These are hashes taken during review. They cannot retroactively prove file identity at the original capture time. External inputs use uniform slot weights 1/k, so timing on them alone cannot detect every slot-weight permutation.

The original admission checks inspect layer zero outside capture. To test the full release boundary, [graphs.py](experiments/review/graphs.py) captured two passes over the rotating layers and replayed twice in isolated native environments. It compared repeated native outputs, saved the winning external implementation's first pass from the second replay and applied the unchanged router and result oracles to every layer. For natural inputs the reference uses the method's own valid IDs and weights. External inputs use the identical supplied tensors. A separate plan run per layer expanded each lease into unit records and verified coverage with each revision's `plancheck`. Domain hashes include page K, projection, expert, unit, K interval, part, number of parts, block count, width, states, token rows and strategy. This check is independent of how leases are grouped. It does not reconstruct physical warp order.

| Observed on release seed 7301 | Result |
|---|---|
| Keys and independent layer instances | 300 keys, 608 layers per method, 1,824 output checks |
| Router legality and oracle | All checked tokens passed, with no tolerance changes. Maximum absolute error 0.015625 old, 0.015625 new, 0.03125 peer |
| Internal JQ IDs and weights | Equal between revisions on every checked internal layer |
| Equal unit domain | 565/565 bit-identical JQ outputs, 323 with maximum two parts and 242 with one |
| Different unit domain | All 43 had different unit counts and different output bits within tolerance. W1 contributed 16, W3 21 and W5 6. Maximum parts changed from two to one on 37. Six W5 layers retained a maximum of two despite changed work |

The original seed 919 comparison of layer zero had a different denominator. The 43 differences above are consistent with changed grouping. An observed lack of mismatches in the comparable subset does not prove correctness for arbitrary schedules or malformed IR. Raw checks and artifact hashes are in [graph-final](results/review/graph-final.jsonl.gz), [graph-base](results/review/graph-base.jsonl.gz), [SGLang](results/review/graph-sglang.jsonl.gz), [vLLM](results/review/graph-vllm.jsonl.gz), [old cuts](results/review/cuts-base.jsonl.gz) and [new cuts](results/review/cuts-final.jsonl.gz).

### Performance and sensitivity

Ratios are geometric means of point medians. Old/new above one favors the new implementation. Peer/new below one favors the peer. The regression count uses new **time** greater than 1.03 times old time. The 3% band is descriptive.

| Release subset | Keys | Old/new | New slower by more than 3% |
|---|---:|---:|---:|
| B=1–4 | 80 | 1.215685 | 0 |
| B=8 | 20 | 1.255430 | 0 |
| B=16–256 | 140 | 1.128707 | 18 |
| B=512–1024 | 60 | 0.975106 | 34 |
| Natural, gate included | 75 | 1.163782 | 7 |
| External routing | 225 | 1.113732 | 45 |
| All | 300 | 1.126039 | 52 |

| Sensitivity | Keys | Old/new | Best peer/new |
|---|---:|---:|---:|
| Published last attempts | 300 | 1.126039 | 0.469100 |
| First attempts only | 300 | 1.125848 | 0.469046 |
| No final drift on any method | 198 | 1.113043 | 0.486843 |
| Neither JQ revision nor winner flagged | 285 | 1.123749 | 0.475696 |
| Same restriction, B≥512 | 58 | 0.972693 | 0.325254 |
| Remove duplicate W4 hot:8 | 285 | 1.123298 | 0.463264 |

The tuned SGLang Triton implementation alone gives 0.473191 versus JQ across all 300. The fastest admitted peer wins 300/300. Drift filtering and removal of duplicate W4 inputs do not reverse the headline improvement or erase the large-input risk. The original archive retains paired medians and pooled percentiles. It lacks the original individual CUDA event samples for recomputing all percentiles. The review therefore separates an independent re-ranking from a new timing run.

[retest.py](experiments/review/retest.py) measured the six starting points and three regression cases at seed 7301, plus six W1/W3 checks at fresh seed 15913. It uses the benchmark worker, separate native interpreters for old, new and SGLang, the same canonical states within a point, forward/reverse method order, two passes, five graph warmups and 50 timed events per round. The three v7 configurations share the new interpreter and use distinct schedule keys. [All samples and schedules](results/review/retest.jsonl.gz) are retained. The last attempts have no drift flags. Across nine repeated points the largest relative movement of either JQ median from the publication was 1.025%. This is a targeted timing retest. The all-key rerun above checks correctness only.

| Sample, time in µs | Seed | Tuned SGLang | Original | Direct default | Fixed queue | Queue with adaptive options |
|---|---:|---:|---:|---:|---:|---:|
| W1 natural B=1 | 7301 | 47.088 | 152.363 | 130.757 | 143.029 | 142.627 |
| W1 natural B=1024 | 7301 | 501.984 | 1,601.400 | 1,913.020 | 2,035.368 | 1,691.160 |
| W1 natural B=1024 | 15913 | 498.408 | 1,606.736 | 1,845.608 | 1,945.252 | 1,692.504 |
| W3 hot:8 B=1024 | 7301 | 415.124 | 1,655.076 | 2,063.896 | 2,110.064 | 1,692.416 |
| W3 hot:8 B=1024 | 15913 | 401.356 | 1,634.436 | 2,112.512 | 2,149.628 | 1,699.140 |
| W4 natural B=1024 | 7301 | 2,000.408 | 7,382.520 | 6,472.500 | 6,467.508 | 6,602.964 |
| W5 natural B=1024 | 7301 | 543.200 | 2,366.516 | 2,356.224 | 2,409.020 | 2,389.596 |

The largest published regression was W3 hot:8 B=1024, 1,660.688 → 2,067.200 µs, +24.48%. The retest preserves its direction on both seeds. Here the retest uses tuned SGLang Triton throughout. The original fastest peer for this key was the other SGLang implementation.

Changing `compile.dispatch` also sets the default scan limit, migration, borrowing and register mode in ChooseCapabilities. The fixed queue explicitly matches direct's scan 1, no migration, no borrowing and compute mode. The adaptive queue uses the compiled capacity and permits migration, borrowing and automatic modes. Permission does not prove a mode switch. In the archived [tail controls](results/tail.jsonl.gz) for B≥512, fixed queue/direct is 1.02483, protected/rotation 0.99657, queue migration off/on 1.05840 and direct/joint queue 1.03416. Direct versus queue has different resource records in 30/60 cases. Migration-only pairs match those resources. The results support a lost tail-balancing opportunity on some inputs. They do not assign the entire regression to direct dispatch, a mode change or a single synchronization cost. W4's direction also rules out a universal large-batch reversal.

## Attribution limits and acceptance by item

The [original implementation index](REPORT.md#implementation-and-experiment-index) gives each revision and driver. This table records the narrower acceptance supported by the audit. “Archive” means evidence inspected from the original experiments. New hardware tests are identified separately.

| Item | Disposition | Evidence and remaining condition |
|---|---|---|
| A33 | Supported | First code change `a1d6096`. The archived ten-entry normalization, installed keys, cache and negative tests agree with the rerun gate. |
| A01 | Supported with provenance limit | Native `7043f76` and `20b3dfd`. New tensor hashes, full graph replay and nine repeated release points. Original timing records cannot prove every input hash retrospectively. |
| A02 | Supported for steady state | [Regions](results/regions.json), [peer](results/peer.jsonl.gz), new winner outputs, separate single tuned opponent. Four off-grid G0 lengths are untuned. Uniform cold-start coverage and complete per-node traces remain unavailable. |
| A03 | Diagnostic, partial | `c62a7e1`, [run_arms](experiments/arms/run_arms.py). F0 captures descriptors in a separate real invocation, reads a suffix, executes all arithmetic and checks every layer. Capture includes a whole layer. Upload is separate. Canonical lease comparison uses layer zero. |
| A04 | Implemented, partial attribution | [Arms](results/arms.jsonl.gz). F1/F2 use shared primitives and event logic. Matched records cover 44/71 pairs or 38/71 triples. Exact per-unit WG order, each address, equal compiled resources everywhere and the strongest specialization per key remain open. |
| A05 | Diagnostic, partial | [F1 gaps](results/F1-gaps.jsonl.gz), R/F2 gaps, handoff and pressure. Instrumentation captures overlapping observations on separate runs. No isolated additive cost for every stall or complete epoch-to-page causal trace. |
| A06 | Implemented subset | `c0ffa2d`, pair stride, repeated slot identity, valid prefixes, shared and invalid slots. Graph checks pass. The malformed operand and selection probes weaken the compiler guarantee. |
| A07 | Open, P0 | The fixed-pitch zero-offset subset serves generated MoE. Address, alias, layout, version and record coherence require stronger verification. The interleave mutation can change packing alone. |
| A08 | Partial, P0 | [Coverage](results/coverage.json), [segments](results/segments.jsonl.gz), [units](results/units.jsonl.gz). Exact routed K bands are live. Several required edge deletions still pass. Multi-block retirement and waiting can hide eligible units. |
| A09 | Partial, P0 | `2bdeceb`, registry handoffs, full/empty and phase checks, negative lit tests. Missing feed binding and conflicting dtype/eligibility still pass. A complete last-reader and progress proof cannot be inferred from the tests. |
| A10 | Partial, P0 | Real typed supply mutation and actual executor change. The data controls modify serialized scope and source. Restore independent View-driven coverage and address tests, and check the accepted Warp edits. |
| A11 | Probe only | [Few](results/few.jsonl.gz) covers full-K standalone projections. [Dot](results/dot.jsonl.gz) uses a different in-pipe vector reduction. A hot standalone GEMV gain is unproven for the same algorithm in both complete executors. |
| A12 | Partial, P0 | `f0ce49d`, source prices, panels, variants and new W5 owner evidence. Forced pair uses one frame, no split and zero fixed/merge terms. Provider and shared charges still disagree with execution. |
| A13 | Measured with confounders | The independent historical join by lease ID and actual CTA yields 22,621/26,470 same-executor split tiles across 60 points. Initial owners give 22,873. W1 B=32/64 controls are present. Cyclic placement also changes locality. Same CTA alone cannot prove two-WG overlap. |
| A14 | Correctness supported for tested paths | `de0b953`, LastArrival and CombineUnit tests, 96-column tail and 64/128 acknowledgements, new graph outputs. Separate net gains for every acknowledgement and ticket change remain unisolated. |
| A15 | Resource checks supported, specialization partial | [Hotspots](results/hotspots.json), [storage](results/storage.jsonl.gz) and native residency checks. No stack or spill on the ten release artifacts. Restricted resident storage remains an experiment. Envelope changes preclude pure dispatch attribution on some keys. |
| A16 | Probe only | Opening prefixes omit work. Only [early](results/early.jsonl.gz) tests the complete path. No consistent gain for earlier issue was established. Do not derive layer time from independent prefix differences. |
| A17 | Implemented with tradeoff | `52efe58`, first-request rotation and the 48-unit D2/D3 tests support reusing the low run after head retirement. B-first completion can still wait for A. Ordered reclamation remains. Smaller calls benefit more consistently. |
| A18 | Partial | Direct intervals exist. [Pressure](results/pressure.jsonl.gz) and [variants](results/variants.jsonl.gz) test the hint and cursor. Neither was promoted. Lock, feed and progress observations are instrumented and do not identify every lost opportunity. |
| A19 | Partial | [Cooperation](results/cooperation.jsonl.gz) and [grid](results/grid.jsonl.gz) vary supply and capacity. Some comparisons freeze prices or change registers. Resolve the ordinal lending guard and demonstrate sustained independent service under a validated plan. |
| A20 | Reproducible fixed reference, strict G1 open | Release re-ranking, new 608-layer checks and targeted timing agree. Stable large regressions, pricing, IR completeness and incomplete equivalent-resource comparisons prevent unconditional acceptance. |

Two additional comparison limits matter.

* [sweep/trials.py](experiments/sweep/trials.py) compares a reduced lease key. It omits fields such as part, strategy and token rows. Fourteen of 30 forced-split pairs and ten of 30 no-split pairs keep the same comparison key. A requested change does not by itself prove the mechanism changed. Count actual exposure and compare full unit domains separately.
* [arms/run_arms.py](experiments/arms/run_arms.py) compares records in lease ID order. The recorded executor is a CTA. Allowed hardware interleavings and row append order can differ. Equal kernel manifest entries do not imply identical SASS or identical pressure. G0 measures an earlier implementation. The final fixed plan also changes readiness, prices, window rotation and sometimes cuts.

### Answers to the four research questions

1. **Common path.** On 67 tuned G0 comparisons, geometric mean F0/SGLang Triton is 2.23656. They are complete layers measured separately on the same device. Descriptor reads, packing, dependencies, exit and other fused work remain. The arithmetic-only gap is unidentified.
2. **Construction, acquisition and handoff.** Across 71 ordinary seed 919 pairs F1/F0 is 1.11200 and F2/F1 is 1.06203. On the 38 matching manifest triples they are 1.10742 and 1.06306. On the 44 matching F1/F2 records F2/F1 is 1.06819. Different F1 trials are used. The 26 derived external points stay separate. These ratios include code generation and live versus precomputed data access. No subtraction of per-group timestamp medians gives the layer cost of handoff.
3. **What changed execution and helped.** Supply binding changes actual feeders. Band scope changes publication and wait targets. Packing changes address source. A gain attributable to a typed View read-set change remains unproven. Direct ownership and low-window reuse have independent whole-layer support on parts of the grid, with adverse cases above. Lost migration opportunities are visible on large calls.
4. **Handoff.** First reject incoherent Views and missing edges, enforce a single executable eligibility and binding contract, and make price updates coherent across compile and runtime. Then replay the two independent typed mutations and rerun resource-matched fixed controls on the regression keys with frozen cuts. Before A-II treats this as a validated interface, extend `(t,j)` with source identity and prove remote visibility, return credit, last use and distributed termination. EP2/4/8, a second device class and real checkpoint serving remain unverified here. B still needs paired held-out tests of which decisions merit online variation. Hardware DRAM, L2 and instruction-cache causes remain unmeasured under [counter restrictions](results/counters.txt).

## Reproduction

From the report checkout, Python 3.10+ and NumPy suffice for both offline commands. Leave assertions enabled.

```bash
bash reports/m5.3/experiments/review/run.sh verify
bash reports/m5.3/experiments/rebuild.sh
```

For a new observation, follow [native installation and command order](experiments/README.md). Use clean `base` and `final` worktrees with separate native editable environments, their L0 production captures from the before/after oracle commands, the seed 7301 cache from release and a separately generated tail cache. Use one idle device at a time. The graph and retest verification below intentionally checks the original release UUID. Hardware reruns on other devices must be reported separately. The independent shared experiment used device 3 on the study host. The diagnostic wrapper never installs packages or modifies either worktree.

```bash
export LAB=/scratch/jacquard53
export JQ_CACHE="$LAB/inputs" TAIL_CACHE="$LAB/tail-data"
export OUT="$LAB/review" CUDA_VISIBLE_DEVICES=0
export SGLANG_PYTHON=/workspace/llm-stack/envs/sglang/bin/python
export VLLM_PYTHON=/workspace/llm-stack/envs/vllm/bin/python
review=reports/m5.3/experiments/review/run.sh
bash "$review" contracts
bash "$review" update
bash "$review" inputs
bash "$review" graphs
bash "$review" retest
CUDA_VISIBLE_DEVICES=3 bash "$review" shared
bash "$review" verify "$OUT"
```

Use a fresh absolute OUT outside the repository. Override `ORIGINAL_TREE`, `FINAL_TREE`, `ORIGINAL_PYTHON`, `FINAL_PYTHON`, `PREVIOUS` and `FINAL_CAPTURE` for other scratch names. The graph worker emits intermediate .pt outputs to scratch only. The archived [review results](results/review/) contain JSON and compressed JSON records. Scratch paths ending in `review53/driver` refer to the scripts now under [experiments/review](experiments/review/). The review is one report-only change. The gate above, Python lint and format, shell syntax, exact compiler probe rerun and both offline reconstructions cover it.
