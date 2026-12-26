# M5.3 • Heddle IR and single-device BF16 execution

> **Acceptance correction, 2026-12-27.** The [independent review](REVIEW.md) confirms the published complete-layer ranking and large-input regressions. Strict G0 attribution and G1 acceptance remain open. Several invalid intermediate declarations reach emission, the access experiment changes schedule scope, and runtime updates can reuse stale prices. See the [reproduction commands](REVIEW.md#reproduction) and [new evidence](results/review/).

## Summary

The v7 fixed default reduced geometric mean latency by **11.19%** versus clean 7043f76 across 300 same-session graph comparisons. Old / new was **1.1260**. All 100 inputs at B≤8 improved by more than 3%. The 60 large inputs had old / new **0.9751**. The largest single regression was **24.48%**. The best eligible peer still won 300/300. New / peer was **2.1317**. [Release results](#wp8-release-comparison) and [per-key table](results/release.csv) include exclusions and drift.

F0 replay still took 2.2366 times the tuned SGLang time on 67 comparable complete layers. Live construction and general acquisition have measurable costs, with F1 / F0 1.1120 and F2 / F1 1.0620. This leaves a large common-path gap. Two independent IR mutations changed actual readiness and actual feed execution. Neither mutation alone closes the gap. Rotation improves overlap and small inputs, while paired migration experiments explain part of the large-input risk.

The delivered scope is one SM90-class device running BF16. The clean gate, 300-key oracle, graph-node counts and installed synthetic vLLM smoke passed at their stated boundaries. A greedy tie changed one continuation. EP, a second device class, a real checkpoint service evaluation and a new online policy remain outside these results.

## Scope and working record

The starting main was clean at 7043f769e26fe49626d0b33e9bd4ccf0764aa5ac, identical to the reference. The M5.2 measurement revision was 8e0a91c4. This study holds the layer boundary at one cooperative persistent EP1 launch. A fixed rule still consumes this invocation's rows and cuts. The experiment separates the costs of producing descriptors, acquiring work and executing the common computation. Remote progress belongs to A-II and adaptive policy to B.

Measurements use an NVIDIA H800, UUID 73c1a37e-d3c0-dc24-b81d-6a5563ebe677, driver 580.173.02, CUDA 12.8 and PyTorch 2.8.0+cu128. The release and the original G0 trials run on device 0. The window, queue, few-row, storage and opening experiments also use isolated pairs on devices 2 or 3. Their files identify each UUID. Ratios never mix devices within a pair. All times below are microseconds per layer unless stated. Independent launches provide independent evidence. The first two timing pairs below have different binaries and F1 measurements.

| Package | Delivered and evidence | Remaining condition or next comparison |
|---|---|---|
| WP0 A33 | 7043f76 → a1d6096. Fresh installs, ten entry points, normalized dump and disassembly comparison, read-only cache miss and subsequent hit. See heddle and oracle files. | Proceeded to the four arms. |
| WP1 A01–02 | Native R and R-fixed, matched SGLang 0.5.5 admission and 71 paired graph trials, seed 919. See baseline and peer. | The W4 hot:8 generator also covers all eight experts. |
| WP1 A03–04 | c62a7e1. Direct interval specialization in Dispatch, diagnostic F0 descriptor capture and F1/F2 logical plan equality in experiments/arms. | Unequal registers and legal concurrent interleavings limit attribution. |
| WP1 A05 | 60 observations each for R, F1 and F2, with perturbation and boundary records in the core and gaps files. | See G0 and timeline limitations. |
| WP2 A06–08 | Record stride, grouped views, hidden band publication and range acquire. CPU reconstruction in coverage. | 110 full/slice pairs on c0ffa2d. Multi-unit readiness remains conservative. |
| WP3 A09–10 | 2bdeceb. Shape and supply contracts, emitted constants, execution proof in W1/W5-access and W1/W5-mutation. | The primitive internals remain hand-written. |
| WP4 A11–12 | f0ce49d. Price the actual source. Projection, full-layer and sharing controls in few, dot, shape, variants and panels. | Keep the original arithmetic primitive. |
| WP5 A13–15 | de0b953. Last arrival and panel tests. Measure splits and storage independently. | Retain the unrestricted plan envelope. |
| WP6 A16–17 | 52efe58. Opening, early and window trials and low-run recycling. | Ordered retirement remains. |
| WP7 A18–19 | c62a7e1 and f0ce49d experimental builds. See pressure, variants, cooperation and grid. | Keep the legal general mechanism. No hint or increment adopted. |
| WP8 A20 | 20b3dfd. Fixed direct intervals by default. See oracle-final, equality, executed, hotspots, memcheck and vllm. | See release and A-II handoff below. |

### Implementation and experiment index

The revision column identifies production code or the clean tree used to build an isolated control. The report commit contains the experiment drivers. Driver names are relative to experiments/ and use run.sh unless indicated. [Reproduction](experiments/README.md) supplies the environment, command arguments, dependencies and archive conventions. Results are under [results](results/). The last column gives the limits of each result.

| ID | Status and revision | Code or observable | Driver and records | Remaining condition |
|---|---|---|---|---|
| A33 | Implemented and checked, a1d6096 | TableGen, jq-lib-manifest, importer and registration | heddle, heddle-base/main and cache | Historical reports keep their native spellings |
| A01 | Frozen and rerun, 7043f76 | Dataset, JqMoEBlock, native Engine | oracle before, arms base, baseline | Synthetic inputs |
| A02 | Measured, 7043f76 and f0ce49d | compare.run.admit, framework prepare and native graph nodes | arms base, regions, peer and regions | Four off-grid lengths lack tuning |
| A03 | Diagnostic only, c62a7e1 | Frozen, capture, replay and canonical | arms fixed, arms | No guarantee of a particular eligible physical group's arrival order |
| A04 | Implemented and measured, c62a7e1 | Bootstrap::create and Dispatch::start | arms fixed, arms | 38 equal-resource keys |
| A05 | Measured, c62a7e1 and 20b3dfd | Pipe::run, Expert::chain, Dispatch::retire | arms/diagnose.sh, handoff, core and gaps | Group timestamps and co-occurrence, no additive stall accounting |
| A06 | Implemented and checked, c0ffa2d | GraphToTile, Plan, CsrPairs and Opening | tests/e2e, oracle, mutations | Valid prefix and local slots only |
| A07 | Implemented for existing layouts, c0ffa2d | ViewAttr, contract verifier, packed and indirect address maps | tests/lit/tile/views.mlir, mutations and access | Fixed-pitch and zero-offset subset |
| A08 | Implemented and measured, c0ffa2d and 20b3dfd | TileDecompose, TileToWarp and HiddenReady | coverage, sweep slice, units, segments | Production uses union across a lease. Per-block and counter variants are experiments |
| A09 | Implemented and checked, 2bdeceb | OpTraits, OpRegistry and WarpWorkers | tests/lit/warp, mutations | Existing collectives and independent warp tasks only |
| A10 | Implemented and measured, 2bdeceb | WarpToSched, ObjectEmitter and WorkQueues | mutations, W1/W5-mutation | Feed change verified, no performance claim from trace |
| A11 | Probed, c62a7e1 | Pipe, TokenM, vector projection and dot product | few, vector, sweep shape | Standalone GEMV and in-pipe dot differ. Neither promoted |
| A12 | Pricing fixed, f0ce49d | RuntimeTables, ChooseCapabilities and Expert::supplyPage | panels, sweep variants, mutations | Sharing and forced gather stay controls |
| A13 | Measured, c62a7e1 and 20b3dfd | Bootstrap::cuts, cyclic placement and LastArrival | sweep shape, split | Cyclic placements change locality. Retain legal split menu |
| A14 | Checked, de0b953 | CombineUnit, ordered FP32 reduction and winner tickets | tests/lib/test_combine_unit.cu and oracle | No change of arithmetic |
| A15 | Measured, 20b3dfd | ExpertStorage, launch SMEM and residency | storage, audit and hotspots | No automatic restriction of the resident menu |
| A16 | Probed, c62a7e1 and 20b3dfd | Opening, early expansion and double-bank departure | opening, historical opening, early and handoff | No reproducible early-issue gain |
| A17 | Implemented and measured, 52efe58 | Dispatch::firstRequest, PagePool and ordered retire | sweep variants, regression and handoff | Larger cases can regress |
| A18 | Direct intervals implemented, c62a7e1 | LocalSet, Ready::take and expand | pressure and sweep variants | Atomic hint and incremental cursor not promoted |
| A19 | Measured, f0ce49d | WorkQueues, feed eligibility and WGMMA drain | cooperation and grid | No general delegation gain. Two missing D3 pricing keys |
| A20 | Default implemented, 20b3dfd | ChooseCapabilities, runtime table, graph replay and serving | release, regression, tail, audit, nodes, safety and service | Late work, hardware attribution and checkpoint service remain open |

## WP0 • Freeze and naming

Use isolated native installs and distinct JQ_DIAG, XDG_CACHE_HOME and build directories per revision. Pass a common CACHE_CHECK, set PREVIOUS to the before directory in the second run, then invoke experiments/heddle/run.sh before and after at 7043f76 and a1d6096 respectively. This is the only spelling migration.

| Previous | Text and C++ namespace under heddle |
|---|---|
| jq_graph | dynamic_graph |
| jq_tile | tileview |
| jq_warp | warp |
| jq_sched | execplan |

The jq-* pass arguments, jq.* project attributes and Python API are unchanged. Context registration was limited to the project dialects and MLIR dependencies. All ten entries produced identical normalized input, ten snapshots per entry, schedule, manifest, device table, compile report, kernel source and cuobjdump instruction records. The two oracle runs cover 300 unique points each. Reusing an old artifact in read_only mode failed with the exact cache path. Installed primitive keys came from jq-lib-manifest. Negative lit cases also replace a weight provider key with the obsolete spelling.

## WP1 • Complete-layer controls and G0

Run experiments/arms/run.sh base on 7043f76 and experiments/arms/run.sh fixed on c62a7e1 with separate JQ_DIAG and common JQ_CACHE. Names in recorded scratch commands refer to the corresponding scripts under experiments. Each paired comparison uses two passes over independent weights, five graph warmups, 50 timed replays, ABBA and a single retry for over 3% drift. Columns with a slash are the two separate F1 trials.

| Workload | B | Tuned SGLang Triton | R | F0 | F1 | F2 |
|---|---:|---:|---:|---:|---:|---:|
| W1 natural | 1 | 47.42 | 151.60 | 115.18 | 138.21 / 137.77 | 148.09 |
| W1 natural | 16 | 290.68 | 735.33 | 534.36 | 614.77 / 611.60 | 668.28 |
| W1 natural | 64 | 404.01 | 775.05 | 637.00 | 708.05 / 706.32 | 768.33 |
| W4 natural | 1024 | 1934.76 | 7317.04 | 6787.66 | 6863.50 / 6861.33 | 7039.08 |
| W4 hot:8 | 1024 | 1926.34 | 6204.99 | 5952.16 | 5988.16 / 5985.98 | 6128.85 |
| W5 natural | 1024 | 543.96 | 2390.99 | 2093.71 | 2251.25 / 2247.86 | 2367.43 |

The 71 points cover the 60 requested mechanism points, six W3 points and five extra W1 sizes. Across them the geometric means F1/F0 and F2/F1 are 1.1120 and 1.0620. For B≤4 (22 points) they are 1.1629 and 1.0847. For B≥512 (14 points) they are 1.0575 and 1.0240. Neither pair has residual drift above 3%. The common path remains the primary question at large B. At small B descriptor construction and queue cost merit separate trials even though F0 still trails the tuned peer. These are complete-layer results. The gap does not identify an isolated projection speed.

F0 captures native prefix, counts, limits, goals, worker intervals and lease descriptors in an independent launch. A read-only suffix of the experimental runtime table is uploaded before replay. Capture timing includes that whole invocation. The precomputed input carries no H, partials, ready bits, results or writable plan log. The replay executes routing, packing, MMA, reductions and exit. F1 computes those descriptors on the device. Both dispatch directly within a unique static interval. F2 uses the general local set with the same initial ownership, phi=0, scan=1, compute mode, no migration or borrowing. All three use the same local work queues and completion protocol. R-fixed retains native scan. For every layer the driver checks the reference and exact equality of the three outputs including internal IDs and weights, then compares logical lease records and runs plancheck on layer zero. The frozen-external diagnostic uses layer zero's exact IDs and weights separately from the rotating internal comparison.

## WP2 • Coverage

Run experiments/coverage/run.sh on 7043f76. The CPU replay expands 448,032 routed Down units in 309,464 leases from the archived 300 logical plans, using their 64-channel K pages. Count each producer lease only once per consumer lease over all affected blocks. Intersecting half-open K ranges with channels reduces the distinct edge count from 19,698,918 to 11,739,142 (40.407%). Exactly 119,744 leases shrink. The additional raw and merged counts in coverage.json use different denominators. The CPU check independently enumerates elements. No device latency or event reduction is implied.

The v7 segment control packs two 16-bit counts in one device-scope acq_rel word, preserving the bank lifetime and allocated stride. The cut is floor(pages/2). A producer intersecting both segments adds a credit to each in the same atomic operation. A full consumer needs both. This proof needs at most two parts and fewer than 65,536 bands, checked before compiling. The native bit representation can describe every legal cut without counts for overlapping segments. In 55 verified pairs bitmap / segment was 1.00503, range 0.9515–1.0384. The W1, W4 and W5 means were 0.99866, 1.00121 and 1.01267. There is no clear uniform winner. Retain the more general bitmap. The extra arithmetic alternative exists only in experiments/segments.

## Deviations and limitations

The [follow-up contract audit](REVIEW.md#findings-that-block-full-acceptance) qualifies the A06–10 and A12 implementation claims below. It includes the W5 shared charge mismatch and the public runtime update reproducer. The [item-by-item dispositions](REVIEW.md#attribution-limits-and-acceptance-by-item) apply to the original implementation index.

* A03–05. The fixed comparisons preserve logical ownership and issuer order. Atomic row append order and the interleaving of eligible physical groups can still vary. The recorded resource tuples agree across all three builds on 38/71 points. The differences include compilation and saved descriptor reads. They cannot be interpreted as pure CPU-free dispatch or cross-chain idle costs.
* A08. A multi-block lease waits for the union of its readers. The first ready block cannot release unrelated unfinished blocks. This leaves possible head-of-line delay. No per-page advance is claimed.
* A06–10. The implementation handles compositions used by this layer. It does not implement arbitrary base offsets, strided aliases or a general-purpose View algebra. The data mutation changes the full versus sliced coverage contract at fixed actual mathematical cuts. The supply mutation changes the validated table while leaving arithmetic intact. Record append order is local to one invocation.
* A11–15. The standalone vector probe and in-pipe full-layer diagnostic have different vector reductions. The split placement experiment uses a cyclic map. It verifies placement explicitly, without selecting physical groups by ID. Some page, shape and supply combinations are excluded by pricing, resource or collective code generation checks. Restricted resident storage is experimental only.
* A16–19. Physical return remains ordered. The measured gap masks capture co-occurring failure observations and miss stalls without an observable software event. The prefetch interaction uses frozen prices. It does not supply a missing calibration. Early expansion, the queue hint, increment, dedicated supply and general automatic switching have no promotion evidence across the grid.
* A20. Some control cohorts run on different H800 UUIDs, always paired locally. No cross-device speed ratio or second hardware-class claim is made. Counter access was denied. The installed service smoke uses synthetic weights. One greedy decision diverged and no real checkpoint run was possible. No multi-rank or timing claim for service is made.

## G0 detail and decision criteria

The working split follows the revised framework. Keep the record identity through lowering, freeze legal rules and ownership before measuring dispatch, then evaluate the common numerical path. A fixed rule can still produce different work for different inputs. Changing counts never licenses changing the backend or using a measured winner for this call.

R / R-fixed was 1.0038 over 71 keys, 1.0268 for B≤4 and 0.9559 for B≥512. These comparisons jointly disable borrowing, migration and dynamic register mode selection. R / F1 was 1.0731 across sessions, including 0.9751 in the large stratum. For the 26 derived external cases F1 / F0 was 1.0947 and F2 / F1 was 1.0572. The 71-key G0 peer set includes four off-grid W1 lengths (30, 31, 46, 47) with untuned SGLang. Only 67 qualify for tuned-peer comparison. See the checks, source and configuration per method in peer.jsonl.gz. The eight-expert hot:8 case has no additional expert-subset contrast.

F0 / tuned SGLang was 2.23656 over the 67 tuned keys in separate trials on the same GPU. Even this diagnostic pays for replay input, local selection, synchronization, packing, reduction and exit. On the 38 keys with matched register, spill and stack observations F2 / F1 was 1.06306. Across the 71 cases the median layer capture took 747.488, the median combined upload 66.656 and the median descriptor suffix was 404,016 bytes. The first number includes computing a full result. Neither cost is included in F0. Hot R / R-fixed was 1.00118. In an additional hot layer-zero trial on one separate H800, F1 / F0 was 1.10962 and F2 / F1 was 1.06354 across the same 71 keys. On its 67 tuned keys F0 / SGLang was 2.21165, ranging from 1.3445 to 4.3970. Both arms and peer used layer zero. The timed ranges were disjoint. These hot runs and the rotating runs are separate cohorts, so the difference is not an isolated cache effect.

The production stamps, trace, plan and detailed probe are **different calls**. In the 60-point R/F1/F2 cohorts median ratios to plain were 1.0004/1.0001/1.0005 for stamps, 1.149/1.182/1.153 for plan, 1.035/1.033/1.029 for trace and 1.063/1.059/1.069 for timing. Each group leader's timing records use nanoseconds from the first CTA entry, paired locally by frame key and lease. ID 62 marks preissue, 74 the first full wait satisfied, 75 entry to the first math step, 76 drain, 77 the lease, 78 projection, transfer flag, expert and page count, 73 epilogue completion, 82 the sum path, 47 notification and 19 departure. The core reducer's routed_page field is an issue marker. The gaps reducer stores the first full observation in its samples. Never subtract one launch's marker from another launch's end.

For W1 natural B=1 the F1 timing invocation saw counts at 13.696, first routed issue 44.544, first math 55.136, last drain 124.800, last epilogue 129.216, last winning sum 137.888, notification 140.448 and exit 146.080. On one physical group a same-projection lease change had median gap 6.912 (56 transitions), including 2.976 median epilogue and 4.256 median remaining time to full. A change of projection had median gap 29.376 (157 transitions). These distributions overlap work on other groups and are not additive. At B=64 the 72 same-lease gaps had median 10.176. Each gaps file also gives separate shared/routed first math, held executor cycles, concurrent chain starts and a sample of correlated events per input. A leader represents an entire collective. No inference about hardware busy cycles follows from the held interval.

For the six initial cases experiments/regions profiles ten replays of a hot, single-layer graph using the installed SGLang 0.5.5 implementation. The tuning key uses the last W2 tensor dimension, 768 for W1, 14336 for W4 and 1408 for W5. At W1 B=1 the graph has logits 5.216, top-k 3.328, alignment 2.720, sorting 1.152, GateUp 19.712, activation 1.456, Down 11.776 and multiply/sum 1.504. At B=16 and 64 the two projection node medians were 188.159/94.367 and 254.990/132.607. W5 adds the sequential shared MLP nodes. Regions are native kernel spans in regions.json. In particular, the W4 natural GateUp profile alone reached 3610.367 on this separate trial, exceeding the rotating plain time. The profile cannot substitute for plain timing. Missing HBM, L2 and instruction-cache measurements remain unmeasured. The driver restricts profiling counters to administrators.

## Data and execution contracts

| Stage | W1 external uniform B=4 | W5 internal natural B=16 |
|---|---|---|
| Source and storage | dynamic_graph.moe_experts reads X, IDs and probabilities. The external record stride is Bmax × k. | dynamic_graph.moe_layer includes router_topk and shared weights. Internal unique top-k needs Bmax slots per expert. |
| TileView | Plan links IDs, weights and packed_x. W13 reads the token and interleaved weight blocks, writes grouped H. Down reads that H version and writes slot t·k+j. | Same routed relation plus dense shared_h and shared_out. The shared path reads the valid prefix just once. |
| Dependence | Local record construction, expert_rows publication, then token_row valid_pairs completion. | Shared Up precedes shared Down. The shared contribution participates in the final sum once. |
| Warp and ExecPlan | ChainShape and supply select the opcode, pool, participants and validated feed table. Config carries pairStride, bandWords and logStride. | The same handlers specialize shared input and addresses, with a full shared completion target. |
| Handler and output | packSelected, Expert::supplyPage, chain, LastArrival and combine. 1,512 chains. 27 packed experts. | 2,766 chains. 49 packed experts plus the dense stream. |
| Original → final | Original indexing was implicit, record capacity per expert was too small for repeated IDs, and hidden readiness counted the full producer set. | Original shared arithmetic remains. Relative order between unrelated routed and shared lease lines no longer creates a data edge. |

Trace these through frontend/importer.py, GraphToTile.cpp, TileEvents.cpp, TileToWarp.cpp, WarpWorkers.cpp, WarpToSched.cpp, ObjectEmitter.cpp, ctrl/{opening,bootstrap,dispatch,issue,expert}.cuh and route/combine_unit.cuh. The two mutation files per case include the relevant IR lines, generated constants, trace samples and negative diagnostic. The records use the original slot as source identity. q follows device append order within the expert. A valid prefix excludes padding, -1 has no row, and repeated valid expert IDs at different j retain separate weights and output slots. The combine loop reduces in slot order. The CPU reference and the serving router are outside the generated kernel.

The selected View subset is fixed-pitch, 16-byte aligned with zero base offset in element units. Physical dimensions, element type and layout live on the associated buffer. The plan, contract and combine verifiers constrain version, map, record source, write effect and pitch. Grouped activation packing allocates a distinct object and publishes its row count. TMA reads dense rows only up to the live count, with zero fill for the physical transfer tail. The symbolic edge is created once before decomposition. TileToWarp checks identity, coverage, channel dimensions and the selected scope. The compiler reserves bitmap words using the smallest legal output granularity. The actual number of producer bands comes from the selected tile. The device maps [page, stop) to [floor(page·rows/pages), ceil(stop·rows/pages)). This covers a producer straddling either K cut, independent of the order of arrivals.

After the last required FP32 part and activation store, fence.proxy.async.global and the named rendezvous precede a device acq_rel OR. Each word's release sequence carries earlier writers. A consumer acquires every required mask in every intersected block before reserving its window. Two-bank departure and generation wrap protect reuse. The W1 12-band, two-part counterexample needs six merged publications per half. Finishing bands 6–11 cannot satisfy the first half. The full-K target stays at 12. A separate CUDA test crosses word 64. For the full / sliced comparison, ratios were 0.9986 (F1) and 1.0068 (F2) over 55 matched keys each. This change establishes the access contract. A speed benefit is unresolved.

### WP3 mutations

From snapshot 07 the driver changes only hidden scope, or only auto source to indirect stream. It invokes jq-opt through TileToWarp, WarpWorkers, WarpToSched and EmitCuda again. Full and sliced use identical runtime.bin. Changing source leaves kernel.cu unchanged and changes the table. On W1 the hidden log has 27 versus 324 nonzero keys for full versus sliced. On W5 it has 50 versus 1,079 including shared. Forcing stream removes all 27 and 49 pack completions respectively. All variants preserve the checked domain and output bits. Removing the hidden producer fails before emission. These are distinct keys observed in the device log, not logical edge counts.

From snapshot 08 only the typed supply attribute changes. Self and delegate have the same generated source and all non-feed schedule fields. The validated device table changes and the trace records 0 versus 1,512 and 0 versus 2,766 delegated tasks respectively. A renamed intermediate and reordered declarations produced byte-identical CUDA, schedule and table. The workgroup still consumes whole WGMMA instructions. Only eligible single-warp tasks can run separately. Trace cubins have their own resource costs and never enter graph ranking.

## WP4 • Source and projection trials

The two operand orientations expose different physical tile counts. With BF16, K=64 and 128 output columns, two and 38 live tokens require 256 and 4,864 useful activation bytes. TokenM m64n128k16 requests 16 KiB of logical weight and four group instructions for either. A fixed eight-token weight-M tile needs two or ten 64-column tiles, hence 16 or 80 KiB and eight or 40 group instructions. A shared page or cache hit changes physical traffic. Neither quantity measures DRAM bytes.

* experiments/few uses 180 hot full-K expert projections, W1 and W4, two directions, nine live lengths from 1 through 65 and five implementations. A 16-byte vector loop reduces FP32 partials within a warp. Gate and Up use interleaved groups of eight. The Down result receives its probability once. W1 single-row GateUp takes 6.31 for GEMV, 16.14 for row8 and 37.92 for TokenM. At 38 rows these become 32.66, 16.29 and 39.04. W4 at 38 rows reaches about 2,769 for GEMV against 91.39 for TokenM. These are separate launches with different work per CTA.
* experiments/vector uses the production fragment and full/empty pages for a second vector experiment. Every group reads the swizzled weight and single activation row in 16-byte chunks and reduces across four lanes after the last page. TokenM or multiple live rows trap in this isolated diagnostic. Compare with packed row8 under both full executors. Matched ownership and cuts, reference checks and repeatability cover eight B=1 keys per arm. Native / vector is 1.0075 for F1 and 1.0260 for F2. This is a different vector organization from the standalone warp GEMV. No automatic promotion follows.
* Sweeping packed row8/16/32 versus the original selection on natural inputs yields F1 ratios 0.7697/0.7561/0.8105 and F2 ratios 0.7644/0.7629/0.8250. The denominators are 10/15/15 per arm. The W4 row8 forced table fails the 32-bit price check on both arms, before executing any of its five lengths. See rejected. Different tile counts affect the actual cuts.
* variants compares packed to forced gather on 15 keys. Original / gather is 0.8811, including all layout and pack costs. This early schedule predates the price correction. The two later access mutations prove path identity. Packed Up uses the dense handler and UpK, dense Down uses DownK, and resident Up has its own key. A zero optional price represents an unavailable service. Forcing such a source fails. The calibration remains schema 6. The schedule progressed from v4 through dispatch v5, record and scope v6 to source-specific v7. Each native compiler accepted its own format.
* On W4 an explicit no-split, one-frame menu compares equal-width independent panels and pair consumers. It uses the measured paired page keys with common zero merge and fixed terms. Plan checks require the same lease count, no pair on the independent side and actual pair execution on the other. Independent / paired is 0.9742 for weight reuse and 1.0095 for activation reuse over six keys each. Treat duplicated W4 route distributions as controls. The measured changes do not justify a default pair.

### K-page size, resources and cuts

Experiments/pages requests two groups, one frame, depth two, one preissued page and the native TokenM-capable menu. Of 15 direct build requests, five succeeded. Four asymmetric 64/128 and 128/64 builds on W1/W5 hit C7510. The driver rejected the unsafe collective boundary before executing the image. Three symmetric 256 requests and three wider W4 requests failed to find a legal calibrated layout. See pages.json for the compiler errors. The four matching W1/W5 queue builds succeeded. In the unsplit comparison, all 25,214 physical work records per arm agree on channel extent, output, input and grouping. Execution placement changes on 91 records per arm due to the different page prices. For eight natural cases K64 / K128 was 1.05903 for direct and 1.09545 for queue. The direct ratio at B=1024 falls to 0.93540.

Against the native plan for each dispatch, the one-frame K128 plan with its own cuts was slower on **every** case. Native / K128 was 0.74662 and 0.75295. That second comparison includes changes to frame count, cuts, shared storage and placement. It is the deployment check. A single-frame page improvement is insufficient to displace the selected multi-frame plan.

## WP5 • Split, tickets and storage

Forcing the finest split rule (sigma zero and unit cost goal) changes both the width of the ready front and the lease length. Natural W1 B=32 had 1,392 originally split output tiles, versus 3,248 forced, of which 3,127 had one executor CTA. At B=64 there were zero originally split tiles versus 3,500 forced, of which 3,379 had one executor CTA. The case key uses projection, expert and unit. These counts come from executor records. They say nothing about whether two groups in that CTA overlapped. Original / forced is 0.7860 and 0.6550 on F1, 0.7739 and 0.6575 on F2. Original / no split is 1.2029 and 1.0016 on F1, 1.1745 and 0.9938 on F2. On the 15-key shape subset no split averages 1.1118 and 1.1162, but the worst ratios are 0.8989 and 0.9135. There is no global ban on splits. These measurements alone do not isolate a prescribed WG-to-WG placement of every part.

The follow-up in experiments/split uses two parts for every routed unit. A cyclic rule assigns both parts to the same worker. The contrast shifts only the second-part list by one tile, or two where a single shift wraps to the same worker. Each worker retains its count of each part. Both use the same direct template. Every shared lease keeps its original mapping. The host verifies both permutations, identical physical cuts, unique issues and exact output against the contiguous forced plan. Physical group events in another invocation verify the executed CTA per lease. Both cases keep Up before Down. Each producer is independently issuable and every worker has a finite producer prefix.

On 15 natural W1/W4/W5 cases at B=1/16/32/64/1024, 26,220 of 42,218 co-located pairs used distinct physical groups and 8,867 had overlapping math intervals. Across workers the figures were 42,218 and 9,516. Together / across was 0.93929 and original forced / together was 0.95441. All 15 pairs passed the drift check. More overlap did not compensate for the shift in locality and execution order. Within W1 B=1, 96 of 224 pairs overlapped even when co-located. This evidence rules out interpreting an observed single executor CTA as serialized work.

LastArrival stores active FP32 contributions. The final participant's registers enter at the correct part index. Only the winner executes the epilogue after consuming any earlier stores. The release of the frame, the last partial read, the slot store, the last combine ticket and the exact completed lease count have distinct lifetimes. A ticket retains the row coordinates past frame reuse. The additional combine test reverses arrivals and checks the 96-column tail at 64- and 128-column acknowledgement widths. Terminal credit still depends on actual completion. The original numerical tolerances apply throughout.

The v7 unrestricted binaries retain resident storage for legal future updates. The storage experiment first disallows resident use in an isolated build and checks its smaller C++ Storage bound at compile time. The first pair keeps launch SMEM unchanged. The second keeps the cubin identical and removes 32 KiB for W1/W5 or 64 KiB for W4 at launch. All 55 keys in each pair have identical work. Original / restricted is 1.00505 and larger / reduced reservation is 1.00007. The removal does not establish a benefit from releasing the bytes themselves. A production restriction would also require eliminating the corresponding legal updates.

## WP6 • Opening and continuous windows

Opening contains 45 incomplete prefix probes on 20b3dfd using the previous opening driver. The five separate programs stop at empty launch, bank, route, bootstrap and packing. W1 B=1 medians are 5.072, 6.816, 14.960, 26.992 and 28.416. At B=1024 they are 5.392, 6.768, 55.472, 66.272 and 91.320. No subtraction or addition of these artificial runs establishes a critical path. The full-output early experiment attaches the intervals after all counts close and attempts the first eligible preissue before the local pack loop. A blocked packed consumer releases the attempt without reserving a window. On 55 F1 keys baseline / early is 1.0020, range 0.9607–1.0405. The extra attempt is not promoted.

For two frames, each successful issue already owns its complete contiguous window. A single control item or the opening lock serializes issuance. The queue cannot skip an older unsatisfied request. With exactly one frame left and its base in the high run, the next issuer is the oldest unmet request. It may now take the released low run. If the low frame remains in flight, a faster completion at the high frame cannot advance head. There is no speculative return past a live reader.

| Transition | Physical window | Ticket, generation and credit |
|---|---|---|
| Reserve | Acquire the entire contiguous run. Keep its physical phase bits. | On grant loss release with zero uses. The direct arm owns an exclusive interval. |
| Publish | Initialize the frame at tail modulo capacity with its key, owner, unit and pages. | Reserve one of capacity+1 completion records. Publish to bounded queues after initialization. |
| Consume | Await full and satisfy every WGMMA reader before empty. | A delegated supplier can pass the initial depth only after a consumer starts. Keep started=1 until the supplier releases it. |
| Reclaim | Retire an ordered head only after done and supplier release. Advance each physical parity by actual uses modulo two. | The numerical completion ticket can survive this return. The next frame cannot overwrite a pending ticket. |
| Exit | No outstanding consumers or active windows. | Completion and bank departure use exact counts. Generation and inactive bank cleanup protect the next invocation. |

The low-level test cycles 257 times for D3×8 and D2×12 on 48 units. It explicitly tests the failed non-oldest allocation, cancellation and partial-page use. The full-layer window contrast measures original / rotation at 1.0314 for F1 and 1.0449 for F2 (55 each). The B≤4 ratios are 1.0661 and 1.0682. The large cases regress at 0.9787 and 0.9681. These are paired comparisons at the earlier fixed-arm revision. The later v7 follow-up separates that effect from migration. No out-of-order frame reclamation was introduced.

## WP7 • Selection and cooperation

The pressure probe counts the outcomes of Ready::take under lock. IDs 100–104 distinguish success, try-lock failure, empty, no match with unscanned items and no match after exhausting the queue. IDs 105–107 distinguish frame capacity, completion ticket capacity and other expansion attempts. ID 108 identifies failed successor windows, 109 failed direct initial windows. IDs 114–117 count attempts by queue kind and 124–127 count mask exclusions. IDs 40 and 42 retain the queued initial-window and grant-loss meanings. Each outcome total equals the number of take attempts. A scan stopping early does not imply a ready item in the unexamined suffix.

| Twelve natural cases per arm | F1 | F2 |
|---|---:|---:|
| Units expanded | 48,192 | 48,192 |
| Queue attempts | 2,811,244 | 2,900,624 |
| Successful takes, all kinds | 350,244 | 323,058 |
| Lock failures | 401,563 | 377,616 |
| Empty | 2,029,825 | 2,170,330 |
| No match with unexamined entries | 0 | 0 |
| No eligible entry after full scan | 29,612 | 29,620 |
| Dependency failures / probes | 11,607 / 100,734 | 9,595 / 88,994 |
| Initial / successor window failures | 53,255 / 39,812 | 43,527 / 41,026 |
| Full frames / full tickets | 2,049 / 0 | 2,037 / 0 |
| Median probe / plain | 1.099 | 1.092 |

No grant was lost in these fixed observations. At most 10,052 records were written in one stream of capacity 65,536. Clock collection alters contention. The counters measure requests under instrumentation and cannot be converted into additive production latency. A separate atomic queue-size hint yields 1.0022/1.0066 for F1/F2. Incremental block and offset advancement yields 1.0124/1.0028. These early 55-key trials leave the original queue and coordinate code in place.

In the 24-key three-group cooperation comparison, self / delegate is 0.9076, compute delegate / stream delegate 1.0089 and stream / restricted 1.0830. The restricted mask is derived from the compiled register class. A separate trace records 113,974 chains per variant. Self has no delegated tasks. The three delegate variants have 113,974 each, with 55,845, 50,636 and 55,919 feed intervals overlapping another lease's chain on that SM respectively. The trace proves distinct work, without measuring hardware utilization. Constraining an already delegated stream can help. These results do not show that delegating beats self supply.

The grid fixes cuts, compute mode, phi, borrowing and migration. One / two frames with scan=1 and one preissued frame is 1.3407 for self and 1.1891 for delegated supply (12 keys each). The storage envelope is fixed, while active ticket/queue sizes follow capacity. One / two preissued frames is 0.9965. Scan 1 / 2 is 0.9954. D2 / D3 is 1.0201 with zero preissue and 1.0083 with two pages. P1 / P2 is 0.9687 and 0.9788 respectively (eight keys per pair). W1 P2 uses 255 versus 247 registers. The D3, preissue 2 service lookup failed at compile time on W1/W5. The depth interactions freeze the accepted native tables and explicitly change only legal runtime preissue for measurement. They are not newly priced default candidates.

Full receives one TMA arrival with expected weight bytes plus a warp-equivalent activation arrival. Dense uses the actual live activation bytes. Gather lanes participate even for zero-fill chunks. Resident accounts for the warp without another activation transaction. Empty receives eight credits, two per participating warp in a single group or one each across a pair. Initialization precedes issue, physical phase follows wraps, P < D, and the terminal wait drains remaining groups. A frame holds one chain and at most one feed, and contributes at most one outstanding combination per ticket. The control item is unique. Queues have capacity+1 slots per kind. A locked take makes a finite scan and releases before acting. A delegated feed is eligible only after its consumer starts. The mask verifier rejects removing the last progress-capable executor. All Up intervals precede dependent Down work. No dependency test waits with the new window held. The launch loader checks actual cooperative residency.

### Frame and tail validation at the final code revision

Experiments/handoff instruments both the old reservation rule and rotation on v7 with otherwise matched production builds. It joins work by epoch, CTA, monotonically increasing frame key and physical leader. See the [field dictionary](experiments/README.md) for the page range, part, source, variant and ordered timestamps. The diagnostic samples the last step just after the collective instruction sequence. The drain observation follows wait_group 0. A first-full observation is the return from a wait. A release observation follows physical return. These are software observations with timer quantization. Queue and wait events record attempts.

| 21 natural inputs, W1/W4/W5 | Protected low run | Rotation |
|---|---:|---:|
| Frames and logical pages | 72,054 / 2,699,424 | 72,054 / 2,699,424 |
| Failed window requests and affected frames | 135,942 / 24,416 | 0 / 0 |
| Successor allocated before previous return, out of 69,303 | 36,425 | 62,088 |
| Geometric mean pages per µs between first math and final drain | 92.75 | 102.50 |
| Median of per-key median group gaps, µs | 32.768 | 26.288 |
| Median of per-key median allocation-to-claim, µs | 3.776 | 3.840 |
| Median of per-key median claim-to-full, µs | 1.568 | 1.600 |
| Median diagnostic / plain and peak records per warp | 1.1072 / 6,883 | 1.0863 / 4,521 |

A larger fraction of consecutive live windows does not guarantee faster math. At W1 B=1024, pages per µs fell from 69.10 to 67.60. In each CTA, union the first-math-to-drain intervals across every group. Classify each interior gap by a mask of failed attempts observed during it. Across the 21 launches the sum of uncovered CTA time was 802,914,272 ns with the old reservation and 424,903,296 ns with rotation. Of the former, 231,921,312 ns had **all four** of lock contention, empty, ineligible and initial window failure (mask 78). Of the latter, 189,949,568 ns had only empty observations and 115,757,824 ns had both empty and contended takes. These are pooled CTA observations. They cannot be added to the wall time or split among competing causes.

| W1 rotation, same invocation within each column | B=1 | B=1024 |
|---|---:|---:|
| Valid-prefix read / logits ready | 0.672 / 7.200 | 0.864 / 54.272 |
| Counts closed / placement ready | 14.528 / 25.376 | 64.928 / 75.232 |
| First preissue done / chain claim | 45.440 / 53.536 | 103.616 / 111.200 |
| First routed full / first math | 57.696 / 57.696 | 114.912 / 114.912 |
| Last issue / drained | 127.360 / 127.520 | 1716.704 / 1716.832 |
| Last epilogue / last sum | 133.376 / 142.688 | 1720.672 / 1874.240 |
| Last physical return / notification | 135.072 / 144.960 | 1862.720 / 1876.928 |
| Controller finished / final departure | 149.120 / 151.392 | 1880.800 / 1881.920 |

At B=1 the final winning sum occurs after the last frame's release, as allowed by the separate ticket. At B=1024 the last sum follows the last epilogue by 153.568 µs. That interval may include waiting for service and other work. It does not measure just arithmetic. Across these 42 calls the last observed epilogue was routed. The trace distinguishes first shared math where present. It does not tag the final sum by which input was critical.

### Regression controls

Use experiments/regression on 20b3dfd. Every row in this table covers the same 60 seed 919 inputs, five workloads × four routes × three sizes, 20 per column. These are distinct from the original 60 core inputs. Each contrast checks original owner, cuts, source, unit and page ranges and outputs. Ratios greater than one favor the right-hand configuration. The kernel compilation, admission and logs are outside timing.

| Numerator / denominator | B=1 | B=64 | B=1024 | All |
|---|---:|---:|---:|---:|
| Fixed queue / direct | 1.0859 | 1.0332 | 1.0195 | 1.0458 |
| Protected / rotation in direct | 1.0693 | 1.0347 | 0.9852 | 1.0292 |
| Protected / rotation in queue | 1.0508 | 1.0510 | 0.9867 | 1.0290 |
| Scan 1 / 2 in queue | 1.0102 | 0.9979 | 1.0042 | 1.0041 |
| Migration off / on in queue | 0.9895 | 1.0060 | 1.0689 | 1.0209 |
| Borrow off / on in queue | 1.0004 | 1.0204 | 0.9983 | 1.0063 |
| Direct / queue with scan 2, migration, borrowing and automatic mode | 0.9159 | 0.9857 | 1.0445 | 0.9806 |

All 420 pairs passed the final drift test. The migration-only observations contain 2,773 transfer events and 2,272 of 148,402 leases with a different executor. Joint changes produced 2,680 events and 2,219 changed executors, with zero mode changes. These are observations of the independent plan runs. The measured tradeoff is most pronounced across sizes. Rotation helps small inputs, migration can remove large tails, and no tested intervention explains every regression. There is no adaptive decision from a distribution label, observed latency or input identity. The queue remains explicitly selectable. Enabling migration requires a queue plan.

An additional 105 pairs in regression cover W1 external seed 7301 at B=1/64/128/512/1024. The six large cases give 0.97000 for direct protected / rotation and 1.11454 for queue migration off / on. On uniform B=1024 these ratios were 0.93736 and 1.20198. Queue / direct at fixed settings was 1.07363. The joint direct / adaptive queue was 1.15828. These are paired contrasts on a separate H800. They neither replace the release times nor support multiplying several ratios together.

### Large-input follow-up

Experiments/tail repeats four paired contrasts for **all** 80 keys at B=256/512/700/1024 with seed 7301 using a disjoint deterministic input cache. This is a post-selection diagnosis. No measurement changes the selected production configuration. The table shows time ratios under equal logical cuts. Each workload row has 16 pairs per column.

| Workload | Direct protected / rotation | Queue / direct | Queue migration off / on | Direct / joint adaptive queue |
|---|---:|---:|---:|---:|
| W1 | 0.9663 | 1.0445 | 1.1117 | 1.0505 |
| W2 | 1.0046 | 1.0211 | 1.1001 | 1.0850 |
| W3 | 0.9592 | 1.0571 | 1.0822 | 1.0339 |
| W4 | 1.1039 | 1.0068 | 0.9813 | 0.9736 |
| W5 | 0.9687 | 0.9918 | 0.9912 | 1.0127 |
| All 80 | 0.9991 | 1.0240 | 1.0518 | 1.0305 |
| Only B≥512 | 0.9966 | 1.0248 | 1.0584 | 1.0342 |

All 320 contrasts passed the final drift test. W2 hot:8 B=1024 is particularly instructive. Fixed queue / direct was 4969.052 / 4888.064, whereas queue migration off / on was 4967.368 / 4053.808 with 137 leases executed away from their initial owner in the separate plan run. Direct / joint queue was 4877.188 / 4064.508. This is evidence for a migration opportunity even on a relatively concentrated route. W4 instead benefits from rotation and its migration contrast is negative. A uniform large-B rollback of the window cannot solve both. A per-workload lookup and a live choice from realized timings are excluded. B will need to test a predeclared opportunity measure and a held-out intervention before promoting a conditional policy.

### M5.3 decisions

| ID | Where | Options | Choice | Evidence | Impact | Commit |
|---|---|---|---|---|---|---|
| M5.3-D01 | A33, dialects and registry | Dual names or one spelling | Regenerate the registry and all four dialects together | Ten entry points, 100 normalized snapshots, SASS and cache tests in heddle and cache | No change to CLI passes, Python API or v4 at the rename | a1d6096 |
| M5.3-D02 | A03–05, Dispatch | Copy the executor or specialize the owner interval | One control owner advances fixed intervals. Replay descriptors only in the report build | 71 complete cases, F1/F0 1.1120 and F2/F1 1.0620 in arms | Schedule v5 excludes migration, borrowing and unassigned work in direct mode | c62a7e1 |
| M5.3-D03 | A06–08, Plan and HiddenReady | Per-expert unique token capacity or retain every source slot. Full counter, segment counts or coverage bits | Use Bmax × k possible records per external expert and publish merged bands by device-scope RMW | Repeated IDs, reverse completion, 119,744 smaller predecessor sets. Bitmap / two counters 1.00503 on 55 keys | v6 sizes workspace and log stride. Bitmap keys can express cuts crossing word boundaries without replicating a counter per consumer | c0ffa2d |
| M5.3-D04 | A09–10, TileToWarp through WarpToSched | Implicit order or typed shape, participants and supply | Bind registry contracts and the feed table through verified opcodes | W1 and W5 mutations move 1,512 and 2,766 feeds. Removing the producer fails | The same body supports both supplies and independent data coverage | 2bdeceb |
| M5.3-D05 | A11–12, RuntimeTables | Infer input from phase or use actual input | Separate dense and resident Up prices. Keep the WGMMA path | 15 gather pairs, full vector and paired panels. Native / one-frame K128 at 0.74662 and 0.75295. Missing packed service fails lit | Schedule v7 consumes schema 6 fragment coordinates. Override must have an available price | f0ce49d |
| M5.3-D06 | A13–15, page and combine tests | Change all splits and reclaim the reserve, or retain legal choices | Keep ordered FP32 fixup and the unrestricted storage envelope | Same / different CTA 0.93929 over 15 forced split cases. Storage-only comparison 1.00007 over 55 keys | Guard panel order, physical parity and cancellation without changing precision | de0b953 |
| M5.3-D07 | A16–17, Dispatch::firstRequest | Static protected low run, full out-of-order reclamation or rotate after release | Let the sole unmet requester use the released run when the older high window is complete in extent | 55 pairs per arm in variants, 1.0314 and 1.0449. Blocked frames 24,416 to zero over 21 instrumented inputs. Large inputs can regress | Keep ordered head retirement, outstanding tickets and the reserve | 52efe58 |
| M5.3-D08 | A18–20, ChooseCapabilities | General queue, direct, novel hints or adaptive rules | Default to direct. Preserve explicit queue mode. Do not promote early issue, hints or a new adaptive algorithm | Equal-resource 38-key F2/F1 1.0631. See release and regression for large-input costs | Rules freeze before launch. Exact work still depends on route. Dynamic features require a queue schedule | 20b3dfd |

## Further checks on G1

A separately built v7 control in experiments/units lets the first eligible block start a lease. It checks every subsequent, previously unseen block at its actual cursor before acquiring a window. Once a block's mask succeeds it stays complete through the invocation. Earlier windows can drain during a failed attempt. A successor never proceeds on the first block's mask. The control uses the same lease records as production. Its log checks first publication before issue, later publications before lease completion and exact outputs twice against the original plan. The coarse log cannot certify every intermediate acquisition timestamp. Among 13,641 multi-block Down leases, 331 issued before the final block's publication. Over all 59 keys baseline / candidate is 1.00705. The 18 keys with any multi-block Down lease give 0.99877, range 0.97095–1.03628. The per-block experiment remains isolated. Production still waits for the lease's union.

The upper bound for record slots is Bmax for an internal unique top-k expert and Bmax × top-k for external routing. At most Bmax × top-k total contributions are live. Contiguous temporary row offsets count the active prefix of the grouped domain. An invalid ID cannot become an indirect address. The packed elements, grouped hidden values, active split partials, per-slot values and optional shared result occupy distinct regions. The last asynchronous reads and the winning reduction precede completion. Unused physical slots cannot publish a phantom contribution.

### Checks and reproducibility

| Gate on the corresponding code change | lit | CUDA | Python passed | Skipped |
|---|---:|---:|---:|---:|
| a1d6096 | 27 | 36 | 376 | 1 |
| c62a7e1 | 28 | 36 | 377 | 1 |
| c0ffa2d | 29 | 36 | 377 | 1 |
| 2bdeceb | 30 | 36 | 377 | 1 |
| f0ce49d | 30 | 36 | 377 | 1 |
| de0b953 | 30 | 36 | 377 | 1 |
| 52efe58 | 30 | 36 | 377 | 1 |
| 20b3dfd and fresh detached rebuild | 30 | 36 | 377 | 1 |

The command was scripts/check.sh. The report and documentation change also passed 30 lit, 36 CUDA and 377 Python tests with the same one skip. The optional Qwen3 checkpoint variable was unset. An initial direct-default gate failed the pair test, which implicitly requested automatic mode changes. The final test requests queue explicitly and exercises both pair kinds. No failure was suppressed. The clean build log starts with the final code revision. The installed LLVM/MLIR and CUTLASS inputs were the pinned 6dfe1677 and 2c85f497. The fresh build directories share the immutable dependency installation. env.txt was taken in a clean detached tree. No clock, compiler installation, upstream library or benchmark package was edited.

In addition, compute-sanitizer memcheck reported zero errors for the rotating pool, issue, combine and last-arrival tests and for 48 graph-replayed irregular routed cases (W1/W5). See sanitizer.log, layer-memcheck.txt and memcheck.jsonl.gz. This does not establish race freedom. The end-to-end watchdog uses a mapped debug snapshot after 100 seconds and an independent traceback/exit timer after 120 seconds. The stress test also exercises debug delays. The snapshot includes cursors, pending ranges, free units, frames, issued and completed. Detailed per-queue occupancy, per-request grant, credit, every wait mask and last async reader are not captured together by this watchdog. No timeout in the passing gate required a forensic dump.

The additional experiments/watchdog build registers a mapped file and appends its device pointer to a scratch table. A separate process can dump worker state after a 300-second deadline without calling CUDA. The unique control item samples queue occupancy with a nonblocking try-lock, then publishes the epoch, owner, grant, wait range, frame key, physical window, remaining ticket credits, issued and completed. The initial diagnostic missed empty invocations because the opening path could stop before the first control take. It retained the previous epoch in the monitor. The corrected probe also records the stopped opening path. The numerical kernel is unchanged. On graph replay W1 and W5 each observed epochs 2 through 65, rotating valid lengths 131/1/73/0/99/128/3/64, with empty, repeated, masked and ordinary routes. All workers balanced issues, frame retirement and tickets. Total completed leases were 62,856 and 81,216. Every active prefix passed the oracle and every inactive suffix was zero. Fields include the most recent candidate range, which may already be ready. A blocked try-lock is marked unknown. No production cost is inferred from this probe.

The full seed 919 rerun used 608 layer instances per revision and the original admission checks, including router validity and repeat outputs. Of 300 old/new layer-zero comparisons, all 75 internally selected ID and weight arrays are identical. All 271 cases matching even the lease boundaries have bit-identical results. Expanding the work records to compare the actual unit cuts raises that to 281. All 19 other cases have different grouping and a maximum old/new difference of 0.0078125. The largest error to the numerical oracle over the final 608 outputs was 0.015625. See equality and executed. Independent observations on another H800 of the same resource class covered 807,783 unique lease issues and 1,064,454 units. All owner/executor pairs agreed, without migration or mode change. All 300 emitted packed TokenM 128 routed Up and dense TokenM 128 routed Down work. All 60 W5 points also ran shared row32. No single-device observation exercises an EP transport.

| Entry | Threads external / internal | Registers external / internal | Dynamic SMEM bytes external / internal | Workspace bytes external / internal |
|---|---|---|---|---|
| W1 | 256 / 256 | 247 / 247 | 192512 / 229376 | 331205256 / 331729544 |
| W2 | 256 / 384 | 247 / 168 | 225280 / 231424 | 657115784 / 657640072 |
| W3 | 256 / 256 | 247 / 247 | 190464 / 227328 | 367892104 / 368154248 |
| W4 | 384 / 384 | 168 / 168 | 222208 / 173056 | 655223048 / 655452424 |
| W5 | 256 / 256 | 249 / 255 | 190464 / 227328 | 331372168 / 332158600 |

These particular devices admit one resident CTA per SM. The ten production kernels use 131 workers and one controller, zero stack and zero spills. hotspots.json has the old and new cubin sizes, disassembly counts, launch constants and grep results. The fixture scan finds projection names such as w2 and the HF Qwen3 importer. No GPU model or workload-key test dispatches a kernel. The old dialect and substitution scans returned zero matches in the inspected production paths. There is one driver launch site with the cooperative attribute and one generated global entry. In experiments/nodes each of the ten production entries ran ten graph replays after admission. Nsight Systems found exactly 100 jq_moe graph nodes on the observed streams, one per invocation, with no extra kernel, copy or memset in the NVTX windows. External used uniform B=4, internal used natural B=16. See nodes.json for grid, block, stream, node, dynamic SMEM and durations. The vLLM trace checks a separate boundary. The Nsight Compute probe returned ERR_NVGPUCTRPERM, preserved in counters.txt.

## WP8 release comparison

[All 300 rows](results/release.csv) include each system's p10, pooled median and p90 in µs, effective bytes, streaming estimate, peer and version, layer count, attempts and remaining drift. [The native records](results/release.jsonl.gz) preserve both attempts, individual round medians, admission, configurations, raw method reports and clock readings. [Environment inventory](results/release-env.json) and [commands](experiments/README.md) identify the interpreters. Recompute the table and all acceptance summaries offline with

```sh
bash reports/m5.3/experiments/rebuild.sh
```

### Protocol and exclusions

The two clean native compilers were 7043f76 and 20b3dfd. Each ran its own original generated plan in an isolated interpreter. The drivers used seed 7301, separate from the diagnostic and oracle seed 919. No search or training used release timings. The same input files and independently seeded canonical weights fed every implementation. Each case rotated two or three independent layers, 608 layer instances across all 300 cases. A dedicated stream captured two passes over these layers, then five warmups and 50 timed replays per direction. The order was forward and reverse with one method active at a time. CUDA events are normalized by the actual calls in the graph. Admission and profiling ran separately. Natural includes routing, all other distributions start with selected slots. The 75 natural checks for the new default admitted 14,870 of 14,870 tokens. W5 includes shared work. All inputs are synthetic. No service request is included.

The complete release ran on GPU 73c1a37e-d3c0-dc24-b81d-6a5563ebe677. Across the before and after observations SM clock ranged from 1950 to 1980 MHz, memory clock was 2619 MHz, temperature 34–48 °C and power 130.87–580.06 W. No clock settings changed. The streaming reference used 3.0392 TB/s measured by the benchmark bandwidth probe. It charges active weight and compulsory I/O bytes. It does not measure the HBM bytes of each kernel.

| Method | Installed version | Source | Eligible graphs | Fastest external |
|---|---|---|---:|---:|
| SGLang Triton | 0.5.5 | tuned | 300 | 257 |
| SGLang triton-kernels | 0.5.5 | native | 240 | 24 |
| vLLM Triton | 0.11.0 | tuned | 300 | 19 |
| TensorRT-LLM CUTLASS | 0.21.0 | native | 300 | 0 |
| FlashInfer | 0.5.0 | native | 300 | 0 |
| PyTorch grouped | 2.8.0+cu128 | native | 298 | 0 |
| DeepGEMM | No usable version string | native, path and exported symbols archived | 300 | 0 |
| Jacquard original and new | 7043f76 and 20b3dfd | native defaults | 300 each | Excluded from peer selection |

The separate SGLang triton-kernels implementation failed W5 uniform admission at both 8 and 64 during compilation of tl.arange(0, N_EXPTS_ACT). The tuned SGLang method remained eligible. PyTorch grouped failed W5 natural at B=64 and B=700, with 63/64 and 699/700 legal router sets. Neither result met 99.9%. The scripts did not substitute eager results. There were no further exclusions. Both JQ revisions were removed from the peer minimum. Neither F0 nor a forced plan enters this comparison.

### Paired ratios

Each ratio is a geometric mean of per-key median ratios. Values above one favor the new default. Intervals are percentile limits from 3,000 paired key resamples in log space with generator seed 7301. They describe heterogeneity under key resampling. They do not account for every run-to-run systematic effect. The three counts in the last column compare the old / new ratio to 1.03 and 0.97. The middle category is descriptive, without a significance test.

| Subset | Keys | Old / new [95%] | Best peer / new [95%] | Old / new ≥1 | Above / within / below |
|---|---:|---:|---:|---:|---:|
| All | 300 | 1.1260 [1.1094, 1.1430] | 0.4691 [0.4522, 0.4863] | 235 | 220 / 28 / 52 |
| All methods stable | 198 | 1.1130 [1.0915, 1.1362] | 0.4868 [0.4643, 0.5093] | 146 | 137 / 18 / 43 |
| Both JQ and winning peer stable | 285 | 1.1237 [1.1056, 1.1424] | 0.4757 [0.4589, 0.4928] | 221 | 206 / 28 / 51 |
| B=1 only | 20 | 1.1812 [1.1691, 1.1947] | 0.4451 [0.4014, 0.4952] | 20 | 20 / 0 / 0 |
| B=1–4 | 80 | 1.2157 [1.2071, 1.2242] | 0.4650 [0.4416, 0.4889] | 80 | 80 / 0 / 0 |
| B=8 | 20 | 1.2554 [1.2356, 1.2739] | 0.5139 [0.4643, 0.5696] | 20 | 20 / 0 / 0 |
| B=16–256 | 140 | 1.1287 [1.1042, 1.1524] | 0.5454 [0.5270, 0.5656] | 116 | 105 / 17 / 18 |
| B=512–1024 | 60 | 0.9751 [0.9486, 1.0040] | 0.3238 [0.3040, 0.3460] | 19 | 15 / 11 / 34 |
| W1 | 60 | 1.1163 [1.0714, 1.1612] | 0.3992 [0.3775, 0.4218] | 40 | 40 / 4 / 16 |
| W2 | 60 | 1.0778 [1.0416, 1.1144] | 0.5833 [0.5559, 0.6123] | 44 | 41 / 4 / 15 |
| W3 | 60 | 1.1332 [1.0908, 1.1783] | 0.3919 [0.3668, 0.4163] | 46 | 39 / 11 / 10 |
| W4 | 60 | 1.1900 [1.1793, 1.2012] | 0.5822 [0.5398, 0.6244] | 60 | 60 / 0 / 0 |
| W5 | 60 | 1.1158 [1.0816, 1.1518] | 0.4276 [0.4001, 0.4561] | 45 | 40 / 9 / 11 |
| Internal, natural | 75 | 1.1638 [1.1315, 1.1952] | 0.4800 [0.4500, 0.5116] | 64 | 61 / 7 / 7 |
| External | 225 | 1.1137 [1.0932, 1.1328] | 0.4655 [0.4478, 0.4844] | 171 | 159 / 21 / 45 |
| Uniform | 75 | 1.1432 [1.1127, 1.1755] | 0.4949 [0.4598, 0.5297] | 66 | 60 / 8 / 7 |
| Zipf 1.2 | 75 | 1.0984 [1.0647, 1.1297] | 0.4437 [0.4142, 0.4750] | 53 | 51 / 6 / 18 |
| Hot 8 | 75 | 1.1002 [1.0630, 1.1375] | 0.4595 [0.4284, 0.4912] | 52 | 48 / 7 / 20 |

A drift over 3% in any method triggered 109 retries. On the last attempt 102 keys still had at least one flag, with 69 FlashInfer, 59 DeepGEMM, 31 SGLang triton-kernels, 29 PyTorch, 24 vLLM, 11 SGLang Triton, three new JQ and one TensorRT-LLM flag. Flags overlap. No original JQ flag remained. The stable comparisons retain the direction of the full-cohort result. Every point remains more than 3% behind the best eligible external method. The closest is W2 uniform B=64, with a ratio of 0.78437.

### What changed and what remains

In this same session the original / external ratio was 2.40042 and new / external was 2.13174. The improvement over the original is 11.19% less time on the geometric mean. At W1 natural B=1 old, new and peer medians were 153.339, 131.797 and 48.456. At B=16 they were 690.844, 489.672 and 270.808. At B=1024 the ordering reverses between the two JQ revisions, with 1610.196, 1918.568 and 502.968. W5 uniform B=16 had the strongest original / new result, 869.608 / 594.480 or 1.46280. This dataset does not establish a competitive external win.

The largest regression is W3 hot:8 B=1024. Old 1660.688, new 2067.200 and SGLang triton-kernels 399.364 give 24.48% longer time than the original and a peer / new ratio of 0.19319. None of the methods was flagged on this key. In the separate fixed-cut follow-up, queue / direct was 1.02965, protected / rotation was 0.97005, migration off / on was 1.22420 and direct / joint adaptive queue was 1.22006. The migration-only plan observed 70 leases on other executors. This is strong evidence that disabling migration can expose a tail, even when direct ownership alone reduces the dispatch cost. These interventions have separate timings and cannot assign the residual to a single mechanism. W4 improves on all 60 keys and opposes a blanket large-input reversal.

The default is the measured fixed baseline for G1. Its selection prioritizes small-batch decode and the direct-versus-fixed-queue comparison, with no new online choice. It does not dominate the original adaptive algorithm on large calls. Neither the bitmap reduction in logical predecessors nor the workgroup supply mutation by itself demonstrates an overall speedup. Direct dispatch and window rotation have independent whole-layer evidence. Exact arithmetic-only performance, hardware stalls and the value of a new adaptive policy remain unresolved.

### Installed serving check

An isolated wheel overlay on vLLM 0.11.0, torch 2.8.0 and transformers 4.57.1 loaded a synthetic two-layer, eight-expert BF16 Qwen3 MoE. vllm.json records eager, read-only child worker, graph on and graph off. Nsight Systems found 48 jq_moe invocations, 44 in graph nodes and four outside them, zero with the plugin disabled. The framework gate remained external. All eight individual layer checks at B=1/3/17/64 passed, maximum absolute difference 0.0078125. This is an installation and hit test only. No checkpoint throughput or service latency claim follows.

The third request in the batch of three generated 125, 9, 0 and then 110 with the graph plugin. Off, eager and the eager worker continued with 238. Repeating with logprobs and separately supplying the exact preceding tokens produced the same decision. In prefix-1.json both tokens have log probability -3.634328. In prefix-0.json 238 leads 110 by 0.015625. This isolates a score tie without proving a particular arithmetic source. The generated lengths alone do not establish equal work and no speed ratio is reported.

### Reference review

The installed SGLang fused_moe.py at lines 506, 510 and 562 aligns tokens and invokes the two fused projection regions. Its reduction path depends on the shape. The installed vLLM fused_moe.py masks the sorted token index at lines 157–158. The corresponding grid and actual names are recorded in regions. Tawa §III and Triton ff67854c NVWSOps.td, ArefAsyncOps.cpp and ArefIndex.cpp separate enter, exit and index progression. This informed the independent tests for publication and role binding. CUTLASS v3.9.2 sm90_pipeline.hpp, ping-pong kernel, gemv.h and Stream-K fixup were read for tail, vector-load and retirement comparisons. The build uses the pinned checkout. CUDA 12.8 PTX ISA sections 9.7.13.15.6 and 9.7.15.7.3 require both pending arrivals and transaction count to reach zero, and a common aligned wait across the warpgroup. The proxy rules distinguish generic and asynchronous accesses. The store-to-async fence precedes publication and a wait with N=0 precedes terminal reuse. DeepGEMM 09e7d8e7 SM90 BF16 and group scheduler coordinate blocks and TMA. The SM100 Mega MoE K-block wait motivated the interval test only. The reference papers MonoMoE, Event Tensor and Weave distinguish quantized execution, dependency templates and online role changes. No foreign scheduler, static role assignment, quantized operation, SM100 instruction or global search was imported.

### A-II and B handoff

A-II needs to extend the slot identity (t,j) with the source rank and a placement map. The local grouped q is not a return address. Remote transport must publish arrived activation slices with a valid generation, count only live routes and retain send storage until all readers and transport requests release credit. Add the return destination before the local ordered slot reduction. System-scope publication, remote credits, send/receive progress, return completion and global quiescence need separate proofs. The existing CTA full/empty protocol and device-scope bitmap do not provide those properties. The current output is already weighted and reduced. A new distributed consumer requiring uncombined expert rows cannot use it directly. Validate on actual EP2/4/8 peers, a second device class and real checkpoint serving before claiming that boundary.

B needs separate cost and held-out ranking evidence for shape, cut, capacity, supplier and eligible work. It must charge partial storage, the release and rejoin path, first issue, migration opportunity and controller cost. A change of effective route, a feed overlap, a mode conversion and a transfer are four different observations. The present measurement does not train a scheduling policy. The controlled queue trials retain legal dynamic behavior for that study.
