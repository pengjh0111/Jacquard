# Jacquard Design

Jacquard compiles one mixture-of-experts layer into one cooperative persistent CUDA kernel. M1 supports BF16 and F16 inputs and weights, FP32 MMA accumulation, internal softmax top-k or external routing, and zero or one ungated shared expert. The compiler selects a static warp configuration for the asynchronous warpgroup MMA family. The device creates expert tasks from each call's routing results.

## Compiler pipeline

1. The Python frontend exports a `JqMoEBlock` with `torch.export`. The two `jq` custom operators carry router, expert, and activation semantics and expose fake tensor shapes. The importer uses the graph signature for weight bindings and emits a `func.func` with dynamic token dimensions and named inputs and outputs. A `MoESpec` enters through a meta block and the same exporter.
2. `jq-attach-specs` attaches the target YAML, the selected CUDA device's properties, the merged policy, and the library registry. `jq-graph-normalize` folds the imported operators to one `jq_graph.moe_layer` per function. `jq-graph-layout` assigns row-major or gate/up interleaving to each weight. Interleaving aligns matching gate and up features with the accumulator lanes used by SwiGLU.
3. `jq-graph-to-tile` validates dimensions and builds the router, top-k, shared W13, W13, shared W2, W2, and combine task families as applicable. Each family describes an iteration domain and a tile program. Weight rows form the M dimension of MMA and token rows form N. `jq-tile-events` derives cross-CTA counter indices and wait targets from the rows each family reads and writes.
4. `jq-tile-to-warp` selects matching jq-lib operations from `ops.json`, assigns their warp roles, and introduces the task ring, the TMA weight channel, and the asynchronous activation channel. It binds the MMA chain and epilogue to the compute warpgroup and puts waits on the role that first reads the dependent buffer.
5. `jq-warp-to-sched` orders phases by dependencies, places the route plan before routed expert tasks, and allocates shared memory, workspace, and event counters. Static tasks are assigned round-robin across the logical CTAs. Routed weight tiles have a fixed owner CTA, which executes all of that tile's chains.
6. `jq-emit-cuda` is the final pass in `jq-compile` and is also available in `jq-opt`. It takes out-dir and debug, infers trace from the workspace layout, and emits `kernel.cu` and `manifest.json`. The emitter instantiates the recorded jq-lib operations, expands static tables and owner lists, and emits control and consumer loops. The Python driver invokes `nvcc` for the architecture in the manifest and returns an `Artifact`. `--dump-ir` records IR through scheduling, before emission.

The `MoESpec` describes the layer, `TargetSpec` describes ISA capabilities and limits, `DeviceInfo` supplies attributes of the CUDA device selected for compilation, and the policy supplies the explicit tiling and pipeline values. The compiler reads the registry manifest produced by the library at build time. jq-lib has no MLIR dependencies. The runtime consumes the manifest and cubin. LLVM and CUTLASS revisions are pinned by the git submodules.

## Runtime

`jacquard.compile` accepts a `JqMoEBlock`, `MoESpec`, or a `torch.export.ExportedProgram` with explicit `buckets`. `Engine(artifact, device, num_layers)` loads a cubin for the device capability and SM count in the manifest. `set_layer` accepts logical weight tensors keyed by the manifest names and packs them into the prescribed two-dimensional TMA views. `weights_from_block` maps a block's parameter names to these keys. Multiple layers of the same compiled shape can bind separate weights to one engine.

`bucket_for` chooses the smallest compiled bucket that holds the requested token count. `Engine.forward` launches an internal-routing engine and returns output, expert IDs, and weights. `Engine.forward_routed` accepts external IDs and weights and returns output. Both accept the valid-token count as a CUDA int32 scalar. Callers must serialize all calls and CUDA graph replays on one engine using stream order or CUDA events. Each engine owns a single workspace. Its counters are cleared at the end of each kernel. Output allocation uses the PyTorch caching allocator and the launch uses the current CUDA stream. This supports CUDA graph capture and replay with fixed addresses and varying valid-token counts.

Each CTA initializes a multi-consumer task ring and operand channels. The control warp publishes static tasks and then computes the route CSR in shared memory. It preserves route-pair order within each expert, splits the expert into chains, and emits descriptors for local tiles using the smallest compiled N that covers the chain. A weight warp can issue TMA copies ahead of event readiness. An activation warp gathers rows using `cp.async` and signals completed slots according to channel depth. Compute warpgroup consumers use both streams through an MMA chain, then write the expert intermediates or FP32 staging rows. Combine reads those rows in route-choice order, adds the shared result where configured, and rounds the output once. Each launch resets its counters when the last CTA completes.

`debug=True` instruments the wait loops and route validation. Diagnostics use a mapped host record and `Engine.synchronize` raises `DeviceError` with the recorded warp, task, waiting index, and values. `trace=True` allocates one record shard per warp, and `Engine.read_trace` decodes it. `jacquard.tools.trace.to_chrome` converts the records to a Chrome trace JSON file.

## Milestone roadmap

M0 establishes the pinned build, specification schemas, package, and test entry points. M1 connects capture, compilation, scheduling, and a single GPU kernel with numerical acceptance tests. M2 adds low-bit formats, additional routing modes, and selection by a cost model. M3 uses the M2 model to choose worker configurations, migrate work, and steal tasks. M4 adds expert parallelism. M5 develops a warp-synchronous MMA backend from the M2 foundation and can proceed independently of M3. M6 uses M3 for single-device framework evaluation and M4 for expert-parallel evaluation.

## Decisions

- The remote was initially empty. The repository owner elected to proceed without a `LICENSE`. The initial documentation, submodule, and LLVM script commits precede the project check script, so they were checked with file comparisons, submodule revision checks, and shell syntax validation as applicable.
- M1 follows Prompt1's BF16/F16, deterministic staging, round-robin placement, and single fixed warp configuration. The technical design and TODO describe quantization, migration, multi-configuration scheduling, cost-model placement, EP, and inference-framework evaluation in later milestones. Submodules pin LLVM and CUTLASS. The Python package requires minimum runtime versions and pins the development extra. Library tests and the nvcc-compiled host registry tool use `JQ_LIB_TEST_ARCH` after restoring the CUDA flags that preceded Torch discovery.
- MLIR symbol tables reject two direct symbols named `w13` or `w2`. Buffer declarations use MLIR symbols and family operations use typed references to a separate name attribute. This preserves the displayed names and resolves each reference in its declaration class. Tile domains, row sets, K ranges, role argument bindings, and schedule layout records print in ODS attribute form. The role program keeps its channel and accumulator state in the executing role, with the operations ordered in its region. Schedule ranges store offset and length.
- The MLIR pass option spelling is `--jq-attach-specs="target=... device=... policy=... ops=..."`. The standalone driver takes separate option arguments. `jq-compile` claims its own `--debug` flag because assertion-enabled LLVM registers a global flag with the same spelling.
- PyTorch 2.8 rejects `Dim(min=2, max=2)`. Export therefore uses `max(3, Bmax)` for capture. The compiled buckets remain the original MoESpec buckets. Direct `ExportedProgram` inputs supply their buckets explicitly because the export records a symbolic range and Jacquard needs the discrete launch sizes. The importer orders function arguments by logical role and keeps their original parameter FQNs for binding.
- The pipeline requires two or more stages for both operand channels, because each producer and consumer can have one operation in flight. Internal `topk_task` divides `Nmax` so a top-k task can depend on a single partials event. The compiler diagnoses incompatible policy values.
- The emitter qualifies the library's `jq::warpSize` constant to distinguish it from CUDA's built-in variable. Producer register deallocation and compute allocation run inside their respective role-group branches. CUDA 12.8 emitted both register instructions with this branching structure. It discarded them when the branches joined before any of the role programs ran.
- The runtime's private extension accepts the manifest's compute capability at engine creation, and takes each weight's TMA box dimensions at binding. This provides the data required for the runtime checks and tensor-map encoding without moving manifest parsing into the extension.
- The `sm120a` descriptor records ISA features using the CUDA compute-capability table, Blackwell tuning guide, and PTX ISA. CUDA 12.8 assembles both register reallocation and tensor multicast for the target. The resident device validation in M1 covers the `warpgroup_async` target. [Compute capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html), [Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html), [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/).

### M1.5 decisions

- D1. MoESpec.from_json accepts a file path or an inline JSON object for to_json round trips. Both use the same dataclass constructors and validation. The specs directory supplies the test and measurement inputs.
- D2. jqbench binds the CUDA ordinal to the GPU UUID for nvidia-smi, uses seed 42 for x and the layer index for weights and external routing. It measures the working set on two layers first and expands the engine if the L2 rule requires additional layers. All final traffic metrics average the measured layers. Event timing divides replay times by twice the layer count.
- The latency CLI accepts scalar policy overrides and writes JSON with per-bucket timing, traffic bounds, layer counts and the measurement environment. See bench/README.md.
- D3. Tile domains use VarAttr entries. Separate IndexAttr and RowsAttr objects distinguish a scalar notification from per-row notifications. Enum attributes print as keywords in operations. Composite attributes use angle brackets when embedded in generic attribute dictionaries. Variables are local to the family. Schema.h owns fixed dimension and layout keys.
- D4. Warp IR retains tile domains and K ranges. Each role has a typed kind, each channel has a fill mode, and each argument is a variable or a descriptor field. Channel arrivals count the consumer warps of the enclosing layer configuration. Phase placement is an enum and carries no row count.
- Task arguments follow domain order. Static and block coordinates use var, chains use slot0, and token tasks use t0 and count. MMA appends len. Split ranges add kb0 and nkb clipped to the bound weight column count divided by BK. Descriptors hold at most twelve arguments.
- D5. The scheduled plan retains the source IDs buffer reference. Runtime pointer expressions and manifest input and output arrays come from buffer ABI bindings. A tokens wait supplies the combine event. Dynamic tiles pack up to two static coordinates in domain order, with the first in the high bits for two coordinates. The chains variable identifies the expert coordinate. Shared allocation follows channel declaration order.
- Each jq-lib trait declares the implemented micro-op, integer priority and ordered template parameters. Memory implementations also declare their stream and fill mechanism. The host tool serializes the template sequence as a JSON array.

### Registry calling conventions

Selection filters by micro-op, target requirements, parameter domains, N range and routing limits. Highest priority wins, with lexical implementation name as the tie breaker. Failure lists the first rejection for every candidate. The template array specifies the C++ argument order. T, BM, BK and BMw are kernel constants, N is the variant, and remaining arguments come from integer call parameters.

| Micro-op | Required interface |
|---|---|
| jq_tile.load_w | issue(slot, map, full, row, kb) |
| jq_tile.gather | issue(slot, base, stride, rows, len, kb) |
| jq_tile.mma | default construction, step(weight, activation, first), fence_accumulator(), acc |
| jq_tile.epilogue swiglu | run(acc, group, dst, stride, rows, len, column) |
| jq_tile.epilogue identity | Same argument order with the valid column limit appended |
| jq_tile.topk_select | run templated on logits type with partials, IDs, weights, token, batch, valid, Bmax, E, K, splits, renorm |
| jq_tile.combine | run(staging, ids, weights, out, token, batch, valid, H, K, tiles, sharedBase, events, eventBase) |
| jq_tile.route_plan | run(ids, valid, E, K, counts, offsets, pairs) |

### Warp configuration

Unique operand streams in program order each get one memory warp. One controller and any unused producer warps complete the first group. Policy supplies the compute group count. Every non-idle consumer releases the task ring. Compute warps release each operand slot. TMA uses the byte count from put_exit and asynchronous gather defers publication by one copy when there are at least three slots. The pair of chain_step references selects the two compute channels.
- Nmax is the largest legal policy template at or below the smaller of the chain cap and register limit. Empty intersections fail during graph-to-tile lowering.
- Row notifications stride by ComputeThreads after the compute barrier. The valid-token guard applies to every iteration, including chains longer than one compute group.
- Derived selects the register model from the optional register reallocation limits. The config realloc flag alone controls emission of the two register instructions.
- D5a. The scheduled kernel carries target_name, nvcc_arch and compute_capability for the manifest. The emitter has no TargetSpec dependency.
- The weight loader accepts BM values 64, 128, 192 and 256. The compute group count must still match the selected MMA row geometry, and both gate/up matrices must contain integral tiles.

D5b. Two activation slots require zero publication delay. WGMMA releases slot zero after consuming the next block. Deferring publication of slot one until another copy commits would require slot zero to be free already. For a two-slot channel the publisher waits for the current copy group, fences and publishes that slot. Larger channels keep one group in flight. This choice is made at template instantiation.

### Trace format

D6. Trace builds reserve a 40-byte header followed by up to records_per_warp 40-byte records per warp. The header stores the count and overflow flag. Each record holds globaltimer bounds in ns, CTA and warp indices, kind, phase, sequence, elapsed SM cycles and cycles spent waiting for channels and events. The controller measures ring publication. Consumers begin timing after dequeuing the descriptor, leaving inter-task idle time outside the record. Chrome export multiplies wait cycles by the duration per cycle of the same record.

The manifest lists roles with their kind, half-open warp range and register count, and phases with a schedule index, kind, family and placement. The controller records one interval per phase and CTA including empty submissions. Kind 0xFFFF marks these intervals. Planning has its own index, with null family and placement. Other warps use task kinds and the corresponding schedule phase.

D7. A trace summary measures elapsed phase time across all participating warps and sums their task durations separately. Controller intervals give submission spans and the plan duration. Role fractions use pooled cycles. Per-SM busy time is the union of compute intervals including waits. The imbalance denominator includes all SMs, and the tail uses compute completion times on SMs with work.

D8. jqbench.sweep ranks configurations by the geometric mean of ratios to each case winner. Repeated latency --routing options combine rows into a single file with routing and layer counts attached. The optional vLLM baseline uses the existing installation and logical gate-first weights.

D9. The register switch experiment uses 24 registers of headroom for loop state and addresses. Each phase runs five FMA rounds over the remaining independent values. The control kernels run the same work without register changes. A barrier finishes the arithmetic before timing. A second barrier closes the switch interval. One lane per group times the interval and the longest group time represents the CTA. The median uses paired differences by physical SM and phase. The final transition restores configuration A.

D10. For E1 regression diagnosis, a repeated bucket in the latency CLI denotes another full timing case in the same process. Each case captures a graph and uses the standard warmup and replay counts. A paired comparison alternates the revision measured first. The original all-bucket measurement remains the acceptance comparison.

### M2 decisions

- **M2.1** The runtime suite targets the available warpgroup ISA. Architecture-specific multicast and register-A instructions are guarded at compile time. The ISA matrix alone tests other assembler targets. A TMA destination uses explicit alignment. The vector, flag and cache-global instructions share the bulk and reduction headers. Cluster launches use one-dimensional ranks.
- **M2.2** One executable process calibrates all SMs for a batch. It reports per-SM cycles per ns and the smallest positive timer tick. The watchdog defaults to one second. CUDA events bracket each launch after preparation and any cold-cache flush. Each driver checks the GPU UUID against the CUDA ordinal and delays writing results until it has gathered its devices. If online metric discovery fails, the profiler row retains the diagnostic and timing proceeds independently. The measurement path has no reference computation.
- **M2.3** The occupancy grid can place two CTAs on one SM at low shared memory use. Coverage counts unique SMs. Graph and launch measurements use 200 KiB. The primary in the dependency experiment reserves 16 or 160 KiB. Trigger and completion offsets use the last primary CTA timestamp in each role. The secondary read span starts at the first returning CTA.
- **M2.4** Keep connected components of observed co-residency. Isolated pairs cannot establish a GPC boundary. Pair selection uses components with at least four SMs. L2 side is a relative label from the sign of latency correlation with the first SM on identical lines. Two-means clustering per SM clips only the upper one percent for classification. The raw cycles remain available. A retention hit is a page faster than the midpoint of the two control medians. The time axis starts after the first reader finishes or submits its last prefetch.
- **M2.5** P2 streams 64 pages per active group. For a 32 KiB page the two compute groups process both 16 KiB halves. Unicast latencies use each CTA's own issue time. Multicast uses the first issue in the sharing group. Slot turnover spans the final consumer release to the next observed producer acquisition, including any time the producer is busy. V2 and V4 use local release tracking on non-initiators to rearm transaction counts safely. The two V4 groups have separate storage. Only complete groups participate in the cross-component case. CTA statistics come from the final timed launch. Card rates divide logical bytes by the median CUDA event interval. Volatile sinks preserve the operations in SASS.
- **M2.6** Four lanes transpose four vector reads to form the four register-A words. Readers visit eight resident pages 32 times. The release interval uses the last completion among the peer readers in each cluster and the host observation, with no competing local reads.
- **M2.7** The continuation compares eight k16 steps with and without movement after step four. A separate library test checks bitwise continuation on all six transports. A full grid runs two simultaneous transfers per SM, leaving no spare SMs for background work. Isolated global tests sample one representative of every observed class. At full concurrency neighboring SM IDs in the measured list form pairs. Equivalent weight bytes use the full-card private 16 KiB depth-four touch rate divided by the SM count. A control measures a 50 µs background interval with the same count of streaming SMs.
- **M2.8** Reduction inputs have opposing large terms and smaller residuals. The epilogue consumes interleaved gate and up groups of eight and stores FP32. Determinism counts distinct complete output bit strings across the timed launches.
- **M2.9** A second warp bounds the unmodified Events wait by releasing the waiting warps after recording a timeout. The other flag waits check their own timers. The polling control keeps the same SM assignment with polling disabled. The distributed counter uses a two-CTA cluster.
- **M2.10** A shuffled stream contains the same number of commands for each variant. Direct controls execute the same ring protocol with one handler fixed outside the loop. The cost delta subtracts the mean of the corresponding direct medians. A handler's FMA block occupies the specified size. Disassembly and ELF symbol bounds supply the actual bytes including prologue and return. The MMA handlers alternate initial accumulation at each multiple of eight columns.
- **M2.11** Replicated planning samples routing pairs with replacement so a single hot expert can receive half of all pairs. Two prefix arrays track pair counts and nonempty experts. The planner partitions unpadded weight bytes, using 16 KiB pages and one command per intersected expert projection. Commands retain the first and last byte of the slice.

## Probes

The CUDA targets in `bench/probe` use `JQ_LIB_TEST_ARCH`. A normal build compiles the programs without running them. A device-only build needs the CUDA toolkit, CMake, Ninja and the CUTLASS submodule. It does not configure MLIR or torch. Running drivers requires the repository Python development environment.

```sh
cmake -G Ninja -S . -B build -DJQ_DEVICE_ONLY=ON -DJQ_LIB_TEST_ARCH=90a
cmake --build build --verbose > /tmp/jq-probe-build.log 2>&1
ctest --test-dir build/tests/lib --output-on-failure
export JQ_PROBE_BUILD_LOG=/tmp/jq-probe-build.log
export JQ_BENCH_DEVICE=0
```

Use an empty build directory when switching build modes. Keep the verbose log of the compilation, including ptxas diagnostics. The dispatch driver reads it for resource measurements. The binaries accept key=value arguments. For example, `build/bench/probe/p1_topology device=0 test=coverage cs=4 kb=200 policy=0` measures one coverage case. A batch uses `batch=1` with one space-separated case per input line. The common controls are device, warmup, reps and timeout_us. Each process emits a device JSON line followed by one line per case.

Run drivers from the repository root. P1 checks all visible devices. P7 runs L3 first. P2 and P7 repeat their selected comparisons on up to two additional visible devices. The following sequence assumes a clean measurement checkout without existing M2 outputs and stages the inputs outside Git so one driver cannot change the next driver's stamp.

```sh
set -euo pipefail
export JQ_PROBE_INPUT="$(mktemp -d)"
for probe in p1_topology p7_l2 p2_pages p3_remote_read p4_state_move p5_reduce p6_signal p8_dispatch p9_plan isa_matrix
do
  "reports/m2/experiments/$probe/run.sh"
  mv reports/m2/results/*.json "$JQ_PROBE_INPUT/"
done
mv "$JQ_PROBE_INPUT"/*.json reports/m2/results/
```

For a rerun after publication, use the code commit on the first line of `reports/m2/check.log` in a separate worktree. The four top-level JSON fields are stamp, device, config and rows. Each row records its coordinates and status. A timeout includes the waiter and observed and expected state. A profiler diagnostic belongs to the separate ncu row. Tensor bandwidth uses decimal GB/s and TB/s. Storage sizes use powers of two. All experiment grids and postprocessing reside in the corresponding run.sh and in `bench/probe/driver.py` and `topology.py`.

### M3 decisions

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
  - Commit: this change

- M3-D47 Inline code accounting
  - Where: §§6.4, 7.5 and 15.2, reports/m3/experiments/e4_code/measure.py
  - Options: Split out functions for resource accounting or inspect production line tables
  - Choice: Use cuobjdump for instruction sizes and join program counters to nvdisasm inline frames and live counts. Attribute instructions to the outermost L2 frame then L1. Retain unassigned code in the kernel total.
  - Evidence: ptxas emits allocations and spill bytes for the enclosing function. Taking handlers out of line would change that function and break the WGMMA constraint.
  - Impact: Per-handler peak liveness and local instructions are diagnostic proxies. M5 should replace the small-probe size estimate.
  - Commit: this change

- M3-D48 Claim location control
  - Where: §15.2 E3, bench/probe/p6_signal.cu and e3_calibration/claims.py
  - Options: Leave the single-issuer discrepancy unexplained or vary the location with the same contention kernel
  - Choice: Expose a bounded offset into the counter allocation. Sweep every 127th line over 4096 lines, keeping issuer, work array, instruction sequence and operation count constant. The untimed gate shifts with the counter.
  - Evidence: The original M3 claim median differed by more than 10 percent from M2 P6. A sweep within a single allocation can bound address sensitivity. Historical physical addresses are unavailable.
  - Impact: Keep the original profile intact. M5 may account for location dependence.
  - Commit: this change
