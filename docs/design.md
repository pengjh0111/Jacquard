# Jacquard design

Jacquard compiles one BF16 mixture-of-experts layer into a persistent
cooperative kernel on one GPU. Routing can be internal (softmax and
top-k) or external (IDs and weights). Routed experts and the optional
shared expert use SwiGLU. Each call has one launch. The layer input
sets a maximum token count for storage, while actual token counts
determine how much work each expert needs.

## Heddle IR

Jacquard registers four dialects in the Heddle C++ namespace. The
migration changes text and primitive keys together. Regenerate IR and
installed manifests with the same compiler. Pass options, project
attributes and Python APIs are unchanged. The rename itself kept the
schedule and calibration formats. The subsequent execution changes
require schedule v7 and continue to use calibration schema 6.

| Previous text | Current text | C++ namespace | Responsibility |
|---|---|---|---|
| `jq_graph` | `dynamic_graph` | `heddle::dynamic_graph` | Dynamic domains, routing and contributions |
| `jq_tile` | `tileview` | `heddle::tileview` | Accesses, decomposition and dependencies |
| `jq_warp` | `warp` | `heddle::warp` | Participants, primitives, resources and handoffs |
| `jq_sched` | `execplan` | `heddle::execplan` | Bindings, synchronization and storage |

### Grouped row identity and fixed execution

A record carries its logical source slot `t * top_k + j`. The Plan
stores that key at an expert-local row q. The local order is defined
by the actual device append. Gather divides the key by top_k to get
the token. Packing, when selected, writes a separate dense buffer at
`prefix[expert].tokens + q`. Hidden storage uses the same grouped row.
The weighted Down epilogue scatters back through the original slot.
Different valid slots can carry the same external expert ID. The
internal top-k operation emits distinct experts per token. The Plan
therefore reserves different record strides for the two entry points.
Both paths bound the live aggregate by the number of valid slots.
Only the final consumer folds those slots in increasing j order.

A tileview access refers to a buffer and version with a typed row map,
effect, element offset, pitch and alignment. The current handlers accept
the dense, grouped, gathered, scatter and interleaved-weight forms
verified by the contraction, Plan and combine operations. Unsupported
strides and offsets are errors. A View is an address relation. The
selected packed strategy is responsible for the actual movement and
its readiness event.

TileEvents establishes symbolic writers and readers. TileDecompose
carries hidden coverage into the candidate menu. TileToWarp binds the
chosen scope and record geometry. At execution, each merged band
publishes only after the FP32 fixup, SwiGLU, store and proxy fence.
A routed Down cut [a,b) in a P-page input with H merged bands requires
band indices [floor(aH/P), ceil(bH/P)). Acquire the intersected masks
in each token block of the lease before requesting its first window.
Shared work uses a full target. Frame reuse, final slot readability,
combine ticket completion and global lease completion remain distinct.
A CTA barrier cannot publish a value to another CTA.

The default schedule uses one control item to advance disjoint direct
intervals. Shared and routed Up precede their consumers in each local
order. A blocked lease owns no new window. Within the CTA, eligible
workers still acquire feed, chain, combine and control tasks using the
validated masks and participant counts. Queue dispatch can be selected
at compile time for transfer, borrowing or automatic register modes.
A physical group number selects the resources of a collective. It does
not choose its work kind. Window rotation retains ordered retirement
and changes permission to use a released low run only under the
sole-issuer rule in Dispatch::firstRequest.

## Compiler pipeline

The frontend exports real and meta blocks through the same operations.
The importer maps parameters by signature, checks graph structure and
emits dynamic token dimensions. Reference operations run only in tests
and benchmark admission.

| Pass | Responsibility |
|---|---|
| jq-attach-specs | Attach target, queried device, policy, registry and calibration path |
| jq-graph-normalize | Normalize internal and external routing into a layer |
| jq-graph-layout | Interleave gate and up rows and assign weight layouts |
| jq-graph-to-tile | Materialize buffers, contractions, selection and combination |
| jq-tile-events | Derive producer and consumer relations |
| jq-tile-decompose | Build the legal menu of MMA shapes and activation strategies |
| jq-choose-capabilities | Read prices and policy, select capabilities, expand runtime tables and validate overrides |
| jq-tile-to-warp | Bind work types, register modes, pools, lease lines, static work and controller |
| jq-warp-workers | Connect work kinds and handler instantiations |
| jq-warp-to-sched | Size workspace, shared memory, events and launch intervals |
| jq-emit-cuda | Instantiate the jq-lib worker, write the manifest, schedules and compile report |

The chooser combines the [measured costs](calibration.md) with a
closed-form estimate of expert demand. The driver assembles individual
register regions before selection and rejects unsafe complete entries
after emission. Device code alone decides
ownership. The legal resource checks are independent of calibration.
A [v7 schedule](schedule.md) records both compiled capabilities and
runtime decisions that can be changed by updating tables. The
instruction budget can partition the variant list into disjoint sets.
Each entry covers a contiguous interval of possible input lengths
and has a strategy for every expert count through the storage limit.

## Launch and workspace

The engine loads each entry and checks active cluster capacity with
the real function, CTA dimensions and dynamic shared memory. A call
chooses the interval containing the input tensor length. The device
valid-token scalar can be smaller, including during graph replay.
Invalid rows are zeroed. The workspace and runtime table have stable
addresses. Serialize invocations, table updates and graph replays
using stream order or events. Capturing two engines gives each an
independent workspace.

A CTA can prefetch router weights and the configured expert prefix
before waiting for its predecessor. Reads and writes of the workspace
follow that wait. One CTA is launched per SM, including an optional
controller at the end of the grid. Logical worker IDs are CTA ranks.
No physical SM placement order is assumed.

The engine allocates initialized storage once. Lease states contain a
32-bit invocation generation, two state bits and a 30-bit owner. A stale
word denotes the bootstrap grant or an unassigned suffix entry. The
event array has two banks including the departure word. The engine
zeros both and initializes two words for generation and bank selection.
After predecessor wait each CTA reads the stable selector. Before
departure every CTA clears its strided portion of the other bank,
synchronizes its threads and performs a GPU-scope arrival. The final CTA
flips the selector and advances the generation. Lease words are cleared
only at generation wrap. Both a fresh zero generation and the successor
of UINT32_MAX use generation one. Bank choice is independent of parity.
A worker initializes local cursor and queue state on entry. Old mailbox
payloads are unreachable until the new bank publishes a receipt.
Independent workspaces are required for concurrent replay. Plan logging
uses a separate tensor allocated only for a diagnostic call.

## Three levels of scheduling

### Opening and replicated bootstrap

Each CTA initializes its local execution state after the predecessor
wait. The shared expert has a static cyclic assignment. A worker with
a first static fragment can prime it before routing starts. The router
scratch and operand storage coexist. Only the controller state and
expert state use overlapping storage.

The device valid prefix selects the first inclusive router range
covering it. Zero uses the first range with no live rows. Only the
maximum split count reserves space. The internal route partitions dot products over global warps for GEMV
or global warpgroups for MMA. A GPU counter publishes the FP32 partial
logits. Selection partitions tokens by global warp index with a grid
stride. External selection reads the supplied IDs and weights. Each
valid pair claims an expert-local position by atomic increment and
stores the original token and choice as a single index. Publication
follows the list writes. Every CTA acquires the completed count and
runs the same [bootstrap](../lib/jq/l2/ctrl/bootstrap.cuh).

Both projections have independent price axes. The key order is
projection, static before routed, expert, weight row block, token
block and first page. Two adjacent token blocks of a row can reuse
the same weights in L2. Each CTA looks up the shape and strategy
by expert count. It scans pairs of unsigned 32-bit costs, token
counts and pairs of lease counts. One unit spans all K pages at one
row and token coordinate. A lease groups complete units or covers a
page slice of one unit. Units of the same expert and phase share the
same cuts. The phase target is limited by the price available per
minimum lease. The denominator uses the launch grid for reproducible
cuts when the controller count changes. Actual worker count determines
the water level.

An equal base table yields a round-robin high prefix and a low suffix.
Each projection independently fills the low suffix to the next breakpoint
then divides remaining price over all workers with integer ceiling.
A general table preserves the original worker order. For each candidate
static load L, the responsible thread computes
the price required to fill lower loads up to L. A maximum scan finds
the highest affordable level. Distributing the remainder over workers
at or below that level gives the final capacities. Their prefix sums
define two intervals per worker. A lease belongs to the interval
containing its starting price. The final suffix can be left unassigned
when a controller exists. Static loads enter the level calculation
separately. The cost scan and lease
scan traverse the same distributed expert segments. The compiler
bounds phase sums before launch.

`Bootstrap::create` is the single device decoder for static and
routed leases. It uses the count-derived prefixes and arithmetic
inside the matching expert. The worker and controller share that
decoder. No host implementation assigns or simulates leases.

### Grants and progress

The optional controller occupies the last CTA. Worker progress
contains the completed price, completion and issue counts, idle
state and sample time. Threads estimate remaining service with FP32
rates. The CTA reduces the predictions to possible donors and
receivers. The elected lane uses the cumulative price of the
unissued suffix outside the horizon to search for transfers.
The transfer loop is serial within each chosen pair. After a
successful grant CAS it records the transfer and publishes the ID
into a bounded phase ring. Received grants have a separate cumulative
price index. A worker can consume a receipt by matching an implicit
key. Its price may remain live after the ring slot is free. Reduction
therefore checks both capacities, reclaiming expired entries before
a transfer. Each later transfer in the same suffix checks the remaining
capacity again. Unissued grants can move again. A low remaining price can also
qualify a worker for the next unassigned grant.

The [local set](../lib/jq/l1/local_set.cuh) merges four implicit
ranges with a bounded ordered array for transfers. A sliding bitmap
remembers holes and local prefetches. Issue examines up to the
configured scan limit in key order. A packed input needs the expert's
pack count. A down lease needs all distinct hidden blocks in its
extent. An unmet condition can trigger an L2 prefetch without
reserving shared storage. A successful issue reserves an entire
window and wins the ownership CAS. Losing the CAS returns the
window and removes the stale local candidate. An issued lease does
not wait for another CTA to produce an input.

### Executors

Direct expansion takes place before normal selection. Warps take
turns updating the local descriptor state under a short lock, then
prime their own fragments outside the lock. During steady operation
a single circulating control item handles retirement, expansion and
mail. A worker with no local work checks global completion at its
poll interval. The controller and workers remain resident until all
leases have completed.

A register mode assigns a cap to each warpgroup. A high enough cap
permits an MMA executor. A light executor chooses warp work. In a
paired mode one leader claims the whole cooperating fragment and
broadcasts to both groups. The capability mask and the ready queues
govern selection. Priority is eligible feed, chain, combine and
control. The elected warp executes a claimed short item. With borrowing
enabled, other eligible warps may each claim at most one combine or
control item before the next collective rendezvous. The circulating
control descriptor is unique. A chain consumes the full group, or both
groups for a pair. Delegated feed can wait for empty and stays outside
the borrowing set. Its consumer must already have started. In an
all-self layout every group may run a chain. Each chain supplies and
drains its own finite window before returning to selection. At most F
frames can be outstanding before the control descriptor must run. The mode decision uses the next lease's variant gain
weighted by the bounded number of units in that lease. A switch
drains live frames, restores the starting caps and synchronizes
the CTA before entering the next region.

## Operands and completion

A [page window](../lib/jq/l1/page_pool.cuh) is a contiguous run of
allocation units with a stride per page. A bitmap CAS either claims
all D slots or changes nothing. The leading run can hold a maximum
window. A later expansion cannot allocate from it. The window remains
with the fragment through preissue, execution and retirement.

The [fragment loop](../lib/jq/l2/mma/fragment.cuh) waits once on the
full barrier for the combined weight and activation page. A TMA
arrival accounts for weight bytes. The activation side supplies
32 arrivals through gather, dense copy or compensation for resident
input. Each empty barrier has eight arrivals. A single group contributes
two per warp and a pair contributes one. Phase bits follow physical
slots across reuse. Following the WGMMA wait, the retired page is
available for refill at distance D. A self-supplied chain issues the
next transfer from its first warp. A delegated supplier becomes
eligible when its consumer starts. Remaining committed groups drain
before retirement.

The activation table supports page gather, resident input for a
single token block, two row blocks sharing the activation and
parallel packing. Each CTA can pack a subset of compact rows after
bootstrap. Down projections load compact hidden rows by TMA.
Row-major tiles interleave gate and up in the M dimension. A
token-major tile instead pairs accumulator columns eight apart.
A cooperating pair can share weights across token blocks or
activations across rows.

A split unit writes only active FP32 elements. Logical token position
comes from M on a transposed tile and N on a row tile. Each half retains
its own row or token offset. The winner rereads every part, including
its own, from the compact snapshot. The last arrival
adds them in page order. The up epilogue computes SwiGLU, stores
compact hidden rows, fences the async proxy and publishes readiness.
The down epilogue stores weighted BF16 slots. A combine item
contributes to the completion count of each affected token and
64-column panel. The last arrival reads vectors in choice order,
adds the optional BF16 shared output last and stores the rounded
FP32 sum.

### Tail and publication order

A local ring of F+1 unit records is reserved in expansion order before
any frame publication. Each record contains the lease ID, price,
last-unit marker and numerical completion flag. A chain synchronizes
all epilogue writers before its leader publishes a combine item under
the queue's CTA release/acquire lock. That item carries the token-list
position, live length, row, panel count and ticket index. Token lists
and weighted slots remain in the workspace. The leader releases the
physical frame only after publishing the snapshot. The consumer never
dereferences the old frame. Every contributor performs a GPU-scope
returning arrival for its own token and panel. Winner lanes converge
before reading each other's published slots. The warp synchronizes
after the last store before releasing the numerical ticket.

A single control executor retires physical windows in order after
frame and feeder completion. It separately acquires numerical records
up to the physical cursor. This covers a consumer finishing before
the producer returns. A record cannot alias a later ticket while it
is outstanding. When a last-unit record retires, all older units are
complete. Only then may table.complete linearize, progress advance
and globalDone notify. Positive pack increments follow the writers'
CTA rendezvous. Hidden publication follows the async proxy fence.
Every consumer acquires each required block. Ownership changes use
the generation-tagged lease CAS. A progress estimate cannot authorize
issue, migration or exit.

## Progress argument

Assume cooperative residency of the entire grid, eventual execution
of ready warps, eventual completion of submitted memory operations
and fair acquisition of short locks.

1. **P1.** Edges run from opening or packing to up work, then from
   up work to down work. A transfer changes ownership and preserves
   the key. A bounded scan selects the smallest ready candidate
   examined. Later grants can insert earlier keys.
2. **P2.** Issue checks all external producers before taking the
   window and changing grant state. Once issued, a fragment can wait
   on its own transfers and local executor cooperation only.
3. **P3.** Nonfinal partial and choice arrivals publish and leave.
   The last one performs the ordered reduction. No contributor
   retains its executor while waiting for another SM.
4. **P4.** Grant movement, issue and completion use the invocation's
   state word. Only a successful transfer publishes a receipt. Each
   stale copy loses issue unless its worker has become the owner
   again. Consumption frees ring space. An exhausted credit index
   prevents a transfer before the CAS. Issue frees a credit at the
   next compaction. Global termination counts
   completed leases. Without a controller the unassigned fraction
   must be zero.
5. **P5.** Queues order fragments by lease ID and frame sequence.
   Supplier selection searches the whole bounded feed queue for
   eligible consumers. The mask check requires independent supply
   or more eligible supply groups than active frames. A pair has
   one claim. A mode change waits for physical and numerical drain.
   A full ticket ring blocks expansion. It leaves a combine queue with
   one reserved position per ticket and at most one contribution per
   ticket. No claimant holds a queue lock across a group barrier.
   Each bounded borrowing round closes even after failed claims.
6. **P6.** Expansion takes a complete window. A successor may use
   only space outside the reservation. A running fragment recycles
   its own slots without another allocation. Release follows the
   final empty arrivals, feeder drain and transfer of any pending sum.
   Numerical retirement and stop wait for the sums themselves.

Consider the least unfinished key. Its upstream dependencies have
completed, or independent opening work is still publishing them.
If issued, local service and window recycling let it finish. If
granted, earlier stale descriptors retire by CAS and the lease
reaches the front of its owner's scan. If unassigned, the controller
can grant the first remaining key once preceding work drains. Repeat
over the finite set of leases.

This argument for repeated migration also needs eventual stability
of the least grant until its owner attempts issue. A positive horizon
protects front work. With zero horizon, a per-round limit alone does
not prove that a lease cannot move indefinitely between rounds.
The aggressive test exercises this case. The stress result is
empirical evidence for that extra fairness assumption.

## Determinism

The variant table, phase totals and common cut rule fix the arithmetic
for an expert and projection. Lease placement and supply do not
participate in the reduction. Each partial has a unique destination.
The last writer adds the same ordered sequence of FP32 contributions.
Choice slots have a fixed BF16 rounding point and the shared
contribution is last. Atomic append order changes where a token
appears in a tile. The token-position test checks invariance with
other rows present. The unchanged router oracle appears below.

Bitwise comparisons across schedules require identical reduction
boundaries. The width tests distinguish equal-cut shapes from
configurations whose grouping changes. The latter are also checked
against the numerical reference. Activation overrides that change
row shape or induce other cuts must be classified separately.

## Observability

`Engine.observe` accepts a caller-owned contiguous CUDA int64 array
with shape `(grid, 9)`. Columns record entry, predecessor readiness,
logits publication, visible counts, bootstrap, first page, first
chain, last fragment and exit. A missing page, chain or completion
has value zero. Static issue may precede counts. The normal launch
does not supply this tensor. The workspace and optional buffers can
remain at stable addresses during graph replay.

`dump_plan` captures forecasts, leases, hidden publication times,
pack publication and each transfer with its receipt. The plan
checker verifies coverage and dependency properties from those
records. Trace builds record one interval per item. Page waits
accumulate in local counters. The timeline tools report the two
phases and exclude the controller from the worker tail.

Debug control writes its last local state to mapped host memory.
Each range contains start, end, stride and the issued bitmap.
Each live frame includes lease, unit, first page, page count and
window base. Incoming IDs, the free-unit bitmap and issue and
completion counts describe the last control handoff. This sample
can predate a stalled local operation. A device timeout publishes
the first failure. The test process also uses an independent timer.

### Router arithmetic and conformance

Each split computes an FP32 dot product in its K interval. GEMV uses warp
FMA and a shuffle reduction. MMA uses WGMMA. SELECT adds FP32 partials
in ascending split index, then rounds once to the specified logits type.
Equal rounded scores prefer smaller expert IDs. Subtract-max, expf, the
denominator, probabilities, optional selected sum and division use FP32.
Completion order never enters either reduction.

For finite normal inputs let u = 2⁻²⁴ and γ(n) = nu/(1 − nu). Products of
two input significands fit FP32. A contribution crosses at most H/s FMAs
and s − 1 split additions. Applying the rounded-operation bound along each
path and summing absolute errors gives γ(H/s + s − 1) Σ |xᵢ wᵢ|. The common
oracle uses H as a schedule-independent upper bound. The warp GEMV tree
also fits this path bound. WGMMA internal rounding is modeled by this
envelope, not asserted to implement sequential FMAs.

Round both endpoints about the double dot product. Setting selected scores
to their upper bounds and all others to their lower bounds is the most
favorable assignment for the proposed set, so a stable top-k on this
assignment is necessary and sufficient for membership. For a selected
weight fix its own logit low and the remaining logits high for the lower
bound, and reverse these choices for the upper bound. With renormalization
only selected terms remain in the real-valued ratio. Use relative slack
γ(E + 8 + r), where r is K + 2 for renormalization and zero otherwise,
plus u times the range of logits for the shifted subtraction and one
FP32 normal minimum of absolute slack. This conservative model budgets
linear summation, two divisions, exponential rounding and the selected
sum. Tests compare expert outputs using the actual selected IDs and
weights, at unchanged expert tolerances.

## Decisions

### How to read historical decisions

The M3 through M4.6 entries below retain their original wording.
Use this crosswalk for superseded mechanisms. Earlier arithmetic
and benchmark admission conventions still apply.

| Historical choice | M5 replacement |
|---|---|
| Per-size launch ABI and variant pruning, M3-D09, D15, D25, D39, D47 and M4.6-D35 | M5-D12, D13, D21, D24 and D25 |
| Fixed producers, private operand storage and pairing, M3-D26–28, M4.5-D08, D10, D15 and D21–23 | M5-D02–04, D09, D16–18 |
| Router ownership and planning publication, M3-D17, M4.5-D13–17 and M4.6-D07–14 | M5-D07, D08, D10 and D22 |
| Cut ownership and cluster transfers, M4-D01–12 and M4.6-D34 | M5-D06, D11 and D14 |
| Tail tickets and publication, M3-D48 and M4.6-D15, D36 | M5-D05 and D19 |
| Original schedule and search, M4.6-D01–05, D21 and D28–30 | M5-D12, D21, D24 and D27 |
| Dispatch, work prices, forecast and trace accounting, M4.5-D03, D19–20 and M4.6-D17–19, D22, D31–32 | M5-D15, D23, D24 and D26 |


Decisions for previous releases remain in their milestone reports.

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

### M4 decisions

- M4-D01 cluster.size and launch attributes
  - Where: §§3.3, 9.1 and 10.4, policy.yaml, ObjectLowering.cpp and runtime/csrc
  - Options: Use a compiled-in shape or one launch config for both occupancy checks and execution. Choose one or two CTAs by default.
  - Choice: Use the launch attribute with size two. Take resident cluster count from the device snapshot. Check the actual loaded function with the same attributes, threads and shared bytes. Keep physical SM count separate from grid size.
  - Evidence: M2 K1–K4 measured full coverage at two and demonstrated cooperative launch with PDL. test_cuda_graph exercises the attribute tuple.
  - Impact: M5 must replace the cluster policy. The rank is the cluster index times cluster size plus the intra-cluster rank.
  - Commit: 4305f1a

- M4-D02 State transfer lifetime
  - Where: §§9.2–9.3, lib/jq/l1/state_transfer.cuh and docs/plan/todo_v3.md
  - Options: Reserve a local slot per sender or grant senders access in order.
  - Choice: Grant credit for one receiving slot per worker. Use a fresh global slot per sender. Defer local suspend and resume and omit mid-kernel register changes.
  - Evidence: test_state_transfer repeated bit comparisons across all three scopes. No config requests other register allocations within a kernel.
  - Impact: M5 should revisit local suspension only with a consumer.
  - Commit: bf7e713

- M4-D03 Stable page boundaries
  - Where: §§9.2 and 11, plan_lines.cuh and partial.cuh
  - Options: Allow independent thresholds to cross or take the monotone envelope. Store peer lists or reconstruct them from boundaries.
  - Choice: Take the prefix maximum of snapped CTA boundaries with separate maxima for intra-cluster and inter-cluster edges. Clamp WG edges inside the CTA interval. Reconstruct nonempty peers and reduce in increasing page order after the owner's own fragment.
  - Evidence: test_plan_lines compares page coverage on all distributions. test_partial uses a cancellation case that distinguishes the order. The scratch test initially misaligned its float4 slot and passed after 16-byte alignment.
  - Impact: M5 replaces the equal division and fixed Q16 thresholds. The ordering invariant remains.
  - Commit: 1354a3d

- M4-D04 fixup.sigma_cta
  - Where: §§9.2 and 10.4, policy.yaml and ObjectLowering.cpp
  - Options: Split within CTA by default or preserve unsplit work.
  - Choice: Use 1 in units of a row, with strict less-than snapping.
  - Evidence: No measurement. This preserves M3 owner geometry unless cuts are requested.
  - Impact: M5 replaces the CTA threshold.
  - Commit: cdb4f7c

- M4-D05 fixup.sigma_cluster
  - Where: §§9.2 and 10.4, policy.yaml
  - Options: Enable remote handoff for the default two-CTA cluster or require an override.
  - Choice: Use 1. A value of zero leaves any page boundary unchanged.
  - Evidence: No measurement. This isolates the default cluster launch from the transfer cost.
  - Impact: M5 replaces cluster snapping.
  - Commit: cdb4f7c

- M4-D06 fixup.sigma_global
  - Where: §§9.2 and 10.4, policy.yaml
  - Options: Start with partial rows or align to complete rows.
  - Choice: Use 1. All three thresholds accept floats in [0,1] and lower to Q16 for integer device planning.
  - Evidence: No measurement. Thresholds above half snap all cuts including ties.
  - Impact: M5 replaces GPU snapping.
  - Commit: cdb4f7c

- M4-D07 fixup.push_max_bytes
  - Where: §§9.2 and 10.4, policy.yaml and partial.cuh
  - Options: Allow the largest tile or cap at an intermediate size from P4.
  - Choice: Start at 8192 bytes. Only the final worker in the CTA directly preceding the owner CTA can push remotely. Additional senders use independent global slots.
  - Evidence: M2 K11 includes 8 KiB. Forced trace and test_state_transfer distinguish the scopes. No optimality claim.
  - Impact: M5 should cost individual senders.
  - Commit: cdb4f7c

- M4-D08 Cut storage and activation consumers
  - Where: §§6.3 and 9.2, Geometry.h, ObjectLowering.cpp and WarpToSched.cpp
  - Options: Pair adjacent activation consumers or keep private rings. Allocate slots per edge or per worker.
  - Choice: Use private activation rings for unequal page intervals. Cap receiving storage at half the CTA budget and choose the largest fitting power of two subject to register constraints. Use one receiver slot per WG and one global fragment per worker per projection. Trace one sending leader per move.
  - Evidence: test_partial, test_plan_lines and forced trace on Qwen3. Sharing a ring across workers with unequal page intervals would release unconsumed slots.
  - Impact: M5 must include receiver storage and variant changes in comparisons.
  - Commit: cdb4f7c

- M4-D09 Prefix ownership and transfer
  - Where: §§9.2 and 10.2, plan_lines.cuh and partial.cuh
  - Options: Use blocking local credits between static owners and dynamic consumers or independent publication per expert.
  - Choice: Remove P pages from the first row of each active expert before partitioning. Map compressed coordinates with per-expert endpoints. Publish a prefix fragment to an independent global slot and add it before all regular senders. Inactive experts consume a DROP.
  - Evidence: test_plan_lines reconstructs the compressed temporal order and inactive assignment. Static owners can be in cyclic order relative to consumers. A blocking send before regular commands could deadlock.
  - Impact: M5 must account for publication cost and revisit local prefix handoff.
  - Commit: 7e734d3

- M4-D10 sharing.order
  - Where: §10.1, policy.yaml and PlanLines
  - Options: Spatial or temporal reuse per bucket.
  - Choice: Default to spatial to preserve the original ordering. Accept one entry per bucket as well. Within paired activation groups, temporal order traverses token blocks within a row pair. Weight fills use evict_last for reused experts and the prefetched first row, otherwise evict_first.
  - Evidence: test_plan_lines checks the temporal page order. M2 K17 measured L2 hints on weight streams. No measurement establishes a preferred activation hint, so activation gathers retain their default.
  - Impact: M5 replaces the fixed order and should measure activation reuse.
  - Commit: 07858d3

- M4-D11 prefix.pages
  - Where: §10.2, policy.yaml and RoleLoops.h
  - Options: No prefetch or a positive page count.
  - Choice: Use zero. Positive counts assign W13 experts round-robin with one strided prefetch per weight row for the L2 form.
  - Evidence: No measurement. With sparse routing, static pages also cover inactive experts. E1 separately measures the cost.
  - Impact: M5 selects the length.
  - Commit: 07858d3

- M4-D12 prefix.ring
  - Where: §10.2, policy.yaml and Geometry.h
  - Options: Enable by default or require an explicit positive page count and ring request.
  - Choice: Default to false. Reserve separate static ring slots per CTA so that router and shared work never wait on unresolved prefix occupancy. Prepartition expert assignments between the compute WGs. Require a nonempty W13 suffix. A slot is released by either the owner of a prefix command or DROP.
  - Evidence: Forced skew execution and test_plan_lines. Shared memory accounts for all slots including inactive assignments.
  - Impact: M5 must include reserved bytes and prefix transfer cost.
  - Commit: 07858d3

- M4-D13 Calibration grid and timing boundaries
  - Where: §4, bench/calibrate and CostModel.cpp
  - Options: Use nominal delays or bin measured issue-to-issue ages. Use sender start or last contribution for reduction.
  - Choice: Use 30 repetitions, five cache treatments and seven age bins from 0 to 200 microseconds. Reverse the second traversal to sample short ages on large sets. Reduce each repetition before computing percentiles. Use last contribution to completion for reduction and secondary entry minus primary end for PDL.
  - Evidence: P7 records both issue times and the initial scan duration. A forward traversal of 16 MiB can itself exceed a requested short delay. TestCostModel checks all six queries.
  - Impact: M5 must price these timing boundaries consistently. Cache hit classifications use the midpoint of two latency baselines.
  - Commit: f1badd7

- M4-D14 Forced mechanism coverage
  - Where: §§12–13, tests/e2e/test_mechanisms.py and tests/lit
  - Options: Compile the entire Cartesian product or force each path in a matrix across all distributions.
  - Choice: Use five configurations for both synthetic internal distributions and the five external Qwen3 distributions. Include both large buckets. Require explicit move and DROP trace evidence at B=1. Check order and repeatability on every case. Keep the complete suite in check.sh.
  - Evidence: The 85 cases passed as an isolated suite in less than two minutes. The negative target test checks both the pruned menu and registry error.
  - Impact: Keep path evidence when M5 replaces manual policies.
  - Commit: ddc8d8d

- M4-D15 Ordered prefix handoff supersedes M4-D07 and M4-D09
  - Where: §9.2 and §10.2, plan_lines.cuh, partial.cuh and RoleLoops.h
  - Options: Publish all seeds first through global slots or interleave active seeds by expert.
  - Choice: Emit a seed immediately before ordinary work on its expert. Inactive entries DROP. Use the same scope rule for seeds and ordinary fragments with one remote sender per owner. Choose the last nonempty remote interval if no seed uses that slot. A self transfer does not wait on itself.
  - Evidence: test_plan_lines compares seed recipients to observed owners. Scratch trace and reference checks passed for skewed Qwen3 with temporal order, ring prefixes and simultaneous cuts at valid counts 1, 7, 64 and 1000.
  - Impact: M5 must preserve a common order for blocking transfers.
  - Commit: 1c6d23b

- M4-D16 Matched mechanism comparisons
  - Where: §§10.1 and 15.3, reports/m4/experiments
  - Options: Compare complete configurations only or include a control for each mechanism and isolate the activation cache hint.
  - Choice: Measure natural routes for the sweep. Add repeated external experts for order. Compare activation hints in ABBA order using a temporary include overlay, leaving jq-lib unchanged. Reuse the exact clean-gate test outcomes for determinism. Measure 20 traced launches per balance point.
  - Evidence: The all-same distribution guarantees repeated pages in both large buckets. Measurement-only scripts avoid checking product outputs.
  - Impact: Retain both distributions and control points for M5.
  - Commit: c3384da

- M4-D17 Cost comparison boundaries
  - Where: §15.3 E2, experiments/e2_costs
  - Options: Time a whole MoE or use separate samples of P4, P5 and P7 with explicit model queries.
  - Choice: Use jq-test-cost-model for estimates. For hinted prefixes, combine the predicted hit fraction at the mean in-range page age with the two first-page estimates. Record the hint issue span separately.
  - Evidence: The model predicts hit probability. It has no independent hint issue term. Comparing the read after the hint is possible within the existing interface.
  - Impact: M5 needs an issue cost and a model for concurrent traffic.
  - Commit: c3384da

- M4-D18 Activation caching at the gather boundary
  - Where: §10.1, lib/jq/l2/mem/gather_rows.cuh and docs/design.md
  - Options: Use cp.async with its default policy or issue the same gather with evict-last.
  - Choice: Keep ordinary cp.async on activations. Require a consistent improvement across the sampled sizes to apply one hint globally.
  - Evidence: M4 E1, results/e1_activation.json. The two-run means of graph medians, default/hinted microseconds at B=1,64,1024, were 56.15/55.64, 1177.19/1224.18, 2737.76/2770.51. The paired order controls some timing drift. This run uses two layers and three buckets.
  - Impact: M5 may revisit per-bucket hints. Weight cache policy is independent.
  - Commit: 039fc8f

### M4.5 decisions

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

### Progress of the static streams

The static table orders router work by split, row and block, then SELECT
by token offset and shared projections by line, row, block and page.
A replica has one local issuing group. Its final SELECT publishes local
visibility. Distributed selection counts only units intersecting valid
tokens. All router work on every group precedes that group's first
selection. Thus producer entry into planning never needs a fill which
it would issue only after planning.

For routed commands, compare the expert ranks by count and then ID when
requested. Phase places the line before rank and merged places rank
before the line. Spatial visits block before row. Temporal reverses these
two components. Increasing page completes the key. Both worker
projections of a merged interval are monotone. The owner of the last
page receives earlier fragments in page order. Seed pages come first.
A W2 wait and its activation fill wait only for W13 notifications of
the same expert. Shared W2 waits only for shared W13.

Consider the smallest unfinished command key, breaking ties between
independent workers arbitrarily. By I1 all event producers for this
command have finished. Its fill waits only for those events and older
FIFO positions, including both partners for paired activation. Producer
polling (I3) advances every ready ring. Depth exceeds the number of
in-flight groups, so the next page can issue after earlier uses drain.
A prefix seed has dedicated storage and DROP drains only its own load.
Ordered static queues (I2) ensure no larger static command can stand
ahead of this command. Static work cannot wait for a claim (I4).
Once static work drains, the least unissued ticket can be claimed.
Issued tickets run in increasing order per worker and lookahead only
publishes later fills. Under fair execution of resident CTAs, induction
over the remaining keys establishes progress.

Each local receive slot has one invocation-long credit. The slot is
indexed by line and sending group within the destination CTA. A
contiguous worker interval can have only one incomplete trailing row
per projection, including a projection of a merged interval. A local
sender precedes the last logical worker, leaving that worker's slots
for the sole nonempty interval ending exactly at the CTA's starting
boundary. Empty intervals never send. Partners use distinct slots.
Prefix fragments use independent global positions indexed by expert
and partner, even for a same-CTA prefix. Ordinary global fragments
use line and source worker. Thus no two writers can consume one credit.
A sender publishes without waiting for the receiver. The last fragment
waits only for publications with smaller page keys, in increasing order.
Cluster stores complete against the owner's full barrier. The final
cluster barrier preserves the storage lifetime. The plan checker verifies
slot uniqueness and publication order on the exported queues and runs
two randomized interleavings and a largest-key-first execution.

- M4.6-D15 Claim publication and storage
  - Where: WP20 §12.4
  - Options: Recycle entries or use a statically bounded claim area
  - Choice: Append to the existing worst-case workspace slices. The CLAIM entry hands ownership to one leader. Keep static tail snapshots for export. Use the invocation counter reset by the last CTA.
  - Evidence: Any stream can own the entire domain under explicit initial loads. Removing whole experts from the static domain frees at least one slot per claimed row. Lookahead changes publication time only.
  - Impact: M5 selects phi and lookahead. Initial claim legality uses unpaired streaming rows without ring seeds to preserve single-writer handoff.
  - Commit: 43bca98


The claim pool contains complete rows. Its W2 suffix starts at or before
its W13 suffix. A static W2 therefore depends only on static W13. Claim
tickets advance in key order. Each pool dependency either points into
the static domain or to a smaller ticket. In particular an earlier
ticket cannot be trapped behind a later one on the same worker. The
last CTA clears the pool counter alongside the event counters.

The planner freezes the three static tails before publishing CLAIM.
The leader appends to those streams only after acquiring that command.
The capacity bound reserves one entry per row of the entire two-line
domain plus static work, waits, CLAIM and END. Pooled rows are removed
before static division. Each ticket generates one row with no separate
wait command. Even if one worker claims every pooled row, its complete
queue fits. Lookahead issues an entry earlier and uses the same capacity.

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

### M5 decisions

The records below describe the original implementation. The following
table identifies the parts superseded by the M5.1 decisions. Unlisted
decisions continue to apply within their original scope.

| M5 decision | Superseding M5.1 decisions |
|---|---|
| M5-D01, D17, D18, D25, D29 | M5.1-D15, D29, D32, D37 |
| M5-D03, D04, D09, D10 | M5.1-D02, D11, D17, D18, D26, D40 |
| M5-D05, D19 | M5.1-D23, D27, D28 |
| M5-D07, D08, D26 | M5.1-D03, D06, D21, D24, D30 |
| M5-D11, D14 | M5.1-D04, D30, D31 |
| M5-D12, D13, D21 | M5.1-D32, D33, D34 |
| M5-D15, D20, D30 | M5.1-D07, D20, D22, D28 |
| M5-D16 | M5.1-D12, D19 |
| M5-D22 | M5.1-D01, D24, D38 |
| M5-D23, D24 | M5.1-D35, D36, D38 |

- M5-D01 Preserve both register transitions in one loop
  - Where: Prompt 4 §9.1 and §9.3, bench/probe/p12_reconf.cu and lib/jq/l1/reconfigure.cuh. The code layout and timing boundaries are implementation choices.
  - Options: Join the paths after selecting the cap, or enclose the wide chain within a statically bounded region. Restrict changes to startup if the probe fails.
  - Choice: Use a template per cap and a common medium-cap region. Each participating group decreases its limit if needed, meets at a counted barrier, increases if needed, then meets again. Use the unaligned form of barrier.sync because the groups can reach distinct instructions. Derive the medium limit by rounding the equal allocation down to a register quantum. Transfer one rounded quarter of that limit to each wide group from the light group.
  - Evidence: The joined prototype produced C7507 and no register changes in SASS. The bounded probe checks both WGMMA widths, all four allocation instructions, initial register use, spills, stack, diagnostic codes and each output element. The clean E3 probe on 1818e41 passed all checks on both transitions and all tested chain lengths. In-loop switching is feasible and WP8 must implement it. See reports/m5/experiments/E3/reconf.json and reconf.md. Switch time starts at the last warp arrival and ends at the last departure. Arrival spread is reported separately.
  - Impact: The protocol accepts a participant count so M6 transfers can run outside a transitioning group. M7 must validate each new accumulator and conversion region against its caps. A clean probe alone cannot verify the eventual worker loop.
  - Commit: [bench] verify persistent warpgroup register transitions

- M5-D02 Express capabilities as attributes and symbol references
  - Where: Prompt 4 §3, compiler/include/jq/Dialect/Warp and compiler/lib/Dialect/Warp.
  - Options: Regions within each work type or a flat symbol table in the config. Use integer masks or references for mode membership.
  - Choice: Only config owns a region. Work kinds, executor shapes and projections are enums. Mode lists reference work type symbols by group. Order lines by static or routed stage and then projection. Each line uses the fixed expert, token block, row and page order within that rank. A down projection names its matching up projection. A static lease names a line or a prefetch work type.
  - Evidence: tests/lit/warp/capabilities.mlir exercises the independent IR and its rejection paths. An explicit rank lets the verifier check every dependency locally and excludes cycles.
  - Impact: M6 can add a source without duplicating executor regions. M7 can introduce new eligible work types with independent register and scratch requirements.
  - Commit: [compiler] verify typed work and lease dependencies in warp IR

- M5-D03 Use a block-scoped bitmap for free slots
  - Where: Prompt 4 §4.1, lib/jq/l1/pool.cuh.
  - Options: Bitmap or index ring.
  - Choice: Use one 64-bit word with a per-slot phase. CAS removes a free bit only if the remaining count respects the reservation. Release flips the phase and signals empty before returning the bit.
  - Evidence: test_pool exercises both reservation limits and TMA data on twelve concurrent warps. The bitmap tests capacity and reserves a slot in one successful update.
  - Impact: M6 can use the same allocation for local pages. M7 must stay within the bitmap width or revisit this layout for smaller pages.
  - Commit: 3794277

- M5-D04 Sort ready descriptors by global key
  - Where: Prompt 4 §4.2, lib/jq/l1/ready.cuh.
  - Options: 16 or 32 bytes, fixed capacity or a template size.
  - Choice: Store 32 bytes including the key, event target and lease coordinates. Use a capacity template for each queue, with a separate runtime scan bound. A busy queue yields immediately. Only a warp leader attempts a lock.
  - Evidence: test_ready concurrently publishes and removes twelve descriptors, then checks that a blocked head stays in place and that the scan bound is respected.
  - Impact: M6 can introduce another queue for new item kinds. M7 variants can share the descriptor via the variant index.
  - Commit: 3794277

- M5-D05 Give one writer each inbox and serialize ownership by CAS
  - Where: Prompt 4 §§4.3–4.5, lib/jq/l1/leases.cuh, lease_table.cuh and progress.cuh.
  - Options: Pack the generation with the owner and state or publish an auxiliary word. Use one writer per destination or coordinate multiple writers.
  - Choice: Use the upper 32 bits for generation, two state bits and 30 owner bits. Compare against the bootstrap grant or unassigned state on a generation mismatch. Use a single publisher per destination and release/acquire head and tail. Treat telemetry as advisory.
  - Evidence: test_lease_table races issue against migration and checks old-generation grants. test_leases checks physical wrap, full refusal and key insertion. test_progress checks relaxed snapshots.
  - Impact: M6 must preserve one inbox publisher for each destination. M7 changes prices without changing ownership.
  - Commit: 3794277

- M5-D06 Reset counters on final departure and clear lease words on wrap
  - Where: Prompt 4 §§4.4, 4.6 and 4.7, lib/jq/l1/counters.cuh and lib/jq/l2/xform/partial.cuh.
  - Options: Generation-tag each event or let the final observer reset events.
  - Choice: Reset the counter range in the last departing CTA. Advance the generation there, skip zero and invalidate all lease words at wrap, including unused words. Stripe partials by lane and add in part order with round-to-nearest FP32 additions. Broadcast the final-arrival decision within the participating group.
  - Evidence: test_lease_table captures a kernel and replays it 1,000 times across wrap. test_last_arrival permutes eight parts with cancellation and checks all lanes.
  - Impact: M6 will extend the departure condition. M7 can reuse FP32 merge when low-bit terms accumulate in FP32.
  - Commit: 3794277

- M5-D07 Replicate bootstrap across all participating warps
  - Where: Prompt 4 §6.4, lib/jq/l2/ctrl/bootstrap.cuh.
  - Options: One group or all warps for the count prefix. Materialize leases or derive them by index.
  - Choice: All warps cooperate on the same inclusive prefixes. Inactive experts have empty intervals. One thread per worker contributes its static load. Remove workers above the current mean until the active set stops changing. A worker uses its two boundaries to enumerate only local leases. The controller reads the same index space, including the unassigned suffix. IDs in increasing order define the routed keys.
  - Evidence: test_bootstrap compares the complete device-produced records across three CTAs and checks exact coverage, part order, bounds and per-worker cost, including empty experts and empty work. No host partitioner is involved.
  - Impact: M6 can supply counts from another source to the same function. M7 can change variant prices while preserving integer prefixes.
  - Commit: a5fe4bf

- M5-D08 Keep the arithmetic of a routed token independent of arrival order
  - Where: Prompt 4 §§6.2, 6.4 and 14.4, token lists and BlockCuts. The layout and the treatment of short targets are implementation choices.
  - Options: Densely pack lists after selection or preallocate one range per expert. Carry the cost remainder between token blocks or restart it at each block.
  - Choice: Use expert-major ranges with a fixed stride for flat pair IDs and a compact count prefix for intermediate activations. Repeat one cut pattern for every block of an expert, including a short final block. For targets below one row, start the cost interval anew at the row and enumerate only strict interior cuts. A fixed term belongs to the last page. The snap comparison uses integer Q16 cost.
  - Evidence: test_select_lists checks both sources as multisets. test_bootstrap checks the numbering of the portions contributing to every cut row, including targets below the page price.
  - Impact: M6 must size the ranges for its maximum arrivals. M7 may change integer prices without introducing arrival-order-dependent grouping.
  - Commit: a5fe4bf

- M5-D09 Bound page ownership by a shared window
  - Where: Prompt 4 §§4.1, 4.2, 5.2 and 5.3, lib/jq/l2/ctrl/worker.cuh. The publication protocol is an implementation choice.
  - Options: Allocate all pages up front, or retain only the issue window. Keep a single cursor across both operands or allow independent producers.
  - Choice: Keep one sorted cursor per operand and chain. A successful selection allocates a ticket and advances that cursor. Each operand has a bounded set of outstanding tickets per chain, taken from CTA-wide pools. Only the oldest outstanding key can use the reservation. Publish each ticket with block release and retire it after the in-flight bound. The queue lock never spans a transfer. Chain admission requires both first pages and its dependency. The group can service a weight request between steps through the same selector.
  - Evidence: test_worker checks capability filtering, priority, blocked work and a multi-page BF16 multiply using more pages than fit simultaneously. Initial ptxas C7515 serialized each MMA. Dropping the helper or changing N did not remove it. Fencing initialization before the variable-length loop restored WARPGROUP.DEPBAR.LE 2 inside the loop and 0 only at exit in test_worker SASS. A bounded window avoids storage proportional to K and keeps capacity available for the oldest chain.
  - Impact: M6 can add a dependency predicate without changing pool ownership. M7 must adjust slot strides and register bounds for the packed variants.
  - Commit: [lib] select typed work and retire shared operand pages

- M5-D10 Stream the local lease interval through a bounded expansion queue
  - Where: Prompt 4 §§4.3, 5.2, 6.4, lib/jq/l2/ctrl/dispatch.cuh. Queue storage and completion ordering are implementation choices.
  - Options: Store all assigned lease numbers, or materialize a bounded prefix. Maintain a reference count per lease or retire parts in issue order.
  - Choice: Keep the bootstrap interval as two indices. A single outstanding control item serializes expansion. Materialize only pending IDs and active row fragments. Independent consumers can finish out of order. Retire the completed prefix before publishing a lease completion. Window depth and queue capacity are compile parameters. Limit active fragments so nonreserved slots can cover all concurrent windows, with one oldest fragment permitted on a minimal pool.
  - Evidence: test_dispatch uses bootstrap on device, runs the control item concurrently with consumers, and checks per-page coverage and completion under reordered finishes. The bounded queue handles intervals longer than its storage.
  - Impact: M6 will need to merge arrivals in key order with the interval. M7 changes slot sizes and therefore the number of admissible windows.
  - Commit: [lib] expand lease intervals into bounded local work

- M5-D11 Address hidden rows and merge slots independently
  - Where: Prompt 4 §§4.7 and 5.3, lib/jq/l2/ctrl/expert.cuh. The address mapping is an implementation choice.
  - Options: Pad each expert's hidden matrix or pack it densely and pad only the merge area.
  - Choice: Use the compact offset from bootstrap for hidden rows and their completion counters. Use one descriptor per actual live height for reads. Pad the merge address space by up to one vector minus one token per expert. Maintain one reduction target per output token and combine in choice order.
  - Evidence: The token list test admits different orderings. Addressing by the original pair ID preserves choice order in the final sum. A partial final vector cannot overwrite another expert's partials with this padding. In test_expert the first build indexed local shape and price arrays dynamically. Explicit projection field selection and a mode mask removed the observed stack frame while retaining one outstanding WGMMA group (see the WP6c test results).
  - Impact: M6 must keep compact positions distinct from source-token positions. M7 can use the same reduction order for FP32 partials.
  - Commit: [lib] run routed projections with the lease dispatcher

- M5-D12 Separate capability validation from policy and table expansion
  - Where: Prompt 4 §§10.1–10.2, WP6 initial chooser and compiler/lib/Support/Capabilities.cpp. The representation of intervals and binary table layout are implementation choices.
  - Options: Recompile per length or carry one set of variants and dense integer lookups. Validate patches in each caller or resolve them once in the compiler.
  - Choice: Represent each interval by its inclusive upper bound. Resolve overrides against a complete v2 document, reject foreign keys, validate the resolved values without policy or measurements, and expand interval ends into integer arrays at compilation. Use one lookup for counts and one for actual lengths. The WP6 policy uses a single stream mode and no controller.
  - Evidence: tests/lit/warp/choose_capabilities.mlir uses synthetic calibration. A fixed table length for a compiled entry allows CUDA graph replay at a stable address.
  - Impact: M6 can reuse the count lookup. M7 needs its own prices and legal shape menu. Neither extension needs a host allocator.
  - Commit: [compiler] choose and validate a single capability set

- M5-D13 Bind typed workers once and allocate the maximum live range
  - Where: Prompt 4 §§10.3–11, TileToWarp, WarpWorkers, WarpToSched and WorkerLoop.h. The binding and storage representation are implementation choices.
  - Options: Reconstruct implicit handler positions from names, or bind registry implementations to typed work and emit their variant sets. Size intermediate storage per call or for the largest legal input.
  - Choice: Work types reference registry symbols. Opcodes reference work types. Typed contract attributes determine weight indices. The configuration and kernel store only the entry interval. The workspace holds event ranges, compact hidden rows, cut storage and a generation word with fixed addresses throughout graph replay. The engine accepts exact input lengths within the compiled interval.
  - Evidence: The lease dispatcher and routed projection tests run on the same jq-lib templates. The lit pipeline checks the bindings, entry interval and nonoverlapping ranges. The runtime checks residency on the loaded kernel.
  - Impact: M6 must bound total received pairs when sizing the workspace. M7 supplies different weight layouts through the same registry.
  - Commit: [compiler] lower worker capabilities to one persistent entry

- M5-D14 Hand off the last part to a combine warp
  - Where: Prompt 4 §§4.7, 5.2 and 11, unmarked space in queue ownership and log layout.
  - Options: Distribute one ready item per token or one per completed down-projection fragment.
  - Choice: The final chain publishes one combine item after the warpgroup store barrier. Its consumer owns the frame until all top-k sums triggered by the fragment have finished. This bounds combine queue occupancy by the active frame count. Lease logs distinguish issue, first-row chain execution, pre-release publication of hidden rows and retirement. Record both endpoint cut targets and count issuances independently in the requested snapshot.
  - Evidence: test_combine_unit covers missing and shared contributions. test_plan_matrix checks row and token coverage and the hidden dependency against the device log. The negative cases in test_reject_corrupt_log alter an actual record.
  - Impact: M6 can extend the completion dependency at this handoff. M7 can reuse the same queue for FP32 contributions to BF16 output.
  - Commit: [compiler] lower worker capabilities to one persistent entry

- M5-D15 Collect observations outside the production build
  - Where: Prompt 4 §§5.5 and 11, unmarked layout choices for diagnostics and trace.
  - Options: Device printf on timeout or mapped snapshots. A global append queue or one bounded shard per elected warp.
  - Choice: Keep the latest per-SM control snapshot in mapped debug memory. Record trace intervals per executor with the number of participating warps. Accumulate unsuccessful selections until the next item or exit. The trace reports selection and operand waits in cycles and execution intervals in global timer nanoseconds. Use the last useful operation before global exit for the completion tail.
  - Evidence: In the WP6e debug build ptxas reported C7510 at the printf call. The driver rejected that binary. With mapped records the debug and item-trace tests pass, including a check against the IDs in the lease log.
  - Impact: M6 can add movement events to the same stream. M7 can record dequantization as an item. The record layout is independent of the weight dtype.
  - Commit: [compiler] lower worker capabilities to one persistent entry

- M5-D16 Give the first routed lease the permutation
  - Where: Prompt 4 §8.1, permutation placement and resident lifetime.
  - Options: Stripe rows over all workers or assign one warp item to the owner of the first lease. Reserve a separate resident tile or reassign activation slots as a group.
  - Choice: Publish one permutation item when expanding the first fragment of the first routed lease of an expert. Use its compact offset in the existing token prefix. Publish completion after vector stores and an async proxy fence. Hold one complete resident block separately from activation slots. Reuse across consecutive rows and evict only when the older frames have retired. Two-state chains share one activation page across adjacent up-projection rows. Down projections always read the compact hidden matrix by TMA.
  - Evidence: Bootstrap gives each expert exactly one zero-offset fragment in test_bootstrap. A single completion event per expert suffices. The expert CUDA test exercises the same dispatcher with each strategy. The e2e cases check equal widths across strategies and replay with changed strategy tables.
  - Impact: M6 needs received rows before permutation. M7 must account for the per-block activation area when sizing packed pages. Neither changes the issue dependency.
  - Commit: [lib] dispatch activation strategies by expert count

- M5-D17 Share the page and activation layout across modes
  - Where: Prompt 4 §§9.2–9.4, SM-local drain, choice table and encoding.
  - Options: Change the shared layout after draining its owners, or use a common allocation. Switch with a partially occupied pipeline or at an empty frame boundary.
  - Choice: All modes use the same layout. Score a bounded prefix of local variants with signed table entries and apply a fixed-point hysteresis test. Keep the next issued lease unexpanded while older frames retire. Once drained, all groups whose caps change use the same decrease, rendezvous and increase primitive as the WP2 probe. Keep the resident block intact. A request cannot coincide with global completion because the triggering lease is already issued and unfinished.
  - Evidence: WP2 verified repeated changes in both directions. An empty frame set implies no pending WGMMA groups, no live operand tickets and no pending combine item by the WP6 retirement invariant. test_expert and graph tests check both numerical results and actual mode use.
  - Impact: M6 may keep receive storage live across mode changes. M7 can add low-bit variant scores. Changing the use of shared storage would require a new lifetime proof.
  - Commit: [lib] switch register budgets at drained lease boundaries

- M5-D18 Constrain launch occupancy for register allocation
  - Where: Prompt 4 §§9.1–9.4, unmarked production code-generation constraint.
  - Options: Thread-only launch bounds or an explicit minimum CTA count matching the cooperative grid.
  - Choice: Use a minimum of one CTA per SM. Reject C7507 and C7508 in the compile driver as well as unsafe WGMMA calls. The temporary capability policy uses one register step per MMA group and limits the wider two-state instantiations. The chooser supplies every cap and variant benefit.
  - Evidence: Starting with the b192a7c worker and adding the WP8 switching protocol, the thread-only declaration gave C7508 and no transition instructions. The explicit count retained both allocation and both deallocation sites in cuobjdump. The original seven-variant trial had 52 bytes of spill stores and 320 bytes of loads. Restricting the menu to single-state widths through 32 and two-state widths through 16 removed both in the synthetic internal trial. Reproduce by compiling tests/lit/Inputs/internal.mlir with the four-SM lit fixture, changing the two width fields in policy and inspecting nvcc -Xptxas=-v and cuobjdump -sass on the generated kernel. This is a resource decision, with no latency claim.
  - Impact: M6 needs the same residency check with its receive scratch. M7 must re-evaluate register classes and variant selection with dequantization.
  - Commit: [lib] switch register budgets at drained lease boundaries

The ownership restrictions in M5-D19 are superseded by M5.1-D27.

- M5-D19 Serialize ownership changes and reserve space for unassigned work
  - Where: Prompt 4 §§7.1–7.5, participation in the opening, sampling and transfer order.
  - Options: Exclude the controller from the opening or include it until bootstrap. Use independent transfer decisions or elect one decision maker over parallel samples.
  - Choice: Include every CTA through bootstrap. The last CTA runs the controller. One thread per worker samples progress and computes a speed. An elected leader commits transfers. A destination only accepts keys after its entire original interval and its last grant. Move an original lease at most once. Decrement the donor's upper cursor after success. Reserve enough aggregate inbox entries for the unassigned suffix and issue its next key to an eligible worker. Use the same completion generation as the workers.
  - Evidence: P1 forbids inserting a smaller key behind an issued one. The sorted suffix rule makes it unnecessary to race a worker to observe its latest issue cursor. test_lease_table covers the remaining issue versus migration race. test_controller checks both transfer classes, horizon, budget, and rejection paths on the device.
  - Impact: M6 may extend the creation prefix without changing CAS states. M7 needs new prices, not new migration semantics.
  - Commit: [lib] migrate unissued leases from a cooperative controller

- M5-D20 Perturb selected items in debug builds
  - Where: Prompt 4 §14.3, lib/jq/l2/ctrl/expert.cuh.
  - Options: Stall the producer before publication or wait after selection and before invoking the handler.
  - Choice: The latter keeps queue locking and the selection policy unchanged. Mix the device clock, item key and CTA index with xorshift, broadcast one delay per warp and use the runtime delay_ns bound. The delay code is compiled only under JQ_KERNEL_DEBUG. The pressure test uses one live frame with the reservation plus one spare page and the same bound on activation slots.
  - Evidence: test_stress exercises ownership races while inflating the time between selection and execution. One live frame only needs its own window and the spare page verified by P6.
  - Impact: M6 and M7 can exercise asynchronous arrivals and new item kinds with the same injection point.
  - Commit: [lib] migrate unissued leases from a cooperative controller

- M5-D21 Partition widths into contiguous entry intervals
  - Where: Prompt 4 §§10.1–10.5, unmarked entry construction and representation.
  - Options: Search all partitions or grow each interval through the last complete width that fits. Allow repeated handlers or keep disjoint sets.
  - Choice: Price the whole set of states of each width together, in width order. End a nonfinal interval at its largest width. Give each entry a separate count-indexed strategy sequence in runtime.bin, including its own forced widths. Zero denotes an unavailable forced width. The maximum tensor map extent and workspace remain common to the layer.
  - Evidence: lit/emit/entries.mlir uses the synthetic dispatch grid to force two entries and compares all emitted files after import. test_distinct_entries exercises both sides of the boundary and rejects an unavailable resident override.
  - Impact: M6 retains one input layout for locally counted tokens. M7 needs dispatch data for the new item implementations. WP11 replaces the provisional variant scores.
  - Commit: [compiler] partition capability entries and validate schedule v2

- M5-D22 Assign router splits before selecting executors
  - Where: Prompt 4 §6.1, unmarked implementation of router tile assignment.
  - Options: Enqueue every row or enqueue bounded strided work with a deterministic split number.
  - Choice: A route item owns a strided subset of one split. GEMV uses a warp. MMA uses all four warps of an eligible group, two alternating panels, and one tile of eight tokens. Select reduces the splits in increasing order. Shared memory for the router aliases worker storage after opening.
  - Evidence: test_router_mma uses nonmultiples of the expert and token tile sizes and an uneven page split. test_split_router checks both handlers with two splits and three input sizes. Plan logging and ordinary calls agree.
  - Impact: M6 can supply external routes through the same select operation. M7 can keep the BF16 router independent of expert weights.
  - Commit: [compiler] partition capability entries and validate schedule v2

- M5-D23 Measure work items and control operations at the production interfaces
  - Where: Prompt 4 §12.3, unmarked calibration sample grids and timing boundaries.
  - Options: Estimate operation costs from old command timing or instrument the actual worker and sample the device functions in isolation.
  - Choice: Sample production trace events and join chains with their device lease records. Fit nonnegative page and fixed terms across four K extents with R² reported for the resulting prediction. Use the same bootstrap and controller decision for a synthetic donor and receiver. Measure the interval after CAS to issue on a second CTA. Instrument last arrival at the two barriers with a template observer, empty in production. Use the same gather, permute and TMA functions for activation microbenchmarks. Keep the standalone register probe.
  - Evidence: The p13_workers development smoke covered each mechanism, including the two-CTA ownership handoff. The production smoke captured both projections and the six-variant entry. The clean sample set and fit quality belong to E5.
  - Impact: M6 needs to price any new transfer path. M7 can add matrix types to the unit keys without changing the device scheduling oracle.
  - Commit: [bench] calibrate worker execution and control primitives

- M5-D24 Price the capability menu with a closed-form demand model
  - Where: Prompt 4 §10.1 and §12.1. The controller-independent cut convention is an unmarked choice in §12.2.
  - Options: Simulate events or price aggregate demand. Optimize against a single skew or give the three required routing samples equal weight.
  - Choice: Use equal weights per batch and routing sample. Minimize the cost of a token block times the number of blocks, plus any one-time packing cost, independently at each expert count. Compare opening forms over the batch grid. Estimate activity from distinct top-k marginal probabilities. Charge a bandwidth-adjusted final row as residual work. Use the full grid size when pricing pages and sizing leases, then the actual worker count for the prediction and initial ownership. This keeps cuts unchanged when the controller count changes. Use the largest observed price across legal variants for each projection in the two-element runtime price arrays. Default to one controller with migration enabled. Keep the unassigned fraction at zero so the same schedule can disable the controller independently. Use a two MiB policy ceiling for the instruction footprint.
  - Evidence: The development dispatch sweep measured a footprint above the old one MiB ceiling at five variants. Splitting there removed resident support in the upper interval. The two MiB ceiling admits the default menu and the smaller synthetic budget in tests/lit/emit/entries.mlir still exercises splitting. The unit grid prices both modes. tests/lit/specs/costs.mlir checks interpolation and units. test_migration checks the controller invariant. E5 reports the fit and prediction errors.
  - Impact: M6 must include transport in the aggregate work and keep the same arithmetic boundaries across changing worker counts. M7 must supply new per-format grids and panel sizes.
  - Commit: [compiler] price capabilities from measured work and routing demand

- M5-D25 Limit default double-state width with the controller present
  - Where: Prompt 4 §10.1, unmarked default resource limit, supersedes the width ceiling in M5-D18.
  - Options: Keep both outer widths, recompute executor indices, or cap the double-state menu earlier.
  - Choice: Default to N=8 for outer, retaining N=8,16,32 for single-state handlers. Allow explicit selection of N=16 outer in the policy. Keep the zero-spill tests.
  - Evidence: At one controller, the WP11 chooser trial on synthetic GEMV, shared_ext and W5 GEMV reported store/load bytes of 20/40, 12/32 and 16/32. Recomputing indices left 8/16, 8/24 and 4/8. Limiting the outer menu removed spills and stack in all three. Reproduce with jacquard.compile, schedule compile.controllers=1 and compile.route.form=gemv, setting capabilities.outer_width to 16 and 8 and inspecting ptxas.log. This is a resource constraint. E1 uses the final menu.
  - Impact: M6 and M7 must reevaluate the menu with their own handler register requirements.
  - Commit: [compiler] price capabilities from measured work and routing demand

- M5-D26 Export the bootstrap forecast before the first issue
  - Where: Prompt 4 §12.4, unmarked sample origin and storage.
  - Options: Reconstruct load from the lease log or log each worker's initial estimate on device.
  - Choice: Prefix the diagnostic lease array with generation, one bootstrap observation and predicted absolute finish per worker. In a diagnostic launch the first CTA records the whole forecast in parallel, one thread per worker. Price the original interval and cyclic shared leases with the same method the controller calls. Record actual completion from the last progress sample. Workers with no executed work use their bootstrap observation as the finish.
  - Evidence: The plan checker sums costs by logged original owner and checks the predicted delta including shared work. This check requires no host scheduler. A per-CTA serial forecast trial increased register pressure and spilled in shared_ext. Moving the diagnostic writes before controller branching and distributing them across one CTA removed spills in the resource sweep.
  - Impact: M6 may add a transport term to the same forecast. M7 needs its own price tables but can reuse the diagnostic layout.
  - Commit: [compiler] price capabilities from measured work and routing demand

- M5-D27 Keep input length lists at the frontend boundary
  - Where: Prompt 4 §13, unmarked scope of the removal audit and §3 unchanged graph and tile IR.
  - Options: Change the public layer specification and upstream IR or retain their length list and delete executable per-length selection.
  - Choice: Keep the input list for compatibility with the specified graph and tile dialects and experiment grids. Use its maximum for workspace capacity. Delete the unused operation role metadata, old selection switch and obsolete ticket measurement. Label historical decisions by replacement area.
  - Evidence: The removal audit lists the remaining input, benchmark and historical references. The engine chooses only a capability entry interval. The entry test launches unlisted input lengths on both sides of a split.
  - Impact: M6 can reuse the same length bound. M7 needs capability entries for any new format, with no change to the public length list.
  - Commit: [docs] document worker progress and remove obsolete role metadata

- M5-D28 Observe resolved schedules at actual launches
  - Where: Prompt 4 §§14.3–14.5, unmarked test instrumentation and invocation initialization.
  - Options: Infer coverage from test inputs or observe resolved field values at the engine. Set the generation before every test call or initialize a debug engine near wrap once.
  - Choice: Record distinct field values when forward or plan calls return. Arm the independent host timeout on forward, plan and graph replay. Initialize only a new debug workspace at UINT32_MAX minus two. After one ordinary call and a diagnostic call, the first replay crosses wrap. Keep one CPU output per case until the opposite controller configuration runs.
  - Evidence: test_stress checks the generation on both sides of the replay loop. The workload and plan matrices compare output bytes across controller counts and against the reference. test_width_only checks uncut N=8,16,32 chains at fixed S. The session writes build/schedule-coverage.json for E6.
  - Impact: The watchdog and coverage collection are confined to tests. M6 must include any new kinds in coverage. M7 needs separate invariance evidence for each arithmetic format.
  - Commit: [tests] exercise controller invariance and graph rollover

- M5-D29 Keep the MMA group together across consecutive chains
  - Where: Prompt 4 §5.1, Expert::run and experiments/E3/select.cu.
  - Options: Poll the group queue alone or let all four warps independently scan movement and control queues and then regroup.
  - Choice: Keep the group intact. A selected chain may issue a weight page between MMA steps. Independent executors keep supplying its activation and weight pages.
  - Evidence: E3 at dc7dd69 uses the production selector and broadcast on empty queues. The median chain miss took 223 cycles. A miss, four independent scans and a rendezvous took 951 cycles. This measures the added polling cost only. A workload with persistent light work might recover that cost. The comparator does not establish which complete kernel is faster.
  - Impact: M6 should measure ready transfer density before changing executor sizes. M7 needs a new comparison if its lighter work changes the idle interval.
  - Commit: [reports] measure M5 scheduling and audit the worker runtime

- M5-D30 Separate production latency from diagnostic samples
  - Where: Prompt 4 §§12.4 and 15, unmarked choice of paired sample populations and attribution.
  - Options: Infer ordinary latency from the instrumented span or pair separate, matched inputs by workload, route and length.
  - Choice: Use ABBA graphs for acceptance. Record the opening and tail from a separate item trace. Compare a diagnostic lease execution against the forecast written by that same call. Measure log overhead with the engine device call, excluding host decoding. Apply full-activity calibrated stream throughput to active weight bytes.
  - Evidence: E6 measures perturbation explicitly. The driver refused hardware profiling. E4 retains a residual because concurrent work and wait intervals are not additive on the critical path.
  - Impact: M6 must include communication in its lower bound. M7 needs a format-specific stream measurement. Neither extension is implemented here.
  - Commit: [reports] measure M5 scheduling and audit the worker runtime

## M5.1 decisions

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

### M5.2 decisions

| Where | Options | Choice | Evidence | Impact | Commit |
|---|---|---|---|---|---|
| Bootstrap and opening | General solve or conditional closed form | Verify equal bases, solve the two segments directly, retain the general solver for explicit tables | Core bootstrap median 24.224 to 10.496 µs in the opening package, integer reference in test_bootstrap | Same worker order, cuts and price axes | 0c38ec9 |
| Invocation state | Per-counter tags or alternating banks | Distribute next-bank clearing with independent selector | Core exit lag 47.232 to 10.272 µs, wrap and replay stress. Restricted tags later cost 1.020× double-bank time | Twice the event storage, no per-event generation CAS | 0c38ec9 |
| Partial and combine | Keep winner accumulator or reread all ordered parts | Compact active coordinates, reread all parts and submit independent panel arrivals per lane | The register-retaining prototype spilled. The package moved the 48-point cumulative ratio from 1.056 to 1.839 | One extra winner read, deterministic summation | 27a04ae |
| Engine and vLLM | New launcher, model alias or OOT method | Reuse current-stream ops and bind all compatible layers to a worker domain | 48 of 48 expert launches, one generation divergence | External routing only in the framework | 6f355b2, a48227c |
| Frames and roles | Reserve one group universally or prove supply per layout | Permit full self supply and bounded short claims | Matched frame contrast 1.319×, borrowing alone 0.995× at f7595b5 | No claim of speed from borrowing alone | e89d532, f7595b5 |
| Transfer selection | Read every ring or check after reduction | Restrict early filtering to progress and horizon, validate the selected pair | Core cumulative 2.322 to 2.348×, migration results vary by input | Preserves one dedicated controller and serialized CAS order | cdf6d75 |
| Opening and cost model | Require old profile or sample a fixed verified kernel | Collect independent probes first, permit only the two dependent groups to be absent in sampling, choose router by valid length | Empty-cache 18-group collection and 12 oracle points | Schema 6 and schedule 4 require regeneration | ce52bfa, f7595b5, 58b72c5, 36e3eae |
| Page reuse | Literal emitter constants or verified attributes | Check physical page and barrier budgets in Warp and emit them | Invalid phase rejected, production SASS comparison in the audit | Preserves pool phase ownership | e803f22 |
| Sum ownership | Retain frame or reserve independent completion | Ordered ticket ring and immutable queue snapshots | Paired 48-point 1.044×, W4 natural B=1024 0.968× | F+1 records, retirement remains ordered | 238b602 |
| Local selection | Two-entry decode cache, parallel preview or elected traversal | Keep elected traversal and the authoritative ownership CAS | Cache took 1.001× and preview took 1.067× the reference time over 16 paired keys | Avoid a second traversal while retaining per-block readiness | M5.2 report, Q2 |
| Output counters | Tagged common arrivals, 64 or 128 columns, one or two tokens | Keep the single-token 64-column protocol across runtime menus | Tagged control took 1.020×, wide alone took 0.980× in a restricted token-major test | A wider panel still needs admission rules for narrow handlers | M5.2 report, Q4 |
| Resident reserve | Unrestricted runtime strategy or packed-only entry | Keep the general reserve and measure the restricted alternative separately | Dense F2/D4/P2 with zero prime gave 1.033× on 16 external keys | A production packed-only entry must prohibit later resident updates | M5.2 report, Q9 |
| Hot shapes | Shared weight with row or transposed groups, or unpaired chains | Retain the existing production families | Transposed pair beat the row pair by 1.602× and lost to default on every tested key | The isolated specialization stays outside the registry | M5.2 report, Q10 |
| Completion forecast | Pre-route demand or post-count original-owner event replay | Evaluate the latter offline using K64 service measurements | Conditional median absolute error 20.55% versus compiled 42.57% on GPU 0 | Counts and original ownership are unavailable at compile time | M5.2 report, Q11 |
| Output ownership | Preallocated shared output or independently allocated Torch outputs | Preserve independently held outputs and captured graph storage | Both runtime ops had zero allocator calls over 100 replays | Concurrent execution needs separate domains or ordered streams | 6f355b2, 8e0a91c |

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

### M5.3.1 decisions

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
| M5.3.1-D78 | WP1 and WP8, process supervision | Terminate the first group or supervise every live member of the experimental session | Before accepting the leader exit check for live descendants. On rejection signal session members individually through Linux PID descriptors, then check for termination. Pin digests of previous acquisition revisions | test_guard.py and the three isolated qualification attempts | Prevents subsequent captures from overlapping abandoned workers in a separate timeout process group. Retains the original device accounting and rejection rules | Staged session cleanup |
