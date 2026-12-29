# Schedule v9

A schedule describes the capabilities of a single BF16 layer. The
compiler chooses the available kernels. The device assigns the work
after observing how many tokens selected each expert.

```python
import jacquard as jq

artifact = jq.compile(spec, schedule={"compile": {"controllers": 1}})
engine = jq.Engine(artifact)
edited = jq.schedule.override(artifact.schedule, {"runtime.control.horizon": 0})
engine.set_runtime_schedule(edited["runtime"])
```

Pass a dictionary or a JSON path. Objects merge recursively and arrays
replace the whole array. Use `jq-compile --schedule FILE` to apply the
same patch at the command line. The resolved `schedule.json` includes
`schema` (9), `device` and `limits`. These identify the target, available
resources and layer dimensions. They must match on import. Inputs from older versions are rejected with the first unknown field. The compiler also writes `compile_report.json`
with the entry size estimates, entry time, modes and tables.

### Fixed dispatch

Version 9 binds lease dispatch, the hidden read scope and maximum
records per expert along with source-specific Up prices. Regenerate earlier schedules from the layer.
External rows retain the source slot even when a token occurs more than
once in the same expert. The final strategy interval extends through
`limits.record_stride` for such counts. The lease target still indexes
the valid token prefix. The slice plan publishes each merged band into
a device bitmap and acquires every overlapping bit. The full plan is
the explicit all-band control. Shared always reads its full projection.

Direct dispatch is the default. It fixes compute mode, disables
migration and borrowing, assigns every lease initially and inspects
one interval head at a time. The validator rejects contradictory
overrides, including later table updates. Queue dispatch also accepts
these settings for a matched control. Both forms use the same local
page, chain and combine queues.

## Field reference

`jq-compile --print-schedule-schema` lists the paths below. Integers are
nonnegative unless marked signed. Runtime tables are packed into
`runtime.bin` as 32-bit words. A table update validates the entire
schedule before copying to the original device address on the current
stream. The owner must serialize submissions and updates. An update
outside graph capture synchronizes existing device readers before copying
the completed table. Graph arguments keep their addresses. The engine owns
one workspace. The CLI requires exclusive access to its artifact directory.
It stages schedule, device words and report together before publishing.
An interrupted process can leave a .jq-update directory requiring inspection.

Version 9 carries immutable pricing inputs along with the device and limits.
A service change rebuilds page, source, fixed, merge and mode tables. The
compiler rejects caller-specified derived prices that disagree with the
resolved grid, including values copied from the previous grid. To request
repricing, omit derived prices or supply the exact new prices.
On a service change the compiler refreshes the defaults for
`tables.lease_target`, `lease.min_per_worker`, `control.pool_threshold`,
`control.hysteresis` and `prefetch.w2_pages`. Each field supplied in
the current request overrides its own default, even when equal to the
previous value. Repeat the desired fields on each service change.
An update without a service change preserves omitted controls. A new
page geometry requires recompiling the compile section with its calibration.
The per-entry count-zero record is reserved for a shared S=1 row when
shared work is present. Its fixed fields exclude the routed split surcharge.
Counts greater than zero still identify routed rows.

| Path | Type and domain | Reader | Default source |
|---|---|---|---|
| `compile.combine_groups` | one 0 or 1 per worker group | independent combine eligibility | intersect each group with its runtime mask before testing progress |
| `compile.kernel.warpgroups` | integer ≥2 within CTA limit | worker layout | legal launch caps and weighted layout search |
| `compile.kernel.threads` | integer, 128 per group | launch | group count |
| `compile.pool.page_k` | pair of 64, 128 or 256 BF16 elements, ordered w13 and w2 | tile visitor and lease decoder | legal panel geometry and stream calibration |
| `compile.kernel.max_parts` | integer 2–8 | partial storage | frame capacity clamped to 2–8 |
| `compile.modes` | all-MMA mode with optional stream or pair mode | register protocol | legal launch and redistribution probes |
| `compile.pool.window` | integer greater than inflight and at most 32 | cyclic fragment window | occupancy and in-flight byte budget |
| `compile.pool.unit_bytes` | positive multiple of 1024 dividing a maximum page | bitmap allocator | smallest legal allocation unit under 64 units |
| `compile.pool.slot_bytes` | integer, bytes for the maximum padded weight tile | page pool | panel geometry |
| `compile.variants` | ordered array of family, N and S | chain dispatch | calibrated width menu and variant budget |
| `compile.strategies` | ordered list stream, outer, resident, packed | strategy decoder | activation menu |
| `compile.entries` | ordered array of end and widths | launch, variant visitor | dispatch SASS estimate and code_budget |
| `compile.controllers` | integer 0 or 1, leave a worker | grid | one when the grid can leave a worker |
| `compile.inbox.capacity` | positive grants per worker per phase ring | mailboxes | worker capacity and expert count |
| `compile.cluster` | integer 1 | launch | one CTA per SM |
| `compile.pdl` | supported boolean | launch and device wait | target support |
| `compile.route` | ordered inclusive end, form (gemv or mma), splits (1, 2, 4 or 8) | opening and select | least calibrated opening time at each valid length |
| `compile.hidden` | slice or full | routed hidden readiness | slice |
| `compile.dispatch` | queue or direct | lease issue specialization | direct |
| `compile.static.placement` | round_robin | shared expert bootstrap | cyclic key ownership |
| `compile.prefix.pages` | integer through number of hidden panels | L2 prefetch | initial prefetch disabled |
| `compile.fragments.capacity` | integer 1–64, subject to P6 | dispatch frames | feasible concurrent windows |
| `compile.fragments.scan_limit` | integer 1 through capacity | validation | capacity |
| `compile.trace_records` | integer 1–1048576 per warp | trace storage | trace_records |
| `runtime.tables.up_source_cost` | dense packed Up and resident Up ns/page per variant, zero means unavailable | bootstrap | uses the Up page width, depth, provider and preissue (zero for resident). An unavailable selected source is an error |
| `runtime.tables.page_cost` | positive ns per page for gather Up and dense Down, two per variant | bootstrap | maximum of fragment service, stream time and resident MMA time |
| `runtime.tables.chain_fixed` | nonnegative ns per chain, two per variant | bootstrap | step setup, lease issue, progress and optional feed pickup |
| `runtime.tables.merge_cost` | nonnegative amortized merge ns per unit, two per variant | bootstrap fixed term | reduce |
| `runtime.tables.strategy` | expert count ranges per entry | bootstrap | cheapest calibrated strategy and legal forced widths |
| `runtime.tables.lease_target` | batch ranges with positive cost | bootstrap | mean per-SM work across routes divided by min_per_worker, at least one row |
| `runtime.tables.sigma` | Q16 fraction of a row | cut snapping | no snapping |
| `runtime.tables.static_load` | two nonnegative integers per grid CTA, controller suffix ignored | initial load balancing | zeros plus actual shared work |
| `runtime.tables.feed` | one of self or delegate per compiled variant in menu order | fragment publication | fragment grid and pickup cost |
| `runtime.tables.mode` | signed benefit for each variant in order | mode selection | service difference between supply paths |
| `runtime.tables.reconf` | integer switching cost | mode selection | reconf including drain |
| `runtime.mode_lookahead` | integer 1 through capacity | local mode selection | smaller of preissue depth and frame count |
| `runtime.mode_hysteresis` | Q16 multiplier | mode selection | one switching cost |
| `runtime.control.hysteresis` | batch ranges with ns | migration threshold | control round and handoff |
| `runtime.control.alpha` | Q16 fraction greater than zero | measured speed filter | inverse of one plus lookahead |
| `runtime.control.move_limit` | integer migrations per round | controller | controller round divided by handoff time |
| `runtime.control.horizon` | integer leases protected after issue cursor | controller | preissue lookahead |
| `runtime.control.pool_threshold` | positive remaining cost | suffix grant | maximum of row and handoff cost |
| `runtime.control.spin` | integer ns | controller loop | sync.gpu |
| `runtime.control.initial_rate` | positive Q16 cost units per ns | forecast | unit rate in ns/ns |
| `runtime.control.min_time` | positive ns | forecast sample filter | sync calibration |
| `runtime.phi` | Q16 fraction, zero without controller | unassigned suffix | zero |
| `runtime.worker.spin` | integer ns | idle worker | sync calibration |
| `runtime.pool.preissue.depth` | integer 0 through window depth | pages supplied before a chain is published | measured preissue candidates in the layout search |
| `runtime.pool.preissue.fragments` | integer 1 through frame capacity | parallel opening and outstanding preissues | smaller of frame count and MMA executor count |
| `runtime.worker.poll` | positive ns | idle completion poll | calibrated sync time |
| `runtime.lease.min_per_worker` | positive integer | per-phase bootstrap target | row and issue service balance |
| `runtime.prefetch.w2_pages` | integer 0 through w2 extent | first blocked issue attempt | one GPU signal divided by the fastest page, clipped to the window and w2 extent |
| `runtime.fragments.scan_limit` | integer 1 through compile limit | selection | 1 for direct, capacity for queue |
| `runtime.ablation.borrow` | boolean | bounded extra warp claims within a short-work round | false for direct, true for queue |
| `runtime.ablation.migrate` | boolean | controller | false for direct, true for queue |
| `runtime.ablation.strategy` | auto or a compiled strategy | strategy expansion | auto |
| `runtime.ablation.mode` | auto, compute or available stream | mode selection | compute for direct, auto for queue |
| `runtime.ablation.capability_masks` | one byte value per warp | worker selection | all bits set |
| `runtime.debug.timeout_ms` | positive integer ms | debug watchdog | debug.timeout_ms |
| `runtime.debug.delay_ns` | integer 0–1000000 ns | debug item delay | zero |

### Geometry and resources

For a `row` variant, N is a power of two in the target menu.
S is one or two. A `token` variant uses S=1, 64 tokens and N
weight rows. Each routed matrix must have a whole number of
these tiles. A strategy range with `token_rows` selects that N
and requires `width` 64 and gather or packed input. The family
field is required on each compiled variant. The runtime checks
the new shape against the compiled menu before uploading the table.
A width
starts with S=1 and may add S=2 for the up projection. An entry
covers batch sizes after the preceding inclusive end, starting at one.
The final end must equal max_tokens. Concatenating the width subsets
must reproduce the increasing list of S=1 widths. Entries share the
workspace, activation descriptors and launch geometry.

A mode has per-group `caps` in registers per thread and
`executors` with one shape per cap. The launch mode uses all
`mma`. The stream mode redistributes the same budget between
higher `mma` and lower `warp` caps. Both use `slots`,
`activation_bytes`, `resident_bytes`, `reserved_slots`,
`reserved_activation` in slots and `mma_inflight` of one or two.
The default resident allocation holds the smallest row tile at full
hidden width. An explicit zero `resident_bytes` in all modes removes
the allocation and its load path at compile time. Each strategy entry
must then specify zero `resident_width` and exclude the resident kind.
Forcing resident input or enabling it via a runtime patch requires
recompilation. A positive allocation must fit at least the smallest
tile, align to 1024 bytes and fit the launch budget together with the
remaining shared storage. Partial trailing rows count against the
budget and cannot be selected as a tile.

The router array covers 1 through max_tokens exactly once. Each CTA
uses the same device count. Zero uses the first entry with no valid
logit rows. Equal choices on consecutive lengths form a single range.
The largest split determines FP32 workspace. Any reachable MMA reserves
its panels. External routing skips both forms and consumes selected IDs
and weights. Arrays are compile-time data. To force one form for a
capacity of 256, set `compile.route` to
`[{"end":256,"form":"gemv","splits":2}]`.

Both reserves equal the window depth. All frames share one
layout. Each frame has space for a full window of the largest
shape. The allocator divides the shared byte range into units.
For each fragment it rounds the weight and activation footprint
up to a whole unit, excluding a resident activation. A single CAS
acquires all D pages. A non-leading allocation cannot touch the
first maximum window. Physical barrier indices follow the actual
stride. The phase bit is local to the slot across window reuse.

Mask bits 4 through 7 allow feed, chain, combine and control.
An MMA group intersects its four masks before choosing work.
It can claim a warp-sized item between chains. A delegated variant
requires a supplier in every mode even if all live frames hold
consumer groups. Route and select use data-parallel loops.

### Tables and units

Time costs are integer nanoseconds. Cost pairs are ordered w13, w2. Bootstrap adds the fixed and amortized
merge terms once per row. A target below one unit can produce page cuts.
Q16 uses a denominator of 65536. Fractions include both endpoints
unless restricted in the table. The suffix size rounds down. The
compiler checks the worst-case suffix against total inbox capacity.

Each range has an inclusive `end` and starts one past its predecessor.
End at max_tokens, even for short entries. The zero case shares the
first value. Batch tables have one sequence. The strategy table has
one sequence per entry in entry order, each indexed by the number
of tokens at a single expert. Specify `width`, `S`, `kind`,
`resident_width` and `outer_width`. Only outer uses S=2. A resident range must fit in a single token block throughout the entry. A forced
width of zero makes that override unavailable. Runtime overrides
cannot enable missing handlers.

## Where the v2 fields went

| Former setting | v9 destination |
|---|---|
| kernel.page_k | pool.page_k, ordered by projection |
| pool.depth and operand tickets | pool.window and pool.unit_bytes, cyclic for one fragment |
| ready.capacity and ready.scan_limit | fragments.capacity and fragments.scan_limit |
| per-group MMA mask | modes.executors and verified register caps |
| opening and per-page work bits | opening uses static striping, the four remaining work kinds use masks |
| single static load | one value per CTA and projection |
| projection prices | pairs in variant order with separate costs for page, fixed and merge service |
| activation permutation | parallel packing selected with packed |
| implicit supply and preissue | tables.feed and pool.preissue in the runtime section |
| global poll on selection | worker.poll for an idle worker |
| single lease price floor | lease.min_per_worker and the phase-specific device target |

### Coupled executors

The `share_weight` and `share_activation` variants use S=1 per
member. Both require two groups and an additional mode whose two
`executors` entries are `pair`, with the same caps as compute.
Set `sharing` in a strategy interval to `weight` with a stream
width of twice N, or `activation` with an outer width of N and
S=2. Each requires the corresponding non-paired row shape.
The pair supplies its own pages. Use automatic mode changes.

### Assembly evidence

The driver compiles isolated production handlers before selecting a
schedule. The artifact contains the full probe record in `probes.json`
and accepted entries in `compile_report.json`. The chooser requires a
matching register region for each shape and operation in a mode.
Handwritten schedules go through the same check. The launch allocation
and the cap reached through setmaxnreg are separate dimensions. A
successful isolated probe cannot establish legality of a whole entry.
The driver also checks the final production entry for spills, stack
usage and diagnostic C7515. Diagnostic builds still record their
resource costs. Unsafe WGMMA diagnostics fail every build.

### Search controls

The policy controls the number of row variants explored and the code
budget per entry. Uniform, Zipf and hot weights apply to expected
expert occupancy at the measured batch grid through the maximum batch. The
trace record limit and debug defaults bound diagnostic collection.
To constrain an entry, supply the desired `compile.kernel.warpgroups`,
`compile.fragments.capacity`, `compile.pool.window` or
`compile.pool.page_k` in the schedule. Supplying a complete variant
menu also fixes the row widths. The compile report lists the measured
cells considered by the layout search and the final predictions.
