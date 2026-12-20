# Schedule v2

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
`schema` (2), `device` and `limits`. These identify the target, available
resources and layer dimensions. They must match on import. Version 1
files are rejected. The compiler also writes `compile_report.json`
with the entry size estimates, dispatch cycles, modes and tables.

## Field reference

`jq-compile --print-schedule-schema` lists the paths below. Integers are
nonnegative unless marked signed. Runtime tables are packed into
`runtime.bin` as 32-bit words. A table update validates the entire
schedule before copying to the original device address on the current
stream. Order updates and graph launches on the same stream or with
events. The engine owns one workspace.

| Path | Type and domain | Reader | Default source |
|---|---|---|---|
| `compile.kernel.warpgroups` | integer ≥2 within CTA limit | worker layout | groups |
| `compile.kernel.threads` | integer, 128 per group | launch | group count |
| `compile.kernel.page_k` | integer, one 128-byte BF16 panel | TMA descriptors | page_k |
| `compile.kernel.max_parts` | integer 2–8 | partial storage | max_parts |
| `compile.modes` | one balanced mode and optionally one stream mode | register protocol | device pool, mode_delta_steps |
| `compile.pool.depth` | integer, inflight + 1 through 64 | operand window | inflight |
| `compile.pool.slot_bytes` | integer, two 64-row BF16 tiles | page pool | panel geometry |
| `compile.variants` | ordered array of N and S | chain dispatch | legal width menu and policy widths |
| `compile.strategies` | ordered list stream, outer, resident, permute | strategy decoder | activation menu |
| `compile.entries` | ordered array of end and widths | launch, variant visitor | dispatch SASS estimate and code_budget |
| `compile.controllers` | integer 0 or 1, leave a worker | grid | controllers |
| `compile.inbox.capacity` | positive grants per worker per invocation | mailboxes | inbox_capacity |
| `compile.cluster` | integer 1 | launch | one CTA per SM |
| `compile.pdl` | supported boolean | launch and device wait | pdl |
| `compile.route.form` | gemv or mma | opening | minimum total calibrated opening time |
| `compile.route.splits` | integer 1–8, no more than hidden panels | opening and select | one |
| `compile.static.placement` | round_robin | shared expert bootstrap | cyclic key ownership |
| `compile.prefix.pages` | integer through number of hidden panels | L2 prefetch | prefix_pages |
| `compile.ready.capacity` | integer 1–64, subject to P6 | dispatch frames | active |
| `compile.ready.scan_limit` | integer 1 through capacity | validation | capacity |
| `compile.trace_records` | integer 1–1048576 per warp | trace storage | trace_records |
| `runtime.tables.page_cost` | two positive integers per page | bootstrap | unit, stream, pool, step, strategy and dispatch |
| `runtime.tables.chain_fixed` | two integers per chain | bootstrap | unit, lease and step |
| `runtime.tables.merge_cost` | two integers, amortized merge cost per row | bootstrap fixed term | reduce |
| `runtime.tables.strategy` | expert count ranges per entry | bootstrap | cheapest calibrated strategy and legal forced widths |
| `runtime.tables.lease_target` | batch ranges with positive cost | bootstrap | mean work divided by lease_waves, bounded below by target_rows rows |
| `runtime.tables.sigma` | Q16 fraction of a row | cut snapping | sigma |
| `runtime.tables.static_load` | integer per grid CTA, controller suffix ignored | initial load balancing | zeros plus actual shared work |
| `runtime.tables.feed` | one of self or delegate per compiled variant in menu order | fragment publication | E0 supply comparison |
| `runtime.tables.mode` | signed benefit for each variant in order | mode selection | difference in unit costs |
| `runtime.tables.reconf` | integer switching cost | mode selection | reconf including drain |
| `runtime.mode_lookahead` | integer 1 through capacity | local mode selection | mode_lookahead |
| `runtime.mode_hysteresis` | Q16 multiplier | mode selection | mode_hysteresis |
| `runtime.control.hysteresis` | batch ranges with ns | migration threshold | control round and handoff |
| `runtime.control.alpha` | Q16 fraction greater than zero | measured speed filter | control_alpha |
| `runtime.control.move_limit` | integer migrations per round | controller | control_move_limit |
| `runtime.control.horizon` | integer leases protected after issue cursor | controller | control_horizon |
| `runtime.control.pool_threshold` | positive remaining cost | suffix grant | maximum of row and handoff cost |
| `runtime.control.spin` | integer ns | controller loop | sync.gpu |
| `runtime.control.initial_rate` | positive Q16 cost units per ns | forecast | unit rate in ns/ns |
| `runtime.control.min_time` | positive ns | forecast sample filter | control_min_time |
| `runtime.phi` | Q16 fraction, zero without controller | unassigned suffix | zero |
| `runtime.worker.spin` | integer ns | idle worker | spin |
| `runtime.preissue.depth` | integer 0 through window depth | pages supplied before a chain is published | selected window depth |
| `runtime.preissue.fragments` | integer 1 through frame capacity | parallel opening and outstanding preissues | smaller of frame count and MMA executor count |
| `runtime.worker.poll` | positive ns | idle completion poll | calibrated sync time |
| `runtime.lease.min_per_worker` | positive integer | per-phase bootstrap target | lease waves |
| `runtime.prefetch.w2_pages` | integer 0 through w2 extent | first blocked issue attempt | window depth clipped to w2 |
| `runtime.ready.scan_limit` | integer 1 through compile limit | selection | capacity |
| `runtime.ablation.migrate` | boolean | controller | true |
| `runtime.ablation.strategy` | auto or a compiled strategy | strategy expansion | auto |
| `runtime.ablation.mode` | auto, compute or available stream | mode selection | auto |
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
All frames share the layout and each active frame needs a full window.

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

## Where the M4.6 fields went

| Former setting | v2 destination |
|---|---|
| all and per-length patches | one compile object, one runtime object and entry intervals |
| kernel cluster, groups, page_k, pdl | cluster, kernel.warpgroups, kernel.page_k, pdl |
| kernel states, widths, pair | variants, entries and the outer strategy |
| producer and compute registers, mma_inflight | mode caps and mma_inflight |
| kernel depth, act.depth, act.warps | pool depth, mode activation storage, capability masks |
| act.mode for w13 and w2 | expert strategy table for w13, contiguous TMA for w2 |
| prologue router form and splits | route form and splits |
| select placement and tokens_per_unit | distributed opening items |
| combine tokens | final arrival in token and output row order |
| static placement, workers and explicit owners | round-robin static leases over the worker grid |
| prefix assignment, form and pages | distributed L2 prefix pages |
| cuts receive_slots, channels and push_max_bytes | last arrival over global partial slots |
| partition rule, costs and static_load | integer page, fixed, merge, target and static load tables |
| snap thresholds for CTA, cluster and global | one sigma |
| traversal, order, expert_order and blocks | immutable key order and width per expert count |
| claims fractions and lookahead | one unassigned fraction, controller horizon and inboxes |
| per-projection weight and activation cache hints | implicit access policy, evict-last for packed activations |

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
