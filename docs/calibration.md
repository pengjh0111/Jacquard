# Device calibration

The capability chooser reads a schema 6 profile from
`calibration/<device.key>.json`. The key combines the normalized device
name, compute capability, SM count and memory clock in MHz. Device
limits come from the target and the device query. An incompatible
profile, missing group, missing service or out-of-range query fails
compilation. The production compiler reads these data only during
`jq-choose-capabilities`. Neither the verifier nor the runtime
consults measured costs to decide legality.

## Collection

Use an idle GPU and a clean checkout with an isolated editable
installation. Start in the repository root with the probes built.
A new output directory and empty probe cache are sufficient.

```sh
export CUDA_VISIBLE_DEVICES=0
out=$(mktemp -d)
export XDG_CACHE_HOME="$out/cache"
PYTHONPATH=bench python -m jqcalibrate --device 0 --out "$out/calibration.json" \
  --groups lease,control,feed,gather,strategy,reduce,step,stream,fragment,sync,launch,retention,reconf,tail,exit,concurrency,dispatch,prologue
```

The collector writes independent groups first. Only the dispatch and
prologue collectors request `--sample-opening`. This compilation mode
requires explicit groups, frame count, window, page sizes, row menu and
router. It reads the new profile, skips opening prediction and emits
the fixed measurement kernel. A normal compile requires all 18 groups.
Use the new file via `jq.compile(spec, calibration=...)` or install it
under its device key in `calibration/` and rebuild the package.
To refresh selected independent groups, supply a schema 6 profile for
the same device as the output. The raw file named in each stamp holds
the samples, probe invocation and device metadata for dispersion analysis.

```sh
PYTHONPATH=bench python -m jqcalibrate --device 0 \
  --groups step,stream,fragment --out "$out/calibration.json" --results "$out/raw"
```

## Measurements and consumers

The file contains `schema`, `device`, per-group `stamps` and `groups`.
Unless otherwise indicated, times are medians in nanoseconds.
Each ordinary grid stores ascending numeric `axes` and flat `values`
with the final coordinate varying fastest. Queries use multilinear
interpolation. Discrete fragment coordinates require an exact match.

| Group | Fields and units | Producer and use |
|---|---|---|
| stream | rate_64, rate_128, rate_256 in B/ns/SM by bytes in flight and active fraction | P15 cold weight pages of 64 rows and PageK BF16 columns. Depth runs from one through the opt-in shared memory limit. Bounds both projections. |
| fragment | One median ns/page per key `K_D_pre_N_S_token_pair_source_delegate_full` | P14 uses the production fragment loop. The source codes 0, 1 and 2 denote gather, dense and resident. Pair codes 0, 1 and 2 denote single, shared weight and shared activation. Full is zero for a single SM and one for the device. The chooser ranks layouts using the full grid. Single-SM results diagnose latency. |
| step | row_page, row_fixed, token_page, token_fixed by S, N, PageK and MMA inflight | P10 measures resident MMA. Time per page and fixed ns per chain bound service. The end-point fit uses 8 and 64 pages. R² includes 36-page observations. |
| feed | pickup | P13 times publication to an immediately eligible executor. Charged once per delegated fragment. |
| gather | gather by token count and PageK | P13 measures the segmented 16-byte copies and the operand barrier. Used for the resident fill. |
| strategy | pack in ns/token by row count and tma in ns/page by width | P15 distributes 4096-column rows across the grid. P13 measures a dense page at PageK 64. The chooser scales pack service by the hidden size and uses the dense fragment grid for traversal. |
| reduce | write, release and sum by parts and bytes | P13 times FP32 partials. The model uses a two-part estimate. |
| tail | arrival and final by active SMs, rows, k and panel width | P19 uses the production last arrival and ordered sum. The incremental winner cost is shared across contributors. |
| concurrency | joint by active fraction and frame count | P16 measures ns per page per SM over all frames for the dense self-supplied token tile with 128 rows, PageK 128, D=2 and P=1. |
| exit | departure by active SMs and counters | P19 records the slowest CTA in the bank preparation and departure protocol. The first sample bounds counts below 256. |
| prologue | `H_E_k_source_form_splits_field` by batch | Optional production timestamps on W1–W5. Fields are entry, route, select_hop, bootstrap, issue and total. Select includes waiting for publication. Total runs from input readiness until bootstrap and the first observed page have both occurred. |
| dispatch | sass in bytes and entry_ns by variant count | Disassemble complete entries with cuobjdump and time entry to input readiness. Code size limits the entry partition. Entry time is diagnostic. |
| control | round and transfer by worker count | P13 uses an imbalanced synthetic progress sample and an idle receiver. One parallel decision and CAS-to-issue time inform migration hysteresis and the move limit. |
| lease | cas, race, progress, mail, insert and repeat | P13 times issue, competing issue and migration, progress update, mailbox delivery, ordered insertion and repeated migration. These supply the fixed and handoff costs. |
| reconf | a_to_b_ns, b_to_a_ns, drain_a_to_b_ns, drain_b_to_a_ns | P12 measures register changes and drain. The larger direction sets the switch threshold. |
| sync | gpu, cluster and barrier | P6 times synchronization primitives. GPU signaling determines polling, prefetch distance and the dependency term. Other values are diagnostic. |
| retention | default, evict_last, evict_first, both and prefetch | P7 estimates hit probability from cold and hot latency samples by working set bytes and age in ns. Diagnostic only. |
| launch | gap and pdl | P1 measures a launch and overlap. The prediction charges the gap. PDL is diagnostic. |

## From samples to prices

The model estimates the active expert count and conditional occupancy
for each sample. It checks candidate shapes against complete fragment
measurements. A page costs the maximum of observed fragment service,
resident MMA time and weight bytes divided by the measured stream rate.
The fixed term includes issue, progress publication and optional feed
pickup. The activation strategy accounts separately for initial gathering
or packing. Device tables contain integer prices per variant and phase.

The whole-layer estimate sums launch, opening, two projection times,
dependency, packing, combine, the last incomplete wave and departure. Each phase
compares expected work and streaming demand across workers. The
dependency estimate uses one upstream unit and dispersion of expected
expert activity. It is an estimate of readiness skew. It does not run
the device scheduling algorithm on the host. The compiler report
contains the individual terms for each batch and routing sample.
No production chain interval is used to set a page price.

P14 includes segment transitions and a reduction that keeps the MMA
result live. Its eight-page segments can behave differently from
longer chains. P10's fixed term describes the MMA region. Activation
and reduction costs outside that region require separate probes.
An early shared transfer can hide the first routed issue from the
first-page timestamp. These limitations matter when interpreting E5.

## Heddle activation sources

Schedule version 7 binds the activation source separately from the
projection. For a routed Up gather, use source 0 with the Up page K.
Packing publishes a dense buffer, so a packed Up uses source 1 with
that same Up K. A resident Up uses source 2 and zero activation
preissue. Down reads dense H using its own K. The two extra entries
per variant in `runtime.tables.up_source_cost` hold the dense and
resident Up page prices in that order. Zero means the optional
service is unavailable. A forced strategy selecting such an entry
fails validation. The exact key also includes depth, preissue,
orientation, tile, sharing, supply and measurement extent.

These coordinates already exist in calibration schema 6. Regenerate
older schedules with the installed compiler. Profiles do not price a
variant measured on a different device or a different activation path.
See the M5.3 source, layout and preissue experiments for the separation
between fixed-price ablations and native automatic choices.
