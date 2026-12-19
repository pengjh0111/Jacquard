# Device calibration

The capability chooser consumes a schema 4 JSON file. Each profile names
one device configuration. The key combines the normalized device name,
compute capability, SM count and memory clock in MHz. The driver version
is metadata. The device key must match the queried device. The compiler
diagnostic names a missing group or value and the selected profile.

## Collection

For an initial profile, use the [WP11a collection script](../reports/m5/experiments/E5/calibrate.sh)
from the M5 tree. The collector runs the M5 worker with the pre-pricing
chooser so the initial run does not need its own output. Use an isolated
editable installation of that revision with the probe executables built.
Keep the output directory outside Git. Use an idle GPU.

```sh
export CUDA_VISIBLE_DEVICES=0
export JQ_COLLECTOR=/path/to/wp11a
export JQ_RESULTS=$(mktemp -d)
bash reports/m5/experiments/E5/calibrate.sh
```

Install the resulting device.json under calibration/ as
`<device.key>.json` and rebuild. For a refresh from an installed profile,
use the command below. A comma-separated subset replaces only its own
groups and stamps. The production groups compile real kernels and need a
matching installed profile. The primitive groups use the probe binaries
and can be collected independently.

```sh
PYTHONPATH=bench python -m jqcalibrate --device 0 \
  --groups pool,lease,strategy,control,reconf,reduce,stream,step,sync,retention,launch,dispatch,unit,prologue \
  --out "$JQ_RESULTS/device.json" --results "$JQ_RESULTS/raw"
```

The file contains `schema`, `device`, per-group `stamps` and `groups`.
Scalars hold estimates. A grid contains increasing axes and a flat list
of values with the last coordinate varying fastest. CostModel performs
multilinear interpolation. Queries outside the measured interval fail.
RuntimeTables projects the working set, activity, activation depth and
pipeline depth onto sampled limits before lookup. These boundary
estimates are not measurements outside the sampled range.

## Measurements and consumers

| Group | Fields and units | Producer and use |
|---|---|---|
| stream | rate in bytes/ns per SM by page bytes, in-flight bytes and active fraction. first_hbm and first_l2 in ns | P2. Weight throughput, residual row sharing and first-page latency |
| retention | default, evict_first, evict_last, both, prefetch. Probability by working set bytes and age in ns | P7 cold/hot latency classification. Default curve weights the first-page estimate. Other curves document the retained probe |
| launch | gap, pdl in ns | P1. The layer model charges gap. PDL timing is diagnostic |
| step | ss and fixed for one group in flight, ss_k2 and fixed_k2 for two. ns/page and ns/chain by S and N | P10 resident WGMMA. Compute and fixed lower bounds |
| sync | gpu, cluster, barrier in ns | P6. GPU signal cost for polling and completion. Cluster values are probe observations |
| pool | pair in ns, rate in bytes/ns per active SM by depth, peak_depth in pages | P13 allocation and release. P2 transfer curve limits projected throughput |
| lease | cas, race, mail, progress in ns | P13 uncontended issue, competing issue and migration, mailbox exchange and progress publication. Fixed work and handoff costs |
| control | round and transfer in ns by worker count | P13 single decision with a synthetic imbalance and CAS-to-receiver issue. Hysteresis and pool threshold |
| reconf | a_to_b_ns, b_to_a_ns, drain_a_to_b_ns, drain_b_to_a_ns | P12 persistent transitions. Larger directional cost including arrival spread sets the switching threshold |
| strategy | gather, tma in ns per tile, permute in ns for the complete copy by N and hidden width | P13. Movement bounds and packing cost per token |
| reduce | write, release, sum in ns by parts and FP32 bytes per part | P13 last arrival. Amortized merge surcharge for a two-part split |
| dispatch | sass in bytes and entry in cycles by compiled variant count | Production external trace and cuobjdump. Code budget and work selection bound. A singleton entry is charged the first measured pair |
| unit | matrix_N_S_strategy_mode followed by page in ns/page, fixed in ns/chain or r2 | Production chain intervals joined to lease logs. Per-strategy prices and signed register mode benefit |
| prologue | H_E_k_source_form followed by route, select, hop, bootstrap or total in ns by B | Production trace. Total spans x ready through bootstrap. Exact H, E, k matches take precedence. Other shapes use inverse log-distance weighting |

The standalone grids use 30 repetitions. Production traces use five
observations after warmup. The select counter is released before the
last select trace is written. A negative hop measures overlap between
publication and logging. The total uses independent endpoint timestamps.
Dispatch includes broadcast and instrumentation. SASS size is measured
on a traced entry. Measure latency separately on an uninstrumented build.

The unit regression fits medians over four page counts and clips negative
coefficients to zero. R² is recomputed after clipping. The step estimator
uses differences of two resident-chain lengths. Its two endpoint scores
do not establish accuracy at other lengths. The other groups use direct
measurements. [The E5 script](../reports/m5/experiments/E5/fits.py)
checks group provenance and reconstructs the fit tables.

The chooser evaluates a closed-form work estimate on equal-weight
uniform, Zipf and hot samples. The compiler emits integer nanosecond
costs for bootstrap. Lease ownership and migration run only on the
GPU. See [Schedule v2](schedule.md) for the individual fields.
