# Device calibration

Run a probe build on the target GPU from the repository root. The device key uses the
lowercase name with non-alphanumeric runs collapsed to hyphens, followed by
`-cc<major><minor>-sm<count>-mem<integer MHz>`. The CUDA driver API version is metadata.
The command for an uncalibrated device is printed by the compiler.

```sh
PYTHONPATH=bench python -m jqcalibrate --device 0 --groups stream,sync,step,dispatch --out "calibration/$key.json"
```

Schema 1 stores the device snapshot, a command and revision stamp, and a groups object.
A scalar holds a median. A grid holds increasing axes and flattened median values with
the last coordinate varying fastest. The raw report stores percentiles. Replacing selected
groups leaves all other group values intact. Only the cost model interprets the groups.
An incompatible key, absent group or out-of-range query is an error.

| Group | Field | Coordinates and units | Measurement |
|---|---|---|---|
| stream | rate | Page bytes (8, 16, 32 KiB), in-flight bytes per SM (32–192 KiB), active fraction (0.25, 0.5, 1). Result in bytes/ns per active SM. | P2 private TMA, touch |
| stream | first_hbm, first_l2 | ns | Single cold and warm page, timed to completion |
| sync | gpu, cluster, barrier, claim, contended | ns | P6 tight global flag and remote arrival half round trips, cluster barrier, relaxed claims on one CTA and the full grid |
| step | ss, fixed, ss_k2, fixed_k2 | States 1 and 2, widths 8 through 256 by powers of two. Nanoseconds per resident SW128 page and per command, K of one and two. | P10 issues one group per page and drains once per command. The time difference of 64 and 8 pages divided by 56 estimates the slope. The intercept includes timer overhead and may be negative. |
| dispatch | cycles, budget_bytes | Cycles per command and bytes of active inline handlers | P11 grouped runs of 1, 4, 16 commands and 1, 2, 4, 8, 16 handlers |

The collector runs 5 warmups and 30 samples per point. P2 uses all six multiples
of 32 KiB through 192 KiB. It divides delivered bytes by event duration and the
actual active CTA count. First-page latency uses the first transaction on one
active CTA at depth one, with a flush before each sample for HBM and repeated
access for L2. The warm label describes the access pattern, not a cache counter.
P6 uses the lowest and highest visible SM identifiers for its global exchange.

P11 reports the median of the three run-length medians of paired cycle differences.
The first measured count exceeding 1.2 times the one-handler cost sets the budget.
Without a crossing, the largest tested size is a lower bound. The budget includes
the common kernel body. The per-handler estimate is the slope of queued SASS size
between the first and last count. cuobjdump provides the instruction offsets.
Raw probe arguments, p10, median and p90 are in the milestone results.

## Cross-SM measurements

Run this after the four initial groups. The same key must identify the existing
profile. The profile stamp records the most recent group replacement. Individual
measurement stamps remain with the results for the milestone that ran them.

```sh
PYTHONPATH=bench python -m jqcalibrate --device 0 --groups share,retention,move,reduce,launch --out "calibration/$key.json"
```

| Group | Coordinates and units | Collection boundary |
|---|---|---|
| share.cluster | 2, 4, 8 consumers by 0, 500, 2000 ns delay | P2 delivered TB/s for V2 divided by V1 at depth 4 and 16 KiB pages, full activity |
| retention | 0.5, 4, 16 MiB by page age in ns | P7 fraction classified as hits, per cache policy |
| move | 2048, 4096, 8192, 16384, 32768 bytes | P4 sender start to receiver readiness in ns for CTA, cluster and global paths |
| reduce | 2, 3, 8 producers by 2048, 16384 bytes | P5 last producer to completion in ns for cluster pushes and global slots |
| launch | gap, pdl | P1 adjacent kernel gap and first dependent start relative to primary end in ns |

The five groups use 30 repetitions per point. The launch cases are cooperative
with a two-CTA cluster. The PDL primary runs for 50 microseconds with a halfway
trigger. The secondary uses an 8 MiB set. The movement cases use S1b, S2a and
S3a without background interference. P5 uses R1 and R6. Bucket choices do not
depend on measured latency limits for these mechanisms.

P7 uses default hints, evict-last on the first reader, evict-first on background
traffic, both hints, or hinted prefetch. It timestamps issue at both readers
and retains the first reader's scan span separately. The second reader visits
the pages in reverse order. Launch delays of 0, 5, 15, 35, 70, 120, 170 and
200 microseconds provide coverage. Each page goes to the nearest age center
at 0, 10, 25, 50, 100, 150 or 200 microseconds, with ages above 225 microseconds
excluded. Zero represents short ages. Each set size has a latency cutoff at
the midpoint of the cold and warm median times. The collector pools pages
per repetition and age bin before reporting p10, median and p90 of hit
fractions. It requires at least 20 populated repetitions per bin. These
are latency classifications under background traffic. Cache counters were
not used. Linear interpolation uses the actual units of each axis.
