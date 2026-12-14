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
| step | ss | State count (1, 2), N (powers of two from 8 to 256). Result in ns per page. | P10 resident pages, same instruction sequence for each contraction |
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
