# E3. Opening and service costs

## Setup

All times in [opening.csv](opening.csv) are ns relative to the first CTA entry. Each timestamp is the median of nine graph observations after warm-up. The first page and chain exclude zero values. The finish is the latest useful worker finish. Tail excludes the controller. The bootstrap_delta column uses differences of grid minima. bootstrap_local uses the median within-CTA difference.

## Results

| Workload | Route | B | Ready to logits µs | Counts µs | Bootstrap µs | First page µs | First chain µs | Counts to page µs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| W1 | uniform | 1 | 0.864 | 4.352 | 22.912 | 50.656 | 54.560 | 46.304 |
| W1 | uniform | 64 | 0.864 | 4.832 | 22.752 | 52.640 | 57.824 | 47.808 |
| W1 | uniform | 1024 | 0.928 | 8.064 | 23.072 | 124.512 | 131.680 | 116.448 |
| W1 | natural | 1 | 11.744 | 18.592 | 22.608 | 63.328 | 68.256 | 44.736 |
| W1 | natural | 64 | 11.232 | 19.168 | 22.208 | 66.720 | 71.872 | 47.552 |
| W1 | natural | 1024 | 51.040 | 62.240 | 22.464 | 177.184 | 183.840 | 114.944 |
| W5 | uniform | 1 | 1.376 | 12.128 | 23.360 | 10.368 | 46.816 | -1.760 |
| W5 | uniform | 64 | 1.408 | 12.416 | 23.168 | 10.432 | 49.536 | -1.984 |
| W5 | uniform | 1024 | 1.248 | 14.656 | 23.392 | 10.304 | 101.152 | -4.352 |
| W5 | natural | 1 | 18.720 | 24.928 | 23.168 | 9.856 | 59.552 | -15.072 |
| W5 | natural | 64 | 18.432 | 24.896 | 22.528 | 9.856 | 61.216 | -15.040 |
| W5 | natural | 1024 | 37.728 | 46.592 | 22.976 | 9.920 | 132.128 | -36.672 |

| Workers | Decision µs | CAS to issue µs |
|---:|---:|---:|
| 4 | 15.360 | 3.264 |
| 16 | 21.024 | 3.360 |
| 64 | 24.768 | 3.232 |
| 128 | 27.472 | 3.376 |
| 256 | 30.480 | 3.296 |

[Fragment services](service.csv) have 720 exact geometry and supply matches among 720 phase and variant aggregates. Median production time per page divided by E0 service is 1.080. The quotient includes the production epilogue and trace. The P14 sweep uses an eight-page segment with its own reduction sink. Shared up chains gather contiguous rows. The comparison cell gathers from a token list.

- Gap between chains on one executor has a median of 16960.0 ns over 300 nonempty case medians.
- Delegated feed pickup has a median of 4320.0 ns over 300 nonempty case medians.
- Transfer to issue has a median of 399424.0 ns over 297 nonempty case medians.
- Last observed failed acquire to hidden publication has a median of 2304.0 ns over 287 nonempty case medians.

Register transitions cost 192.0 and 64.0 ns in the two isolated directions, before drain. [Raw samples](calibration_reconf.json).

![Time to first page](summary.svg)

## Observations

The [M5 diagnosis](reference.md) isolated an unsplit route operation. The new observations are production timestamps with the selected split count. The old diagnostic used trace markers. Their difference is descriptive. Bootstrap uses twelve block barriers. Shared work can issue before logits. Its negative counts-to-page interval is intentional. The static timestamp does not identify the later routed page. The [isolated controller probe](calibration_control.json) uses synthetic progress, while the transfer column in the opening data comes from actual migrations. Missing entries mean no observations. The transition column spans any intervening work, including combine and control.
