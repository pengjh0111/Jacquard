## D4 · Opening

The first two launches of the isolated probe are warmups. Each measured launch makes two calls. W varies independently of grid occupancy. Every production CTA reports its own clock offsets in ns.

| workers | first µs | repeat µs | loop share |
| --- | --- | --- | --- |
| 4 | 6.016 | 5.664 | 0.235 |
| 33 | 7.296 | 6.864 | 0.372 |
| 66 | 8.928 | 8.480 | 0.489 |
| 131 | 12.448 | 12.064 | 0.635 |
| 132 | 12.416 | 12.032 | 0.635 |
| 264 | 25.872 | 25.440 | 0.816 |

Loop 2 includes residual capacity arithmetic. Load includes the initial pricing pass. Blank work has no routed timestamp and is excluded from the medians. For shared experts a successful direct launch can be static. Packing publication batches one contiguous expert range.

| layer | B | routed CTAs | boot µs | pack µs | launch to page µs | counts to page µs | direct OK | blocked |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W1 | 1 | 262 | 24.416 | 0.160 | 23.680 | 48.704 | 262 | 0 |
| W1 | 64 | 262 | 23.872 | 5.440 | 22.560 | 51.936 | 262 | 0 |
| W1 | 1024 | 262 | 23.456 | 76.128 | 23.008 | 122.816 | 262 | 0 |
| W5 | 1 | 262 | 24.256 | 0.992 | 60.352 | 85.920 | 262 | 0 |
| W5 | 64 | 262 | 24.288 | 4.576 | 51.904 | 80.912 | 262 | 0 |
| W5 | 1024 | 262 | 24.176 | 57.360 | 709.264 | 791.440 | 262 | 0 |

![First build time by W (µs)](summary.svg)
