## D7 · Page source and concurrency

Report weight bytes per ns per SM over the grid makespan, with 128 pages per chain and 15 repetitions. The cold reference is the fastest matched pure stream without activation at each active count. Each page carries 32 KiB of weights.

| SMs | cold | D2 | D3 | D4 | first 95% (D,source) |
| --- | --- | --- | --- | --- | --- |
| 1 | 162.822 | 26.881 | 47.097 | 52.873 | unreached |
| 8 | 131.863 | 24.707 | 45.990 | 52.852 | unreached |
| 33 | 75.242 | 21.268 | 37.374 | 49.555 | unreached |
| 66 | 42.764 | 17.634 | 32.070 | 40.592 | (4, 1) |
| 132 | 23.068 | 16.495 | 22.234 | 22.337 | (3, 0) |

Sources 0 to 3 are a 64-row box, a packed 32 KiB transfer, four packed 8 KiB transfers and a 128-row box. Pure streams can use D=1. Pipe requires D>1 and keeps one MMA group outstanding. Dense D=5 or 6 exceeds opt-in SMEM. The D4 production build fits external routing only. The atomic rival uses a single active lane in its warp.

| source | pure | +act | +MMA | both | both D4 |
| --- | --- | --- | --- | --- | --- |
| 0 | 22.642 | 22.463 | 20.302 | 16.495 | 22.337 |
| 1 | 23.007 | 22.875 | 21.679 | 17.958 | 22.626 |
| 2 | 22.983 | 22.859 | 21.679 | 13.594 | 22.560 |
| 3 | 22.649 | 22.490 | 20.331 | 19.435 | 22.360 |

![Production page source at D=4 (B/ns/SM)](summary.svg)
