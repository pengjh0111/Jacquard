## D3 · Combine and frame lifetime

P3 snapshots the token list location and live extent before finishing. All 48 production comparisons require bitwise equality. The phase trace includes whole executor records ending after the first down chain starts. Idle is executor-weighted.

| B | speedup | idle before | idle after | w2 speedup |
| --- | --- | --- | --- | --- |
| 1 | 1.023 | 0.726 | 0.725 | 1.015 |
| 4 | 1.022 | 0.662 | 0.617 | 1.080 |
| 16 | 1.042 | 0.622 | 0.520 | 1.126 |
| 64 | 1.052 | 0.739 | 0.653 | 0.990 |
| 256 | 1.038 | 0.767 | 0.567 | 1.177 |
| 1024 | 1.038 | 0.709 | 0.447 | 1.069 |

One counter arrival per live token and panel follows from unique top-k IDs. The measured return value counts sums. When every item has one token the slope is unidentified. The microbenchmark isolates arrival from sum and uses the W1 hidden dimension and top k.

| layout | B | intercept ns | ns/token | R² |
| --- | --- | --- | --- | --- |
| default | 1 | — | — | — |
| default | 4 | 1773.964 | 1893.830 | 0.202 |
| default | 16 | 1976.600 | 2345.038 | 0.430 |
| default | 64 | -718.560 | 3332.507 | 0.548 |
| default | 256 | -11139.226 | 3784.615 | 0.552 |
| default | 1024 | -39155.330 | 4138.062 | 0.476 |
| dual | 1 | — | — | — |
| dual | 4 | 1844.133 | 1977.546 | 0.211 |
| dual | 16 | 2103.050 | 2505.290 | 0.446 |
| dual | 64 | -490.606 | 3520.029 | 0.552 |
| dual | 256 | -11344.855 | 4003.832 | 0.558 |
| dual | 1024 | -39102.585 | 4307.184 | 0.482 |

![64-token item time (µs)](summary.svg)
