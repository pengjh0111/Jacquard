## D10 · Lease granularity

Compare 15 settings per layout and point to the corresponding layout at the original grain. L6 uses lookahead 2. The scan includes up to four parts. Each change passes the oracle. Equal cuts with two parts also require identical bits.

| layout | minimum | speedup | leases | gap µs | tail | wins |
| --- | --- | --- | --- | --- | --- | --- |
| L0 | 1 | 0.950 | 1921.500 | 22.928 | 0.385 | 3 |
| L0 | 2 | 0.921 | 1921.500 | 21.360 | 0.390 | 0 |
| L0 | 4 | 0.912 | 1990.000 | 21.456 | 0.336 | 6 |
| L0 | 7 | 0.937 | 2684.000 | 23.696 | 0.303 | 5 |
| L0 | 14 | 0.853 | 4920.000 | 24.016 | 0.223 | 2 |
| L6 | 1 | 1.034 | 2112.000 | 13.504 | 0.282 | 2 |
| L6 | 2 | 0.992 | 2112.000 | 14.880 | 0.291 | 5 |
| L6 | 4 | 1.002 | 2508.000 | 14.224 | 0.283 | 3 |
| L6 | 7 | 0.931 | 3296.500 | 15.536 | 0.271 | 3 |
| L6 | 14 | 0.815 | 4920.000 | 16.464 | 0.240 | 3 |

The table pools maximum part counts. Per-point winners in best.csv retain both coordinates. The same minimum can produce different effective cuts with different prices. Small advantages within drift are inconclusive.

![Speedup against own layout](summary.svg)
