## D6 · Phase dependency replay

Replay uses measured fragment service and frame availability, frozen executors, observed launch offsets and median transition cost by phase and lease boundary. Striping distributes sorted up leases cyclically. The graph retains the actual row cuts. A positive delta means an earlier finish.

| layout | B | used | total | MdAPE % | K µs | stripe µs | both µs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| auto | 1 | 13 | 14 | 6.183 | 0.352 | -7.136 | -3.872 |
| auto | 4 | 8 | 8 | 1.898 | 0.528 | -8.776 | -2.896 |
| auto | 16 | 14 | 14 | 7.313 | 0.000 | 5.232 | 5.232 |
| auto | 64 | 13 | 14 | 10.635 | 0.000 | 22.208 | 22.208 |
| auto | 256 | 7 | 8 | 10.845 | 0.000 | -41.376 | -41.376 |
| auto | 1024 | 8 | 8 | 4.927 | 0.000 | 17.624 | 17.624 |
| default | 1 | 14 | 14 | 3.043 | 0.000 | -9.232 | -2.192 |
| default | 4 | 8 | 8 | 1.084 | 0.432 | -21.456 | -21.456 |
| default | 16 | 14 | 14 | 2.502 | 0.000 | -19.552 | -19.552 |
| default | 64 | 14 | 14 | 3.632 | 0.000 | -1.280 | -1.280 |
| default | 256 | 7 | 8 | 2.035 | 0.000 | 8.672 | 8.672 |
| default | 1024 | 8 | 8 | 0.162 | 0.000 | 16.016 | 16.016 |

Validation compares against last observed fragment finish in the instrumented invocation. A 15% absolute error screen excludes poorly reproduced points. Service is held fixed, including contention. Migration, mode order, transfer costs and new cache effects are not recomputed. Plan and timing clocks have separate origins. The retirement bound is conservative. Grouped publications can overestimate a subrange dependency.

| prefetch pages | paired speedup | w2 median µs | w2 ratio |
| --- | --- | --- | --- |
| 0 | 1.006 | 344.960 | 0.996 |
| 2 | 1.002 | 345.728 | 1.014 |
| all | 1.002 | 348.032 | 1.001 |

![Median signed gain from K-span release (µs)](summary.svg)
