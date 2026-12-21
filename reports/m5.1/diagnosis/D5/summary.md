## D5 · Code footprint and repeated execution

W1 small retains only the active token 128 visitor. The instruction probe repeats a dependent IMAD sequence in the same launch. Requested KiB exclude function entry and return. Static line counts use the innermost line table location.

| menu | routing | B | bytes | boot ns | counts to page ns | round ns | boot Δ ns |
| --- | --- | --- | --- | --- | --- | --- | --- |
| default | internal | 1 | 1213824 | 24320 | 48608 | 15136 | 9856 |
| default | internal | 64 | 1213824 | 24352 | 51904 | 14208 | 9504 |
| default | internal | 1024 | 1213824 | 23520 | 123168 | 13184.000 | 9792 |
| default | external | 1 | 1203200 | 24512 | 48800 | 14672.000 | 10208 |
| default | external | 64 | 1203200 | 23424 | 51936 | 25952.000 | 9920 |
| default | external | 1024 | 1203200 | 23328 | 122656 | 14112.000 | 10400 |
| small | internal | 1 | 647936 | 25184 | 47616 | 15232 | 9856 |
| small | internal | 64 | 647936 | 24064 | 51200 | 16896 | 9504 |
| small | internal | 1024 | 647936 | 23936 | 123488 | 13184.000 | 9792 |
| small | external | 1 | 637184 | 23872 | 48576 | 14208 | 10208 |
| small | external | 64 | 637184 | 24448 | 51520 | 17280 | 9920 |
| small | external | 1024 | 637184 | 24448 | 124864 | 13184 | 10400 |

The bootstrap repeat is a separate full-menu run. It reuses data and instructions. Neither the repeat delta nor the straight-line probe isolates a production instruction miss rate. Probe rounds have synthetic progress and a separate transfer workload.

| isolated W | p13 round µs | entry bytes |
| --- | --- | --- |
| 4 | 15.152 | 150272 |
| 16 | 21.024 | 150400 |
| 64 | 24.576 | 150272 |
| 128 | 27.296 | 150272 |
| 256 | 30.224 | 150272 |

![First minus repeat (ns/KiB)](summary.svg)
