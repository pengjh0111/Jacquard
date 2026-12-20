GPU NVIDIA H800 at fd50fc4118ba6fac3ce39e5ffe50c60e855afe3b

### Coverage

| Status | Count |
|---|---|
| ok | 2836 |
| infeasible | 88 |

### Cold weight stream

| SMs | PageK | Max D | Peak D | First D at 95% | KiB at 95% | B/ns/SM | TB/s |
|---|---|---|---|---|---|---|---|
| 1 | 64 | 28 | 12 | 6 | 48.000 | 76.830 | 0.077 |
| 1 | 128 | 14 | 10 | 6 | 96.000 | 126.152 | 0.126 |
| 1 | 256 | 7 | 7 | 5 | 160.000 | 185.392 | 0.185 |
| 16 | 64 | 28 | 24 | 9 | 72.000 | 75.852 | 1.214 |
| 16 | 128 | 14 | 14 | 11 | 176.000 | 111.361 | 1.782 |
| 16 | 256 | 7 | 7 | 6 | 192.000 | 112.412 | 1.799 |
| 33 | 64 | 28 | 21 | 13 | 104.000 | 70.205 | 2.317 |
| 33 | 128 | 14 | 9 | 7 | 112.000 | 74.515 | 2.459 |
| 33 | 256 | 7 | 5 | 4 | 128.000 | 74.642 | 2.463 |
| 66 | 64 | 28 | 10 | 6 | 48.000 | 42.501 | 2.805 |
| 66 | 128 | 14 | 5 | 3 | 48.000 | 42.806 | 2.825 |
| 66 | 256 | 7 | 3 | 2 | 64.000 | 42.501 | 2.805 |
| 99 | 64 | 28 | 8 | 4 | 32.000 | 29.648 | 2.935 |
| 99 | 128 | 14 | 4 | 2 | 32.000 | 29.762 | 2.946 |
| 99 | 256 | 7 | 2 | 2 | 64.000 | 29.755 | 2.946 |
| 132 | 64 | 28 | 6 | 3 | 24.000 | 22.907 | 3.024 |
| 132 | 128 | 14 | 8 | 2 | 32.000 | 22.931 | 3.027 |
| 132 | 256 | 7 | 4 | 1 | 32.000 | 22.959 | 3.031 |

### Four-slot acquire and return

| Units per slot | ns |
|---|---|
| 1 | 335.625 |
| 2 | 335.625 |
| 4 | 335.625 |
| 8 | 335.625 |

### Isolated pack of 4096 BF16 columns

| Tokens | ns | ns/token |
|---|---|---|
| 8 | 1312 | 164.000 |
| 16 | 1376 | 86.000 |
| 32 | 1504 | 47.000 |
| 64 | 1696 | 26.500 |
| 128 | 2592 | 20.250 |
| 256 | 4256 | 16.625 |

### Assembler menu

| Family | S | Cap | Accepted N | Rejected N |
|---|---|---|---|---|
| row | 1 | 128 | 8, 16, 24, 32, 40, 48, 56, 64 | none |
| row | 1 | 168 | 8, 16, 24, 32, 40, 48, 56, 64 | none |
| row | 1 | 200 | 8, 16, 24, 32, 40, 48, 56, 64 | none |
| row | 1 | 256 | 8, 16, 24, 32, 40, 48, 56, 64 | none |
| row | 2 | 128 | 8, 16, 24, 32, 40, 48, 56, 64 | none |
| row | 2 | 168 | 8, 16, 24, 32, 40, 48, 56, 64 | none |
| row | 2 | 200 | 8, 16, 24, 32, 40, 48, 56, 64 | none |
| row | 2 | 256 | 8, 16, 24, 32, 40, 48, 56, 64 | none |
| token | 1 | 128 | 128 | 192, 256 |
| token | 1 | 168 | 128, 192 | 256 |
| token | 1 | 200 | 128, 192, 256 | none |
| token | 1 | 256 | 128, 192, 256 | none |

### Best gathered weight rate by shape

| SMs | Family | N | S | K | D | Pre | Feed | ns/page | B/ns/SM |
|---|---|---|---|---|---|---|---|---|---|
| 1 | row | 8 | 1 | 256 | 3 | 3 | delegated | 655 | 50.027 |
| 1 | row | 8 | 2 | 128 | 3 | 3 | delegated | 616.250 | 53.173 |
| 1 | row | 16 | 1 | 128 | 4 | 4 | delegated | 457.250 | 35.832 |
| 1 | row | 16 | 2 | 128 | 3 | 3 | delegated | 667 | 49.127 |
| 1 | row | 32 | 1 | 128 | 4 | 4 | delegated | 702.250 | 23.331 |
| 1 | row | 32 | 2 | 64 | 4 | 4 | delegated | 524.750 | 31.222 |
| 1 | row | 64 | 1 | 128 | 3 | 3 | delegated | 1082.500 | 15.135 |
| 1 | row | 64 | 2 | 64 | 4 | 4 | delegated | 750.250 | 21.838 |
| 1 | token | 128 | 1 | 64 | 4 | 4 | delegated | 739.750 | 22.148 |
| 1 | token | 192 | 1 | 64 | 3 | 3 | delegated | 884 | 27.801 |
| 1 | token | 256 | 1 | 64 | 2 | 2 | delegated | 1264.500 | 25.914 |
| 132 | row | 8 | 1 | 256 | 3 | 1 | delegated | 1502.500 | 21.809 |
| 132 | row | 8 | 2 | 128 | 3 | 3 | delegated | 1502.500 | 21.809 |
| 132 | row | 16 | 1 | 128 | 4 | 2 | delegated | 857.500 | 19.107 |
| 132 | row | 16 | 2 | 128 | 3 | 3 | delegated | 1511.750 | 21.676 |
| 132 | row | 32 | 1 | 128 | 4 | 4 | delegated | 942.500 | 17.384 |
| 132 | row | 32 | 2 | 64 | 4 | 4 | delegated | 901.500 | 18.174 |
| 132 | row | 64 | 1 | 128 | 3 | 3 | delegated | 1163.500 | 14.082 |
| 132 | row | 64 | 2 | 64 | 4 | 4 | delegated | 1021.250 | 16.043 |
| 132 | token | 128 | 1 | 64 | 4 | 4 | delegated | 1005.500 | 16.294 |
| 132 | token | 192 | 1 | 64 | 3 | 3 | self | 1383 | 17.770 |
| 132 | token | 256 | 1 | 64 | 2 | 2 | delegated | 2269 | 14.442 |

### Matched time ratios

| SMs | Comparison | Pairs | Wins | Geomean |
|---|---|---|---|---|
| 1 | delegated/self | 208 | 207 | 0.869 |
| 1 | pre 1/off | 124 | 124 | 0.968 |
| 1 | pre full/off | 124 | 124 | 0.869 |
| 1 | resident/gather | 96 | 75 | 0.867 |
| 1 | weight shared / two solo | 128 | 128 | 0.656 |
| 1 | activation shared / two solo | 92 | 92 | 0.571 |
| 1 | dense/gather N=8 | 116 | 113 | 0.967 |
| 1 | pack+dense/gather N=8 | 116 | 37 | 1.021 |
| 1 | dense/gather N=16 | 102 | 102 | 0.927 |
| 1 | pack+dense/gather N=16 | 102 | 84 | 0.976 |
| 1 | dense/gather N=32 | 88 | 88 | 0.729 |
| 1 | pack+dense/gather N=32 | 88 | 88 | 0.769 |
| 1 | dense/gather N=64 | 66 | 66 | 0.599 |
| 1 | pack+dense/gather N=64 | 66 | 66 | 0.630 |
| 132 | delegated/self | 208 | 184 | 0.957 |
| 132 | pre 1/off | 124 | 108 | 0.984 |
| 132 | pre full/off | 124 | 110 | 0.929 |
| 132 | resident/gather | 96 | 13 | 1.259 |
| 132 | weight shared / two solo | 128 | 128 | 0.594 |
| 132 | activation shared / two solo | 92 | 92 | 0.678 |
| 132 | dense/gather N=8 | 116 | 99 | 0.991 |
| 132 | pack+dense/gather N=8 | 116 | 4 | 1.026 |
| 132 | dense/gather N=16 | 102 | 96 | 0.961 |
| 132 | pack+dense/gather N=16 | 102 | 37 | 0.994 |
| 132 | dense/gather N=32 | 88 | 87 | 0.799 |
| 132 | pack+dense/gather N=32 | 88 | 87 | 0.829 |
| 132 | dense/gather N=64 | 66 | 66 | 0.724 |
| 132 | pack+dense/gather N=64 | 66 | 66 | 0.749 |

Each ratio divides the first alternative by the second. A win means a ratio below one. The packed ratio charges one distributed pack per 4096-element K span and one row tile. Additional row tiles can amortize this charge. Resident time excludes initial placement. The cooperative ratio divides a paired duration by two solo durations. These ratios omit overlap across independent executors.
