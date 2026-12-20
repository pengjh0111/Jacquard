# E3. Scheduling costs

| Empty queue trial | Median cycles |
|---|---:|
| queue | 477 |
| chain_miss | 223 |
| chain_miss_and_warp_scans | 951 |

Extra cycles to scan with four independent warps and regroup amount to 728.

A bitmap acquisition and release took 325.5 ns. The depth sweep peaked at 3 slots.

| Slots | Bytes per ns per SM |
|---:|---:|
| 1 | 11.913 |
| 2 | 16.238 |
| 3 | 16.948 |
| 4 | 16.939 |
| 5 | 16.718 |
| 6 | 16.770 |
| 7 | 16.684 |
| 8 | 16.676 |

| Workers | Control round ns | Receipt and issue ns |
|---:|---:|---:|
| 4 | 11712 | 1920 |
| 16 | 48512 | 1920 |
| 64 | 189328 | 1952 |
| 128 | 377024 | 1952 |
| 256 | 752448 | 1968 |

| Transition | Switch ns | Arrival spread ns |
|---|---:|---:|
| a_to_b | 192 | 6848 |
| b_to_a | 64 | 320 |

| Kind | Median of selection medians in cycles |
|---|---:|
| aload | 7409.5 |
| chain | 2429.0 |
| combine | 7629.8 |
| control | 6562.5 |
| permute | 213103.8 |
| route | 1212.5 |
| select | 667.8 |
| wload | 5388.0 |

| W1 route | First wload at B=1 in µs | Worst count-to-issue through B=64 in µs | Count-to-issue at B=1024 in µs |
|---|---:|---:|---:|
| natural | 103.392 | 39.072 | 40.384 |
| uniform | 37.664 | 38.112 | 36.832 |
| zipf:1.2 | 38.208 | 37.408 | 37.024 |
| hot:8 | 38.784 | 37.120 | 37.344 |

At B ≥ 16, 10 of 200 traced tails meet 10%. Median 35.90%, maximum 61.97%.

[All opening markers and tail fractions](opening.csv) · [Dispatch cost by kind](selection.csv)
