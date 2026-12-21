## D2 · Frames and lookahead

Use 48 points per admitted layout. Compare paired medians with L0. The suffix gives the pending lease lookahead. L4 is the one-frame chooser result with three groups. L5 failed final assembly admission.

| layout | speedup | p50 gap µs | idle % | combine % |
| --- | --- | --- | --- | --- |
| L0-1 | 1.003 | 24.912 | 59.279 | 7.600 |
| L1-32 | 1.002 | 25.008 | 58.355 | 7.515 |
| L1-8 | 1.002 | 25.008 | 58.476 | 7.617 |
| L2-2 | 1.429 | 8.400 | 63.718 | 4.790 |
| L3-1 | 1.429 | 8.240 | 63.529 | 4.936 |
| L3-32 | 1.425 | 8.416 | 62.508 | 4.931 |
| L3-8 | 1.426 | 8.352 | 62.644 | 4.883 |
| L4-1 | 1.071 | 20.304 | 79.790 | 2.498 |
| L6-2 | 1.176 | 15.344 | 49.214 | 10.731 |
| L6-32 | 1.175 | 15.648 | 49.109 | 10.438 |

The per-point winner reaches 0.224× the E1 graph baseline and takes 5.534× the weight lower bound. The per-point minimum has selection bias. L6 uses PageK=64, two self-supplied frames and a uniform register cap. The L5 versus L2 tile contrast is unavailable.

![Speedup vs L0 (geometric mean)](summary.svg)
