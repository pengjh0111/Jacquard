# E2. Changes in graph latency

Ratios above one favor the second setting. A0 uses the matched M4.6 run.

| Workload | Change | Points | Geometric ratio | Faster points |
|---|---|---:|---:|---:|
| W1 | A0 → A1 | 18 | 0.0890 | 0 |
| W1 | A1 → A2 | 18 | 1.0635 | 13 |
| W1 | A2 → A3 | 18 | 0.7608 | 12 |
| W1 | A3 → A4 | 18 | 0.9091 | 3 |
| W1 | F1 → A1 | 18 | 1.0380 | 9 |
| W1 | F4 → A4 | 18 | 0.9373 | 3 |
| W1 | no_strategy → A4 | 18 | 0.7972 | 13 |
| W1 | no_migration → A4 | 18 | 1.1378 | 15 |
| W1 | no_controller → A4 | 18 | 0.9939 | 9 |
| W5 | A0 → A1 | 18 | 0.1283 | 0 |
| W5 | A1 → A2 | 18 | 0.9012 | 4 |
| W5 | A2 → A3 | 18 | 0.8045 | 12 |
| W5 | A3 → A4 | 18 | 0.9968 | 13 |
| W5 | F1 → A1 | 18 | 0.9857 | 8 |
| W5 | F4 → A4 | 18 | 0.9323 | 6 |
| W5 | no_strategy → A4 | 18 | 0.7894 | 12 |
| W5 | no_migration → A4 | 18 | 1.1664 | 14 |
| W5 | no_controller → A4 | 18 | 0.9245 | 6 |

[Per-case latency, wait fractions, tail, moves and switches](ablation.csv). A3 also serves as the fixed-mode leave-one-out case.
