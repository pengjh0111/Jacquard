# E5. Model validation

## Setup

The compiler estimates complete layer latency in ns. Compare its prediction against the uninstrumented default graph. For natural routes the compiler uses the internal opening and uniform demand. Per-worker predictions use no controller. The observed interval starts at the earliest bootstrap log mark and ends at the worker's last lease completion. Workers with zero predicted or elapsed work are excluded. [Signed worker errors](workers.csv) use predicted divided by measured minus one.

## Results

| Workload | Route | Layer median absolute error | Layer p90 | Worker median absolute error |
|---|---|---:|---:|---:|
| W1 | natural | 67.04% | 75.43% | 71.88% |
| W1 | uniform | 67.06% | 76.26% | 73.23% |
| W1 | zipf:1.2 | 78.98% | 83.45% | 65.52% |
| W1 | hot:8 | 87.07% | 92.69% | 61.09% |
| W2 | natural | 46.26% | 61.13% | 32.82% |
| W2 | uniform | 50.96% | 65.31% | 44.17% |
| W2 | zipf:1.2 | 61.06% | 72.48% | 44.54% |
| W2 | hot:8 | 82.95% | 90.96% | 42.16% |
| W3 | natural | 68.74% | 75.15% | 69.22% |
| W3 | uniform | 69.79% | 75.54% | 69.64% |
| W3 | zipf:1.2 | 77.00% | 82.38% | 69.67% |
| W3 | hot:8 | 84.32% | 91.31% | 68.99% |
| W4 | natural | 37.98% | 46.07% | 38.51% |
| W4 | uniform | 44.33% | 52.92% | 42.51% |
| W4 | zipf:1.2 | 35.83% | 48.53% | 41.79% |
| W4 | hot:8 | 44.21% | 52.94% | 42.30% |
| W5 | natural | 65.09% | 77.59% | 50.86% |
| W5 | uniform | 67.89% | 78.21% | 52.60% |
| W5 | zipf:1.2 | 73.94% | 82.34% | 53.89% |
| W5 | hot:8 | 83.88% | 89.01% | 48.61% |

| Phase | Family | Median p10 | Median p50 | Median p90 |
|---|---|---:|---:|---:|
| w13 | row | -17.22% | -15.02% | -12.29% |
| w13 | token | -47.48% | -8.50% | 31.41% |
| w2 | row | 9.11% | 22.90% | 34.68% |
| w2 | token | -10.16% | 11.82% | 30.21% |

![Prediction errors](summary.svg)

## Observations

[Per-case predictions](prediction.csv) retain all modeled terms. Service errors are signed percentiles of (fixed plus page price) divided by observed chain duration minus one. [Service breakdown](../E3/service.csv) separates phases and variants. The service estimate omits extra local scheduling intervals. The timed chain includes its tail. Worker estimates include neither log writes nor sampled contention. Comparing opening, chain and last-wave residuals separately is necessary before changing isolated prices. [Calibration protocol](../../../../docs/calibration.md) and [fit quality](fits.md).
