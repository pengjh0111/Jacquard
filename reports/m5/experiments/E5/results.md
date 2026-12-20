# E5. Forecast error

Signed error is prediction divided by observation minus one. Natural uses the internal opening and the uniform demand estimate.

| Route | Median absolute layer error | Median worker error | Median tail without controller in µs | With controller in µs | Median w13 error | Median w2 error |
|---|---:|---:|---:|---:|---:|---:|
| natural | 43.09% | 40.48% | 8850.35 | 3622.14 | 28.33% | 4.56% |
| uniform | 45.78% | 51.96% | 9740.05 | 3751.23 | 30.85% | 11.73% |
| zipf:1.2 | 49.79% | 26.35% | 6966.46 | 5473.47 | 23.11% | 2.40% |
| hot:8 | 75.14% | 32.80% | 8689.54 | 5339.71 | 23.51% | 6.92% |

[All predictions](prediction.csv). Worker summaries omit workers with zero initial price or duration. Raw logs preserve each worker's pair. The two projection rows compare page and fixed prices to a logged chain. Selection errors per item kind appear in [E3](../E3/selection.csv).
