# Controlled packing comparison

Only the permute entries are changed to streaming. Width, S, mode, prices, controller count and lease targets stay unchanged. Each pair uses the same graph protocol. Samples from the two forward and reverse rounds are pooled.

| Route | B | Default µs | Without packing µs | Ratio | Median packed experts |
|---|---:|---:|---:|---:|---:|
| natural | 64 | 8068.86 | 7453.18 | 1.083 | 5.0 |
| natural | 1024 | 273582.34 | 25171.43 | 10.869 | 128.0 |
| zipf:1.2 | 64 | 10608.15 | 9703.98 | 1.093 | 14.0 |
| zipf:1.2 | 1024 | 192342.79 | 26202.92 | 7.341 | 115.0 |
