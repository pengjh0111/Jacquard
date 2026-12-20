| Form | Splits | Jobs per CTA | First route | Last route | Logits visible | Max handler cycles |
|---|---:|---:|---:|---:|---:|---:|
| mma (default) | 1 | 12 | 2.976 | 55.360 | 57.056 | 81183 |
| gemv | 1 | 12 | 2.880 | 10.656 | 12.640 | 11200 |
| gemv | 8 | 12 | 2.944 | 10.848 | 12.480 | 1728 |
| mma | 8 | 12 | 2.976 | 12.896 | 14.272 | 11833 |
