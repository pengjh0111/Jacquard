## D9 · Internal router

Each point uses the production nine-column buffer. Substeps come from a separate timing launch. Reduction includes partial loads, conversion and the partial maximum. Top-k includes normalization, list writes and publication.

| layer | B | logits winner | µs | counts winner | µs | reduce µs | top-k µs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| W1 | 1 | gemv4 | 6.016 | gemv4 | 12.640 | 0.416 | 6.176 |
| W1 | 4 | gemv2 | 6.304 | gemv2 | 12.960 | 0.288 | 6.256 |
| W1 | 16 | gemv1 | 7.296 | gemv1 | 14.464 | 0.352 | 6.240 |
| W1 | 64 | mma8 | 11.456 | mma8 | 19.296 | 0.448 | 5.712 |
| W1 | 256 | mma8 | 17.184 | mma8 | 25.792 | 0.512 | 6.224 |
| W1 | 1024 | mma8 | 51.008 | mma8 | 61.888 | 0.704 | 7.232 |
| W2 | 1 | gemv4 | 8.032 | gemv4 | 14.656 | 0.320 | 5.984 |
| W2 | 4 | gemv2 | 8.384 | gemv2 | 14.784 | 0.288 | 6.080 |
| W2 | 16 | gemv1 | 10.528 | gemv1 | 17.760 | 0.304 | 6.320 |
| W2 | 64 | mma8 | 19.200 | mma8 | 26.688 | 0.448 | 5.856 |
| W2 | 256 | mma8 | 29.248 | mma8 | 37.824 | 0.480 | 6.688 |
| W2 | 1024 | mma8 | 95.328 | mma8 | 108.000 | 0.704 | 7.520 |
| W5 | 1 | gemv4 | 12.160 | gemv4 | 18.784 | 0.768 | 4.960 |
| W5 | 4 | gemv4 | 12.288 | gemv4 | 18.752 | 0.736 | 4.832 |
| W5 | 16 | gemv1 | 12.864 | gemv1 | 19.328 | 0.528 | 5.104 |
| W5 | 64 | gemv1 | 16.320 | gemv1 | 22.688 | 0.464 | 4.992 |
| W5 | 256 | mma8 | 18.496 | mma8 | 25.888 | 0.960 | 5.184 |
| W5 | 1024 | mma8 | 37.600 | mma8 | 46.368 | 1.152 | 6.624 |

The verifier caps splits at eight. Each winner minimizes one observed milestone across eight legal combinations. The body and wait medians are local and overlapping. They cannot be added to reconstruct the earliest grid timestamp.

![Best counts-ready time (µs)](summary.svg)
