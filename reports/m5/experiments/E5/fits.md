# Calibration quality

Values and raw rows match the installed device profile.
The remaining groups use measured medians or interpolation between measured points.
Only unit and step estimate affine costs.

| Group | Raw rows |
|---|---:|
| control | 5 |
| dispatch | 5 |
| launch | 2 |
| lease | 1 |
| pool | 9 |
| prologue | 75 |
| reconf | 3 |
| reduce | 28 |
| retention | 126 |
| step | 24 |
| strategy | 8 |
| stream | 56 |
| sync | 3 |
| unit | 144 |

## Production chain fits

Each observation is the median chain time for one depth and activation setting.
Down-projection fits pool the settings sharing the same TMA key.

| Key | Points | Page ns | Fixed ns | R² |
|---|---:|---:|---:|---:|
| w13_16_1_permute_compute | 4 | 5708.80 | 0.00 | 0.9240 |
| w13_16_1_permute_stream | 4 | 5413.60 | 0.00 | 0.9412 |
| w13_16_1_stream_compute | 4 | 5459.00 | 0.00 | 0.9850 |
| w13_16_1_stream_stream | 4 | 5442.60 | 0.00 | 0.9821 |
| w13_16_2_outer_compute | 4 | 5732.00 | 0.00 | 0.9707 |
| w13_16_2_outer_stream | 4 | 5803.40 | 0.00 | 0.9421 |
| w13_32_1_permute_compute | 4 | 5881.20 | 0.00 | 0.9900 |
| w13_32_1_permute_stream | 4 | 5861.00 | 0.00 | 0.9789 |
| w13_32_1_stream_compute | 4 | 6925.20 | 0.00 | 0.9936 |
| w13_32_1_stream_stream | 4 | 6597.40 | 0.00 | 0.9960 |
| w13_8_1_permute_compute | 4 | 5688.80 | 0.00 | 0.9478 |
| w13_8_1_permute_stream | 4 | 5647.60 | 0.00 | 0.9349 |
| w13_8_1_resident_compute | 4 | 3091.40 | 0.00 | 0.9727 |
| w13_8_1_resident_stream | 4 | 3440.40 | 0.00 | 0.9301 |
| w13_8_1_stream_compute | 4 | 5467.40 | 0.00 | 0.9676 |
| w13_8_1_stream_stream | 4 | 5504.40 | 0.00 | 0.9430 |
| w13_8_2_outer_compute | 4 | 5681.40 | 0.00 | 0.9569 |
| w13_8_2_outer_stream | 4 | 5483.20 | 0.00 | 0.9642 |
| w2_16_1_tma_compute | 12 | 4973.47 | 0.00 | 0.9604 |
| w2_16_1_tma_stream | 12 | 4835.87 | 0.00 | 0.9676 |
| w2_32_1_tma_compute | 8 | 5311.70 | 800.00 | 0.9948 |
| w2_32_1_tma_stream | 8 | 4991.10 | 444.00 | 0.9964 |
| w2_8_1_tma_compute | 16 | 5496.40 | 0.00 | 0.9314 |
| w2_8_1_tma_stream | 16 | 5465.60 | 0.00 | 0.9329 |

0 of 24 unit fits fall below 0.9.

## Resident MMA step

The slope and intercept are medians of paired differences.
R² here compares the two median endpoints. Two depths cannot validate linearity.

| S | N | In flight | R² |
|---:|---:|---:|---:|
| 1 | 8 | 1 | 1.0000 |
| 1 | 16 | 1 | 0.9999 |
| 1 | 32 | 1 | 1.0000 |
| 1 | 64 | 1 | 1.0000 |
| 1 | 128 | 1 | 1.0000 |
| 1 | 256 | 1 | 1.0000 |
| 2 | 8 | 1 | 1.0000 |
| 2 | 16 | 1 | 0.9999 |
| 2 | 32 | 1 | 1.0000 |
| 2 | 64 | 1 | 1.0000 |
| 2 | 128 | 1 | 1.0000 |
| 2 | 256 | 1 | 1.0000 |
| 1 | 8 | 2 | 1.0000 |
| 1 | 16 | 2 | 1.0000 |
| 1 | 32 | 2 | 1.0000 |
| 1 | 64 | 2 | 1.0000 |
| 1 | 128 | 2 | 1.0000 |
| 1 | 256 | 2 | 1.0000 |
| 2 | 8 | 2 | 1.0000 |
| 2 | 16 | 2 | 1.0000 |
| 2 | 32 | 2 | 1.0000 |
| 2 | 64 | 2 | 1.0000 |
| 2 | 128 | 2 | 1.0000 |
| 2 | 256 | 2 | 1.0000 |
