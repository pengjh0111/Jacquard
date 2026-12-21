# Register and handler probes

The driver compiles each operation with its launch size, initial cap and region cap. An accepted handler still has to pass the assembled entry check. The [probe records](probes.json) and [production entries](resources.csv) come from the E2 builds. A dash indicates a missing resource report after an assembler rejection.

| Operation | Family | N | S | Threads | Initial | Cap | Registers | Stack | Spill stores | Spill loads | Codes | Legal |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| control | — | 8 | 1 | 256 | 256 | 256 | 90 | 0 | 0 | 0 | — | yes |
| combine | — | 8 | 1 | 256 | 256 | 256 | 90 | 0 | 0 | 0 | — | yes |
| feed | — | 8 | 1 | 256 | 256 | 256 | 90 | 0 | 0 | 0 | — | yes |
| chain | row | 8 | 1 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | share weight | 8 | 1 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | share activation | 8 | 1 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 16 | 1 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | share weight | 16 | 1 | 256 | 256 | 256 | 90 | 0 | 0 | 0 | — | yes |
| chain | share activation | 16 | 1 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 24 | 1 | 256 | 256 | 256 | 90 | 0 | 0 | 0 | — | yes |
| chain | share weight | 24 | 1 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | share activation | 24 | 1 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 32 | 1 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | share weight | 32 | 1 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | share activation | 32 | 1 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 40 | 1 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | share weight | 40 | 1 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | share activation | 40 | 1 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 48 | 1 | 256 | 256 | 256 | 93 | 0 | 0 | 0 | — | yes |
| chain | share weight | 48 | 1 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | share activation | 48 | 1 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 56 | 1 | 256 | 256 | 256 | 103 | 0 | 0 | 0 | — | yes |
| chain | share weight | 56 | 1 | 256 | 256 | 256 | 105 | 0 | 0 | 0 | — | yes |
| chain | share activation | 56 | 1 | 256 | 256 | 256 | 103 | 0 | 0 | 0 | — | yes |
| chain | row | 64 | 1 | 256 | 256 | 256 | 115 | 0 | 0 | 0 | — | yes |
| chain | share weight | 64 | 1 | 256 | 256 | 256 | 115 | 0 | 0 | 0 | — | yes |
| chain | share activation | 64 | 1 | 256 | 256 | 256 | 115 | 0 | 0 | 0 | — | yes |
| chain | row | 8 | 2 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 16 | 2 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 24 | 2 | 256 | 256 | 256 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 32 | 2 | 256 | 256 | 256 | 115 | 0 | 0 | 0 | — | yes |
| chain | row | 40 | 2 | 256 | 256 | 256 | 139 | 0 | 0 | 0 | — | yes |
| chain | row | 48 | 2 | 256 | 256 | 256 | 165 | 0 | 0 | 0 | — | yes |
| chain | row | 56 | 2 | 256 | 256 | 256 | 189 | 0 | 0 | 0 | — | yes |
| chain | row | 64 | 2 | 256 | 256 | 256 | 213 | 0 | 0 | 0 | — | yes |
| chain | token | 128 | 1 | 256 | 256 | 256 | 213 | 0 | 0 | 0 | — | yes |
| chain | token | 192 | 1 | 256 | 256 | 256 | 242 | 0 | 0 | 0 | — | yes |
| chain | token | 256 | 1 | 256 | 256 | 256 | 255 | 88 | 436 | 516 | — | no |
| control | — | 8 | 1 | 384 | 168 | 152 | 168 | 0 | 0 | 0 | — | yes |
| combine | — | 8 | 1 | 384 | 168 | 152 | 168 | 0 | 0 | 0 | — | yes |
| feed | — | 8 | 1 | 384 | 168 | 152 | 168 | 0 | 0 | 0 | — | yes |
| control | — | 8 | 1 | 384 | 168 | 168 | 90 | 0 | 0 | 0 | — | yes |
| combine | — | 8 | 1 | 384 | 168 | 168 | 90 | 0 | 0 | 0 | — | yes |
| feed | — | 8 | 1 | 384 | 168 | 168 | 90 | 0 | 0 | 0 | — | yes |
| chain | row | 8 | 1 | 384 | 168 | 168 | 92 | 0 | 0 | 0 | — | yes |
| control | — | 8 | 1 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| combine | — | 8 | 1 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| feed | — | 8 | 1 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | row | 8 | 1 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | row | 16 | 1 | 384 | 168 | 168 | 90 | 0 | 0 | 0 | — | yes |
| chain | row | 16 | 1 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | row | 24 | 1 | 384 | 168 | 168 | 90 | 0 | 0 | 0 | — | yes |
| chain | row | 24 | 1 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | row | 32 | 1 | 384 | 168 | 168 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 32 | 1 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | row | 40 | 1 | 384 | 168 | 168 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 40 | 1 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | row | 48 | 1 | 384 | 168 | 168 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 48 | 1 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | row | 56 | 1 | 384 | 168 | 168 | 103 | 0 | 0 | 0 | — | yes |
| chain | row | 56 | 1 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | row | 64 | 1 | 384 | 168 | 168 | 115 | 0 | 0 | 0 | — | yes |
| chain | row | 64 | 1 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | row | 8 | 2 | 384 | 168 | 168 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 8 | 2 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | row | 16 | 2 | 384 | 168 | 168 | 90 | 0 | 0 | 0 | — | yes |
| chain | row | 16 | 2 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | row | 24 | 2 | 384 | 168 | 168 | 91 | 0 | 0 | 0 | — | yes |
| chain | row | 24 | 2 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | row | 32 | 2 | 384 | 168 | 168 | 115 | 0 | 0 | 0 | — | yes |
| chain | row | 32 | 2 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | row | 40 | 2 | 384 | 168 | 168 | 139 | 0 | 0 | 0 | — | yes |
| chain | row | 40 | 2 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | row | 48 | 2 | 384 | 168 | 168 | 161 | 0 | 0 | 0 | — | yes |
| chain | row | 48 | 2 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | row | 56 | 2 | 384 | 168 | 168 | 161 | 0 | 0 | 0 | — | yes |
| chain | row | 56 | 2 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | row | 64 | 2 | 384 | 168 | 168 | 160 | 0 | 0 | 0 | — | yes |
| chain | row | 64 | 2 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | token | 128 | 1 | 384 | 168 | 168 | 160 | 0 | 0 | 0 | — | yes |
| chain | token | 128 | 1 | 384 | 168 | 176 | 168 | 0 | 0 | 0 | — | yes |
| chain | token | 192 | 1 | 384 | 168 | 168 | 168 | 144 | 1116 | 1372 | — | no |
| chain | token | 192 | 1 | 384 | 168 | 176 | 168 | 112 | 864 | 1060 | — | no |
| chain | token | 256 | 1 | 384 | 168 | 168 | 168 | 400 | 3164 | 3932 | — | no |
| chain | token | 256 | 1 | 384 | 168 | 176 | 168 | 368 | 2912 | 3620 | — | no |
| control | — | 8 | 1 | 512 | 128 | 128 | 90 | 0 | 0 | 0 | — | yes |
| combine | — | 8 | 1 | 512 | 128 | 128 | 90 | 0 | 0 | 0 | — | yes |
| feed | — | 8 | 1 | 512 | 128 | 128 | 90 | 0 | 0 | 0 | — | yes |
| chain | row | 8 | 1 | 512 | 128 | 128 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 16 | 1 | 512 | 128 | 128 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 24 | 1 | 512 | 128 | 128 | 90 | 0 | 0 | 0 | — | yes |
| chain | row | 32 | 1 | 512 | 128 | 128 | 90 | 0 | 0 | 0 | — | yes |
| chain | row | 40 | 1 | 512 | 128 | 128 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 48 | 1 | 512 | 128 | 128 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 56 | 1 | 512 | 128 | 128 | 105 | 0 | 0 | 0 | — | yes |
| chain | row | 64 | 1 | 512 | 128 | 128 | 115 | 0 | 0 | 0 | — | yes |
| chain | row | 8 | 2 | 512 | 128 | 128 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 16 | 2 | 512 | 128 | 128 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 24 | 2 | 512 | 128 | 128 | 92 | 0 | 0 | 0 | — | yes |
| chain | row | 32 | 2 | 512 | 128 | 128 | 115 | 0 | 0 | 0 | — | yes |
| chain | row | 40 | 2 | 512 | 128 | 128 | 125 | 0 | 0 | 0 | — | yes |
| chain | row | 48 | 2 | 512 | 128 | 128 | 125 | 0 | 0 | 0 | — | yes |
| chain | row | 56 | 2 | 512 | 128 | 128 | 126 | 0 | 0 | 0 | — | yes |
| chain | row | 64 | 2 | 512 | 128 | 128 | 128 | 80 | 372 | 696 | — | no |
| chain | token | 128 | 1 | 512 | 128 | 128 | 128 | 80 | 372 | 696 | — | no |
| chain | token | 192 | 1 | 512 | 128 | 128 | 128 | 312 | 2376 | 3324 | — | no |
| chain | token | 256 | 1 | 512 | 128 | 128 | — | — | — | — | C7602 | no |

## Default entries

| Workload | Source | Registers | Stack | Spills | Groups | Modes | Up K | Down K | Depth | Preissue | Route | Splits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| W1 | external | 246 | 0 | 0 / 0 | 2 | 1 | 128 | 128 | 2 | 2 | gemv | 1 |
| W1 | internal | 244 | 0 | 0 / 0 | 2 | 1 | 128 | 128 | 2 | 2 | mma | 8 |
| W2 | external | 246 | 0 | 0 / 0 | 2 | 1 | 64 | 64 | 4 | 2 | gemv | 1 |
| W2 | internal | 242 | 0 | 0 / 0 | 2 | 1 | 64 | 64 | 3 | 1 | mma | 8 |
| W3 | external | 246 | 0 | 0 / 0 | 2 | 1 | 128 | 128 | 2 | 2 | gemv | 1 |
| W3 | internal | 244 | 0 | 0 / 0 | 2 | 1 | 128 | 128 | 2 | 2 | mma | 8 |
| W4 | external | 246 | 0 | 0 / 0 | 2 | 1 | 64 | 64 | 4 | 2 | gemv | 1 |
| W4 | internal | 246 | 0 | 0 / 0 | 2 | 1 | 64 | 64 | 3 | 1 | gemv | 4 |
| W5 | external | 246 | 0 | 0 / 0 | 2 | 1 | 64 | 64 | 4 | 2 | gemv | 1 |
| W5 | internal | 242 | 0 | 0 / 0 | 2 | 1 | 64 | 64 | 4 | 2 | mma | 8 |
