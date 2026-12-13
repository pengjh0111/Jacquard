# M2 hardware measurements

## Deviations

| ID | Prompt sections | Difference and reason | Location | Decision |
|---|---|---|---|---|
| 1 | 11, 13 | The owner requested H800 only. The offline matrix retains all assembler targets. There is no RTX runtime driver, CLC wrapper, or device comparison with sm120a.yaml. | bench/probe/isa | M2.1 |
| 2 | 2 | The driver runs one process per device and grid. It holds files in memory to stamp each run before any output changes Git state. Repetitions share calibration and each case has its own samples. | bench/probe/driver.py | M2.2 |
| 3 | 2 | Online metric discovery and a direct Nsight Compute capture both returned ERR_NVGPUCTRPERM. Records preserve discovery failures. Timing runs use no profiler. | scripts/env_report.sh, bench/probe/driver.py | M2.2 |
| 4 | 1, 2 | Additional vector moves, a cache-global load and flag operations are grouped with the related primitives and semantic tests. The TMA test uses explicit 128-byte destination alignment after a misaligned-address failure at vector alignment. | lib/jq/l0, tests/lib | M2.1 |
