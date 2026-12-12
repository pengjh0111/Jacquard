# Jacquard measurements

Run from the repository root after installing Jacquard. Choose an idle GPU with
`JQ_BENCH_DEVICE` (default 0) or `--device`. Each command checks for competing processes
and samples utilization five times. No command checks numerical results.

```sh
PYTHONPATH=bench python -m jqbench.latency --spec specs/qwen3_30b_a3b.json \
  --routing natural --out build/latency.json
```

The specification supplies the default mode and buckets. Use `--mode external` with
`--routing uniform`, `zipf:S` or `hot:H`. Internal routing requires `--routing natural`.
Limit the measurement with `--buckets 1,64,256`. Repeat `--set KEY=VALUE` to override
policy scalars, for example `--set tokens.chain_max=64`.

Each replay visits every layer twice, in order. The JSON reports microseconds per call
over 50 timed replays following five warmups. The traffic bound divides compulsory bytes
by measured copy bandwidth. Intermediate traffic is listed separately.

Add `--trace` for diagnostic latency and a summary from a separate layer-zero eager
call after timing. Trace mode is marked in `config.trace`. Only uninstrumented builds
supply baseline timings. Phase spans may overlap. The plan uses its controller interval.
Wait fractions divide summed wait cycles by total cycles of the role. Compute busy time
is the union of compute warp intervals on each SM, including in-task waits. Imbalance
divides the maximum by the mean across the grid. The tail compares the latest compute
finish to the median finish on active SMs.

Use `--engine vllm` for external routing without shared experts. This reads the existing
vLLM installation and records its version or absence. Repeat `--routing` to combine
distributions in one file. No command installs vLLM.

```sh
PYTHONPATH=bench python -m jqbench.sweep \
  --grid reports/m1.5/experiments/e4_configs/grid.json --out build/sweep.json
```

A grid supplies `spec` (path), `mode`, `routings`, `buckets` and a `configs` object
mapping names to policy overrides. The command accepts the same `--device` option.
Each case contributes equally to the geometric mean of median latency divided by
the fastest median for that case. The smallest mean minus one is the oracle gap.
