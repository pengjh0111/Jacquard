# Jacquard measurements

Run from the repository root after installing Jacquard. Choose an idle GPU with
`JQ_BENCH_DEVICE` (default 0) or `--device`. Each command checks for competing processes
and samples utilization five times. The separate comparison harness requires output admission before timing.

```sh
PYTHONPATH=bench python -m jqbench.latency --spec specs/qwen3_30b_a3b.json \
  --routing natural --out build/latency.json
```

The specification supplies the default mode and buckets. Use `--mode external` with
`--routing uniform`, `zipf:S` or `hot:H`. Internal routing requires `--routing natural`.
Limit the measurement with `--buckets 1,64,256`. Repeat `--set KEY=VALUE` to override
policy scalars, for example `--set capabilities.inflight=2`.

Each replay visits every layer twice, in order. The JSON reports microseconds per call
over 50 timed replays following five warmups. The traffic bound divides compulsory bytes
by measured copy bandwidth. Intermediate traffic is listed separately.

Add `--trace` for diagnostic latency and a summary from a separate layer-zero eager
call after timing. Trace mode is marked in `config.trace`. Only uninstrumented builds
supply baseline timings. The trace reports per-SM work counts, waiting
cycles, migration and grant events, first occurrences and selection cost.
The tail compares latest and median worker finish over the traced span.
A trace overflow requires increasing capabilities.trace_records.

Use `--engine vllm` for external routing without shared experts. This reads the existing
vLLM installation and records its version or absence. Repeat `--routing` to combine
distributions in one file. No command installs vLLM.

## Isolated ablations

Create a grid such as the following in build/grid.json.

```json
{
  "spec": "specs/qwen3_30b_a3b.json",
  "buckets": [1, 16, 64],
  "routings": ["natural", "uniform"],
  "base": {"compile": {"controllers": 1}, "runtime": {"phi": 0}},
  "changes": {"runtime.ablation.migrate": [false]},
  "configs": {"fixed": {"runtime.ablation.mode": "compute"}}
}
```

In a clean checkout run the following command.

```sh
PYTHONPATH=bench python -m jqbench.ablate --grid build/grid.json --out build/ablation.jsonl
```

Each point uses ordinary graph latency, a separate item trace and a
diagnostic lease log. The report records invalid schedules. The grid
lists actual input lengths. The compiler uses one capability set across
them subject to its instruction budget. See [benchmarking](../docs/benchmarking.md)
for the comparison protocol and [calibration](../docs/calibration.md)
for instrumented pricing.
