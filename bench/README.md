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
