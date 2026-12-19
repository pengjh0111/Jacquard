# Comparing MoE implementations

## Workloads and inputs

Measure BF16 softmax MoE with the checkpoint configuration when present.
Otherwise use the shapes and routing rules in Prompt 3 §16.1. Keep the
configuration source, dtype, logits precision and shared-expert treatment
with each result.

| Workload | Model | Hidden | Intermediate | Experts | Top k | Renormalize | Shared width |
|---|---|---:|---:|---:|---:|---|---:|
| W1 | Qwen3-30B-A3B | 2048 | 768 | 128 | 8 | yes | 0 |
| W2 | Qwen3-235B-A22B | 4096 | 1536 | 128 | 8 | yes | 0 |
| W3 | OLMoE-1B-7B | 2048 | 1024 | 64 | 8 | no | 0 |
| W4 | Mixtral-8x7B | 4096 | 14336 | 8 | 2 | yes | 0 |
| W5 | DeepSeek-V2-Lite | 2048 | 1408 | 64 | 6 | no | 2816 |

Use the powers of two from 1 through 1024 and the additional valid lengths
3, 24, 200 and 700. M5 processes the actual length. Historical engines that require
padding receive their first covering length and the same valid count. Generate canonical weights, input
and routes once per workload, length, distribution and seed. Keep the cache
outside Git. Each worker reads the same files and converts the weights to its
own layout before timing. Load only one workload at a time. Use fresh route
seeds for the final comparison after searching.

- For experts only, supply identical uniform, Zipf 1.2 and hot:8 pairs and
  probabilities. Jacquard calls `forward_routed`.
- For full layers, each method routes the common input using the same router
  weights. Include shared experts. Identify a separate sequential dense MLP
  when the backend lacks a shared-expert path.
- Real decode routes require an existing local checkpoint and a working
  framework. Limit collection to one hour and do not download models.

## Admission

Inventory interpreters, package versions, operator paths, CUDA and driver.
Each environment gets an isolated process. Check for an idle device with
`jqbench.env.require_idle` before starting and allow only one worker to run
on that GPU at a time. Use one GPU across all implementations. Record UUID,
clocks, temperature and power before and after each round. Leave clocks alone.

Use the installed framework version to identify eligible expert backends.
For Triton, look up device, dtype, expert count and the backend's definition
of N. Tune missing cases with that version's search space and store configs
under `bench/compare/configs`. Record bundled, tuned or default provenance.
Flag defaults as untuned and identify automatic tuning. Keep unavailable
methods and the exact cause in the inventory. Do not install packages,
edit installations or substitute a different implementation.

Before timing each method and workload, check uniform experts at 8 and 64
tokens against `reference.moe_experts` using the end-to-end tolerances.
Record actual errors, including errors caused by gate/up layout. For the
whole layer require valid router sets for at least 99.9% of tokens and
check output on the legal tokens against the selected routes. Exclude methods
that fail admission. These checks apply to comparisons under rule 14.
Isolated mechanism and calibration probes do no reference computation.

## Timing and reporting

Rotate independent layers using `jqbench.sol.layer_count`. Use the same layer
count across methods in a case. Capture two passes over those layers in one
CUDA graph on a dedicated stream after eager initialization. Warm up five
times. Measure 50 replays individually with CUDA events and divide by the
number of calls per graph. Report capture failures with the cause and the
same count of event-timed calls in a separate no-graph category. Rank graph
measurements together. Exclude trace instrumentation from latency.

Run methods in forward then reverse order (ABBA). Pool the samples and
report the median, p10 and p90 in microseconds per call. Flag a difference
above 3% between round medians and repeat the case once. Keep both attempts.
Compute speedup as baseline median divided by Jacquard median. Report the
fastest eligible baseline, the ratio to the traffic lower bound and geometric
means across valid lengths. Use active weight and compulsory I/O bytes in
the lower bound. Keep intermediates and router partial traffic separate.
Report manual schedules only where searched. Distinguish a schedule selected
for each distribution from one selected on natural inputs.

Keep invocation, clean commit, device state, measurement limitations and
configuration sources with the results. Probe timings and application trace
observations have different timing boundaries. Label each explicitly.
