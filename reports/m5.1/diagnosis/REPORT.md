# Jacquard M5.1 diagnosis

December 21, 2026 · BF16 · single H800 per experiment · reference `835eef4`

## Summary

**A second frame helped. A longer pending scan alone did very little.** The mixed layout reached a geometric mean speedup of 1.429× against its paired default. The two-frame token-major configuration ran without spills at 1.176×. The fastest observed configuration at each of the 48 core points reached 0.224× the best E1 graph throughput and took 5.534× the weight-streaming lower bound. Those minima are optimistic. They are observations across alternatives, with no change to the selected schedule.

Three costs deserve separate treatment in Prompt 6. The small-batch opening spends about 23 µs on the direct issue path even when it succeeds. At large batches, packing and the tail of the previous fragment become substantial. At exit, the final CTA spends about 37 µs inside reset. The controller had usually detected completion much earlier.

## Hypotheses

Times are in µs unless labeled otherwise. A prediction with distinct claims has a separate verdict for each. [Numerical audit](audit.md) gives the aggregation and rejection counts.

| ID | Judgment | Prediction compared with observation | Evidence |
| --- | --- | --- | --- |
| H1 | Supported in part | Two frames reduced the median of pointwise gaps from 24.912 to 8.400 for mixed and 15.344 for L6. Substantial exposed work remained beyond the first page. | [D1](D1/summary.md), [D2](D2/ablation.csv) |
| H2 | Insufficient as an explanation | At B=1 the default mean control interval was 26.225. Successful control calls averaged 14.607 per boundary. Complete, issue CAS and notify together accounted for 2.332. Feed pickup overlapped other work. | [D1](D1/distribution.csv) |
| H3 | Arrival slope supported, large release gain rejected | Serial arrivals rose from 1.120 to 58.432 for 1 to 64 tokens. Early finish reduced mean B=1024 down-phase idle from 70.9% to 44.7%, with only 1.069× phase and 1.038× layer speedup. | [D3](D3/summary.md) |
| H4 | Rejected on the tested grid | L1 horizons 8 and 32 each gave 1.002× paired speedup. At B=1024 the two normalized ratios against L0 were 1.012 and 1.010. | [D2](D2/contrasts.csv) |
| H5 | Supported with a scaling qualification | First build rose from 6.016 at W=4 to 12.448 at 131 and 25.872 at 264. The two worker loops took 63.5% at 131. The final step grows faster than one straight line. | [D4](D4/bootstrap.csv) |
| H6 | Two explanations rejected at small B, cold attribution uncertain | W1 B=1 had 262/262 successful direct launches. Local packing took 0.160 and launch through page submission took 23.680. The first control came later. | [D4](D4/intervals.csv) |
| H7 | Uncertain | Repeating W1 internal bootstrap at B=1 saved 9.856. Reducing text from 1,213,824 to 647,936 bytes changed first bootstrap from 24.320 to 25.184. The smaller menu did not reproduce the repeat gain. | [D5](D5/compare.csv) |
| H8 | Waiting observed, broad critical-path gain unsupported | W1 natural B=1 median worker gap was 50.656. Median B=1 K-span replay gain was 0 for default and 0.352 for mixed. Full prefetch gave 1.002× overall. | [D6](D6/dependency.csv), [replay](D6/replay/validation.csv) |
| H9 | Depth and activation both matter | At 132 SMs the ordinary dense MMA path rose from 16.495 to 22.234 B/ns/SM at D=2 to 3. Removing activation transfer at D=2 gave 20.302. A taller box gave 19.435. | [D7](D7/source.csv) |
| H10 | Supported up to the storage limit | One SM rose from 26.881 to 52.873 B/ns at D=2 to 4. This still falls well short of 95% of the matched 162.822 cold rate. | [D7](D7/summary.md) |
| H11 | Candidate cost supported, extra-round exit explanation rejected | The median candidate interval was 11.552 per 13.184 round. Detection took 8.176 after the final notification. The final reset took 36.960 of a 45.328 exit lag. | [D8](D8/rounds.csv), [exit](D8/exit.csv) |
| H12 | Form dependence supported, split bottleneck rejected | W1 logits winners changed from GEMV/4 at B=1 (6.016) to MMA/8 at 1024 (51.008). The latter reduction took 0.704 after logits publication. | [D9](D9/router.csv) |
| H13 | Repeated bytes confirmed, speed prediction rejected | At B=1024 the 128-token pair used 55.6% of W4 weight bytes and ran at 0.537×. W2 used 69.8% at 0.741×. | [D11](D11/tiles.csv) |

## Protocol and reproduction

Run the following in this directory. The first command rebuilds all eleven summaries, figures, CSV tables, D6 replay and the numerical audit from the archived samples. The second runs one experiment independently. Python 3.10 and NumPy suffice for offline analysis. The optional mapping check uses the installed Jacquard package and Torch.

```bash
./run.sh
./D6/run.sh
python D6/replay/model.py --mapping
```

Each D directory has the same executable entry point. Large event tables expand beside the scripts by default. Set `JQ_CSV` to an external directory to keep expanded files elsewhere. D1 concatenates the numbered XZ chunks before decompression. The archived clock differences preserve nanoseconds. [Acquisition instructions](ACQUISITION.md) describe the separate H800 run, the event fields, source revisions and [experimental patches](patches/README.md).

* The core grid is W1 and W5, B=1, 4, 16, 64, 256, 1024, with natural, uniform, zipf:1.2 and hot:8. Natural uses the internal router. D6 adds W2–W4 at 1, 16 and 64 with natural and uniform. The default and mixed captures have independent plan, trace, production timestamp and timing calls.
* Seed 919 and the E2 dataset and layer traversal are shared across controls. CUDA graphs contain two passes through the independent layers. Each ABBA arm has five warmups and 50 timed replays. A drift above 3% triggered one repeat. Trials retain both attempts, the four arm medians and pooled p10, median and p90. Speedup is control median divided by case median. We use geometric means for ratios. D9 ranks production milestones from nine post-warmup timestamp reads, separately from the diagnostic body and barriers.
* [Environment](env.txt) and JSONL stamps record the device, driver, clocks and software. GPU 1 ran D2, matching E1's device. GPU 0 ran D3, D7, D9 and D11. GPU 2 ran D1, D4, D5, D6, D8 and D10. The audit checks the physical UUID for each acquisition family. Comparisons of absolute times stay within experiments. No clock settings were changed.
* Logical weight bytes are rows × PageK × two bytes × pages. They count repeats. The HBM floor and best graph implementation per point come from [the E1 extract](D2/reference.csv). The baseline is an earlier same-device observation, with possible session drift. Only the layout controls were paired in this run.

## Experiments

### D1 · Exposed fragment switches

[Distributions](D1/distribution.csv) · [per-point boundaries](D1/boundaries.csv) · [graph and operation measurements](D1/summary.md)

The default set contains W1, W4 and W5. Mixed uses W1 and W5 with auto, compute and stream. Each has B=1, 64 and 1024 with natural and uniform. The unit is one adjacent pair ordered by first MMA on the same worker. The interval starts at the previous final MMA and ends at the next first MMA. We clamp intermediate marks to this interval, retain an explicit full-to-MMA residual and count overlap as zero. The analysis checks exact reconciliation on every edge.

| B | Default median | Mixed auto median | Mixed overlap | Successor published before final MMA |
| --- | --- | --- | --- | --- |
| 1 | 29.920 | 12.640 | 16.0% | 17.4% |
| 64 | 24.480 | 6.400 | 27.7% | 33.2% |
| 1024 | 17.888 | 8.896 | 35.2% | 48.1% |

At B=1024, mixed auto hid 59.8% of selection, 48.9% of issue and 50.8% of prime before the predecessor's final MMA. The equivalent share for the first full wait was 34.7%. Overlap cannot remove the predecessor's own tail. At B=1, warp-granularity stream mode increased mean control and chain pickup to 9.655 and 1.087 from compute mode's 8.684 and 1.014. The first default boundary took 29.216 at B=1 versus 45.840 for later boundaries. At B=1024 those medians were 18.928 and 17.856. A single cold penalty does not fit both. See [covered service](D1/step_overlap.csv) and [the audit](audit.md).

At B=1 the three largest named steps of the successful default path were selection (4.159 mean, including 3.237 for decode and the last successful readiness test), priming the page transfers (1.971) and expansion (1.097 for location, window and descriptor bookkeeping). The mean gap also includes failed attempts, executor availability and time between control calls. Feed pickup averaged 3.693 and chain pickup 1.142. Their intervals overlap. At B=1024 the preceding tail took 76.835% of pooled time. Its combine queue-to-finish interval averaged 43.307 per edge. Pooled shares are sensitive to long tails.

[Operation probes](D1/global_ops.csv) use dependent loads and CAS, repeated reductions and fences, with idle or streaming SMs. An unloaded 64-bit acquire plus CAS costs about 0.759, consistent in scale with measured complete and issue. Adding the saturated probe latencies would vastly overpredict those steps. The reduction alone measures issue throughput. The ordered pair is the better notification proxy.

### D2 · Capacity, scan horizon and tile

[All 480 comparisons](D2/ablation.csv) · [resources](D2/resources.csv) · [48 winners versus baseline and floor](D2/best.csv)

| Contrast | Geometric ratio | Interpretation |
| --- | --- | --- |
| L2 against L4 | 1.334× | Both have three groups. The chooser also changes window or PageK, so the frame-only effect is unresolved. |
| L6 lookahead 2 against paired default | 1.176× | Two self-supplied token frames ran with 242–248 registers and 141,312–180,224 bytes dynamic SMEM. |
| L3 horizons 1, 8, 32 against L2 | 1.000×, 0.998×, 0.997× | Ratios of paired results. No consistent horizon gain. |

L5 failed at cap 168. W1 internal spilled 484 store and 1,204 load bytes. The four assembler logs in D2 cover both workloads and route sources. W5 internal L6 initially spilled 12 bytes each way. Removing the unused row-16 visitor allowed the requested token path. The L6 versus L2 comparison changes group count, feed, K and tile. It cannot isolate tile width.

### D3 · Combine

[Item regressions](D3/model.csv) · [arrival and sum probes](D3/micro.csv) · [release controls](D3/release.csv)

All 48 core points ran on the default and L6 layouts. P3 passed bitwise comparison at all 48. At 64 tokens the four arrival medians were 58.432 serial, 1.504 parallel, 0.768 per tile and 61.088 serial with one full-row counter per token. The isolated sums took 121.984 for a 64-column panel and 1,867.296 for the whole hidden row. These sum trials cover different amounts of output. The synthetic block counter changes the granularity of completion.

The isolated serial slope from the endpoints is 0.910 per token-panel. The observed default item slope at B=1024 was 4.138 per token with intercept −39.155 and R²=0.476. Sum frequency, token count, panel count and contention vary together. Use the fitted range only. The negative intercept has no physical interpretation. The B=1 slope is unidentified. Early frame release helped executor availability much more than layer latency.

### D4 · Opening

[Bootstrap grid](D4/bootstrap.csv) · [worker clocks](D4/opening_cta.csv) · [readiness checks](D4/readiness.csv) · [expert pack clocks](D4/packed.csv) · [packing probe](D4/pack.csv)

The isolated probe varies W independently of CTA count, with E=8, 64 and 128, two count distributions and two calls per launch. At W=131 first-build medians varied only from 12.448 to 12.512 across E. At W=264 the two loops consumed 81.6%. The call reuses data as well as code.

| W1 B | Bootstrap | Pack | Launch to first test | Test to successful CAS | CAS to submitted page | Counts to page |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 24.416 | 0.160 | 8.032 | 8.128 | 7.712 | 48.704 |
| 64 | 23.872 | 5.440 | 6.368 | 7.872 | 8.192 | 51.936 |
| 1024 | 23.456 | 76.128 | 7.040 | 7.936 | 8.096 | 122.816 |

These are per-CTA medians across both route sources. They need not add. At B=1 the first control occurred 29.424 after launch, later than the first page. At B=1024 increased packing explains the increase in counts-to-page. Publishing a contiguous 64-row range together reduced the probe from 64.960 to 27.200. Real CTAs may cross expert boundaries. W5 issues static work first. Its B=1024 routed page arrived at a median 791.440 after counts, including the static queue. The first test in W5 can be for a static lease.

### D5 · Code footprint and repeat behavior

[Static attribution](D5/sizes.csv) · [IMAD probe](D5/icache.csv) · [menu comparison](D5/compare.csv)

We measured production cubins for both routing sources on W1–W5. At W1 internal B=1, shrinking the menu changed counts-to-page from 48.608 to 47.616, switch median from 30.176 to 30.336 and controller round from 15.136 to 15.232. The six P5 graph pairs yielded 1.011×. The W=128 isolated controller entry occupied 150,272 bytes and took 27.296 per round. The W=131 production decision took 13.376 in this W1 case. Synthetic progress and transfer work differ.

The idle first-minus-repeat medians were 8, 2, 0.5 and 219 ns/KiB for 4, 16, 64 and 256 KiB. At 256 KiB under stream load the paired p10 to p90 spanned −245.453 to +35.507 µs. Even the sign is unstable. Neither cache coldness nor a production instruction-fetch fraction can be identified from these clocks. The probe verifies actual function lengths in [linear.txt](D5/linear.txt).

### D6 · Phase coupling

[Per-point dependency distributions](D6/dependency.csv) · [expert completion](D6/experts.csv) · [worker gaps](D6/idle.csv) · [validation](D6/replay/validation.csv) · [prefetch](D6/prefetch.csv)

For hidden column c, GraphLayout's groups of eight place gate at 16 floor(c/8) + c mod 8 and up eight rows later. The token epilogue writes one hidden column per pair. An N=128 up tile therefore writes 64 adjacent hidden columns. The packer test checked all 128 pairs across two tiles. Each down page interval is converted to a half-open span of hidden columns and intersected with every producing row tile for the same expert and token block. All contributing split parts must finish. A retired producer can lag the actual h counter, so the raw completion difference is signed. The publication estimate uses the grouped lease maximum.

For W1 natural B=1 the worker gap p10/median/p90 was 6.880/50.656/100.544. This gap includes scheduling and is not entirely dependency stall. [Replay](D6/summary.md) evaluates the bipartite graph with measured fragment durations, median frame turnover by phase and lease change, and actual per-worker start offsets. Cyclic distribution of sorted up leases changed median B=1 finish by −9.232 for default and −7.136 for mixed, where a negative gain is later. Combining striping and K-span release gave −2.192 and −3.872. At B=64 mixed striping gained 22.208 while default lost 1.280. These estimates do not establish an implementation speedup.

The measured denominator is the last timed fragment finish relative to entry. Median absolute errors were 1.995% across 66 default points and 6.614% across 66 mixed points. Four points exceeded the analyst-selected 15% error screen. Mixed W1 hot:8 B=256 and zipf:1.2 B=64 were underpredicted by 17.0% and 19.9%, default W1 zipf:1.2 B=256 by 16.8%, and mixed W4 natural B=1 was overpredicted by 25.8%. A median transition omits long-tail stalls. Two independent frame slots omit shared executor contention and sometimes overcharge consecutive work. We excluded those points from all reported counterfactual medians. We cannot distinguish the causes of individual residuals from the replay alone.

At B=1, 4 and 16 the paired speedups for zero, two and all down pages were 1.006×, 1.002× and 1.002×. Corresponding independent phase-trace ratios were 0.996×, 1.014× and 1.001×. Prefetch alone gave no consistent gain.

### D7 · Page traffic and concurrency

[Full source grid](D7/source.csv) · [depth controls](D7/depth.csv) · [concurrency](D7/concurrency.csv)

| Active SMs | Fastest pure B/ns/SM | Ordinary dense MMA at D=2 | D=3 | D=4 | First dense configuration at 95% |
| --- | --- | --- | --- | --- | --- |
| 1 | 162.822 | 26.881 | 47.097 | 52.873 | Unreached |
| 8 | 131.863 | 24.707 | 45.990 | 52.852 | Unreached |
| 33 | 75.242 | 21.268 | 37.374 | 49.555 | Unreached |
| 66 | 42.764 | 17.634 | 32.070 | 40.592 | D=4, contiguous 32 KiB |
| 132 | 23.068 | 16.495 | 22.234 | 22.337 | D=3, ordinary 2D |

The full-grid D=2 result was below the earlier E0 fraction. Here one 32 KiB bulk copy delivered 17.958, four 8 KiB copies 13.594 and a 128-row box 19.435 with activation and MMA. At D=4 all four paths delivered 22.337–22.626. Increased depth largely closed the gap. The D=2 to 3 jump is consistent with losing one refill opportunity to outstanding MMA. There is no hardware count of concurrent requests. Activation and depth interact, so their deltas cannot be added.

P4 graph ratios at D=3 were 0.999× on W1 and 1.015× on W3. External-only D=4 ratios were 1.009× and 1.007×. Whole-layer results give little evidence that the isolated improvement transfers at these points.

### D8 · Controller and exit

[Per-point mean rounds](D8/summary.md) · [final CTA](D8/exit.csv) · [transfers](D8/moves.csv) · [estimated net advancement](D8/benefit.csv)

Across 2,431 completed rounds on W1 and W5, B=1, 64 and 1024, natural and zipf:1.2, median sampling, candidate work, remaining decision, successful inbox publication and sleep took 0.768, 11.552, 0.800, 0 and 0.640. Most rounds had no successful mail. The production worker count was 131. Isolated medians at W=4, 16, 64, 128 and 256 were 15.152, 21.024, 24.576, 27.296 and 30.224.

Final notification to controller detection spanned 4.800–13.395 at p10–p90. The median worker reached the pre-reset marker after 2.720. A worker was last in four launches and the controller in eight. The final reset interval spanned 36.406–37.686 and includes CTA barriers, the departure atomic, generation and clear work. Only 0.064 separated its end and the last exit stamp.

For each of 901 transfers, we estimated source availability from the latest lower-key lease actually run on the source, transfer time and hidden readiness. The destination issue includes subsequent moves. The estimated signed gain was −135.040/+549.952/+2,881.856 at p10/median/p90. Using the controller's entire-queue finish forecast instead gave −1,509.235/+63.492/+818.418. Later arrivals at the source, missing scheduling overhead and overlapping saved intervals make the difference substantial. The sign of a causal layer benefit remains uncertain.

### D9 · Router

[All requests and verifier rejections](D9/router.csv) · [winners by milestone](D9/summary.md)

| Workload | Fastest counts at B=1, 4, 16, 64, 256, 1024 | Counts at 1024 |
| --- | --- | --- |
| W1 | GEMV/4, GEMV/2, GEMV/1, MMA/8, MMA/8, MMA/8 | 61.888 |
| W2 | GEMV/4, GEMV/2, GEMV/1, MMA/8, MMA/8, MMA/8 | 108.000 |
| W5 | GEMV/4, GEMV/4, GEMV/1, GEMV/1, MMA/8, MMA/8 | 46.368 |

W1 at B=1 reached logits in 6.016 with GEMV/4 against 12.032 with MMA/8. At B=1024 the diagnostic MMA/8 body took 51.616, reduction 0.704 and top-k plus append 7.232. The body dominated. The verifier refused all 36 split-16 requests. Close winners in the table should be treated as ties within measurement noise.

### D10 · Grain with and without overlap

[480 trials](D10/sweep.csv) · [joint grid](D10/grain.csv) · [point winners](D10/best.csv)

W1 and W5, uniform and zipf:1.2, B=1, 16, 256 and 1024 used all five minima and all three maximum part counts. The largest aggregate paired ratio was at (minimum 7, parts 2) for L0, 0.985×, and (4, 2) for L6, 1.053×, each against its own default. The winner among noisy repetitions of the existing setting can differ from 1. Pooling across part counts, minimum 14 reduced median tail from 38.5% to 22.3% versus minimum 1 on L0 and from 28.2% to 24.0% on L6. It also reduced relative speed from 0.950 to 0.853 and from 1.034 to 0.815. Overlap did not make the finest grain generally preferable.

### D11 · Large expert batches

[Tile trials](D11/tiles.csv) · [repeated reads](D11/reuse.csv) · [per-page service](D11/summary.md)

W2 and W4 used natural and uniform. W1 used hot:8. Each ran B=256, 512 and 1024. For W4 at 1024 the 128-token pair reduced weight bytes by 44.4% but increased the measured chain time per actual page from 796 to 1,869 ns. One shared page contains 64 weight rows at K=64. Default token-major pages have 128 rows with schedule-selected K. See the byte column for comparisons across shapes. Four sequential 1 MiB traversals at full occupancy delivered 18.618, 23.306, 23.719 and 31.001 B/ns/SM. The speedup on repeat is compatible with reuse. It does not identify the fraction served by L2. Wider coverage alone is a poor reason to select this handler.

## Inputs to Prompt 6

Use these observations as conditional service measurements. Pooling unrelated launch conditions can conceal both dependency waits and concurrency effects.

| Quantity | Units | Observation | Scope and evidence |
| --- | --- | --- | --- |
| Exposed tail / control / pickup / first full | µs | 5.488 / 15.024 / 1.184 / 1.216 default, 2.784 / 5.840 / 1.120 / 0.672 mixed | B=1 marginal medians. Quantiles do not add. [D1](D1/distribution.csv) |
| Serial arrival / production slope | µs | 0.910 per token-panel isolated, 1.894 to 4.138 per token in default production | B=4–1024. Condition on actual sums and token range. [D3](D3/model.csv) |
| One frame / two frames / atomic rival | ns per 32 KiB weight page | 1,986.5 / 1,424.875 / 1,708 at 132 SMs, 1,219 / 773.375 / 1,246 at one SM | D=2, dense activation, normal 2D source. Per-chain two-frame local medians were 2,762.5 and 1,546.5. Aggregate throughput can improve while individual service slows. [D7](D7/concurrency.csv) |
| Acquire32 / CAS64 / relaxed reduction / GPU fence | ns per operation | 201.5 / 557.75 / 75.5 / 397.5 idle, 2,817.75 / 12,120.125 / 75.25 / 8,659.75 under stream | Fence followed by reduction took 413 and 8,589.125. These are synthetic bounds on interpretation, with no claim that either load matches the worker loop. [D1](D1/global_ops.csv) |
| First versus second instruction pass | ns/KiB | Idle 8, 2, 0.5, 219. Loaded 8, 0, 0, −488.25 | 4, 16, 64 and 256 KiB. The loaded 256 KiB sign is unstable. No single miss penalty is justified. [D5](D5/icache.csv) |

## Decisions and deviations

* **Measurement isolation.** The main code changes are guarded timing marks and probes. The six behavioral patches live as files under [patches](patches/README.md). The active prompt confines documentation to this directory, so this report records decisions without editing the general design documentation. All six patches passed individual application checks against 835eef4. P1 transports a bounded horizon through an unused non-debug word. P2 and P6 are isolated import changes. The compiler used for each experiment is specified by configuration in the patch guide.
* **Time origins and overhead.** Use the comparison of single-layer graph medians in [overhead.csv](D1/overhead.csv) and the p10–p90 range in [audit.md](audit.md). Median deltas were −2.176 µs for production timestamps, +20.560 for trace, +129.008 for logs, +41.488 for ordinary timing, +55.992 for the two-lane publication observation and +75.392 for repeated bootstrap. Negative deltas are compatible with noise. No per-interval overhead has been subtracted. Timing and plan observations use independent launches. Worker stop is proxied by entering reset and includes local drain. CTA clocks mark software instructions around operations, with 32 ns probe clock granularity.
* **Publication coverage.** Initial timing used warp leaders and missed some second direct publications. A timing-only scratch header in `instrument.py` uses the inactive second warp's record buffer between the two CTA barriers for that publishing lane. D1 uses fresh complete observations for all 36 mixed cases. All 396,790 boundary rows, including the D5 controls, have publication clocks. The original independent mixed captures supply D6 services and avoid dependence on these publication clocks.
* **Unmeasurable hardware attribution.** Nsight Compute returned `ERR_NVGPUCTRPERM` in [env.txt](env.txt). Static line tables, repeated arithmetic, private-buffer reads and elapsed page times replace unavailable instruction-cache, L2 and DRAM counters. They do not identify miss fractions, dynamic instruction mix or the exact number of outstanding transfers. Folded or unspecified template ownership is left unresolved. The original straight-line compiler unroll was too short for 256 KiB. The reported run uses four dependent instructions per iteration and verifies all four lengths.
* **Unavailable configurations.** All four L5 production menus spilled. L6 was the feasible two-frame token contrast. D7 allowed D=1 for pure flow only. The MMA pipe needs a slot beyond its outstanding group. K=128 dense D=5 and 6 exceed the SMEM limit. Pure weight streaming explored those depths. The two internal P4 D=4 builds failed the static storage check, excluding six points. External D=4 remained measurable. D9 rejected split 16 at 36 points. No rejected configuration contributes a latency.
* **Uncertainty.** D1 uses pooled edges and D2 uses medians of pointwise medians. D4 timestamps are per CTA, unlike the original earliest-grid estimates. D6 uses observed frame turnover per layout with the realized assignments fixed except for cyclic striping. It does not resample each switch substep independently. Its validation is within the measured invocation, without holdout data. The D8 source queue estimate is a counterfactual with frozen other transfers, so its sum cannot be interpreted as a layer saving. D9 uses repeated milestone medians for the ranking. No paired whole-layer speedup is inferred there. In D10 the second W5 zipf:1.2 B=1024 L0 parts=3 minimum=2 trial retained 3.912% drift after its single permitted retry. It is retained and visible in the sweep.
* **Archive limits.** Large event tables are losslessly compressed. The shipped raw inputs are per-event intervals, replay service records, graph-arm statistics, probe samples or device summaries. We omit multi-gigabyte scratch buffers, unused polls, individual graph replay arrays and compiled products. The archived inputs reproduce the tables and plots. A fresh acquisition is needed for new event queries. The independent code and probe commits are followed by one report commit so that shared captures, the replay and the audit stay consistent.

## Test results and self-check

| Check | Result |
| --- | --- |
| Six timing families | Chain, control, pickup, combine, opening and controller were measured. Instrumentation overhead is separate. No stream exceeded its allocation. |
| Production equivalence | [SASS comparison](D5/sass.txt) passed on four fixed schedules, W1 and W5 internal and external. `static.py` compares the complete cuobjdump instruction output directly. This check does not cover every possible schedule. |
| Clean gate | [check.log](check.log) starts with the final code commit. lit 25/25, CUDA 36/36, Python 371 passed, one skipped. The optional Qwen3 checkpoint test lacked `JQ_QWEN3_30B_A3B_PATH`. Lint and format passed. Tolerances were unchanged. |
| Patches and numerical admission | All admitted graph and observation cases passed the existing expert oracle and applicable router checks. D2 has 480/480 matching parent outputs in the timing checks. P3 matched 48/48. All 136 equal-cut two-part D10 checks passed. Other cuts are reported separately. |
| Hypotheses and comparisons | H1–H13 have numerical judgments. D2 reports 48 pointwise baseline and HBM comparisons. Device stamps were checked by UUID. |
| Replay | 132 pointwise residuals reported, 128 admitted to gain estimates. The packer mapping check passed. |
| Scope | No default schedule, chooser, production cost model, test or tolerance changed. All patch configurations stay out of production. |
| Reproduction | All D1–D11 entry points and the cross-table audit completed from the archive. The consolidated hardware acquisition driver describes the staged measurement commands. It has not been rerun as one uninterrupted job. |

### Commits

| Change | Gate |
| --- | --- |
| `ebe0262` guarded diagnostic intervals | 25 lit, 36 CUDA, 371 Python passed, one optional checkpoint skip |
| `b40d872` p16–p18 probes | Same results, followed by the independent clean build in check.log |
| `[reports] publish M5.1 diagnosis and replay measurements` | Final code gate above, plus offline regeneration and report-only lint |
