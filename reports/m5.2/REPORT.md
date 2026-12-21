# Jacquard M5.2 on one Hopper GPU

## Summary

The automatic schedule now admits two active self-supplying chains. With
the other changes below, the 48-point H800 regression sample improved
**2.443×** over 76c16aa on the same GPU. Holding the compiled tile, depth,
supply and runtime tables fixed, lifting frame capacity improved layer
time **1.246×** with borrowing and migration enabled. Permitting spare
warps to take short jobs in the same binary yielded **0.999×**. The first
result includes the whole implementation. The latter two isolate different
decisions. They do not multiply.

This is a partial implementation of Prompt 6. The [coverage ledger](#coverage-and-deviations)
lists missing mechanisms and evidence. The research boundary is one
persistent cooperative launch per nonempty layer, one dedicated controller
and two cost axes. No tolerance, external dependency, GPU clock or prior
milestone result changed. The initial tree matched 76c16aa. Historical
E1 used 2115e37. There was no later production delta at checkout.

## Final layer comparison

The [main table](results/release.csv) covers 300 distinct keys with a
qualified external graph on every key. **Fastest external time divided
by JQ time was 0.417×** geometrically, or 2.400× the latency of the
pointwise winner. JQ wins, ties within 3% and losses were **0, 0, 300**.
The original median rule also gave 0/300 at or above one. In a separate
[paired comparison](results/revisions.csv) with the frozen 76c16aa
defaults, JQ improved on **300/300** with a geometric mean of **2.233×**.
The smallest improvement was 1.047× for W5 uniform 16 and the largest
4.988× for W1 hot:8 1024. Both revisions used the same inputs and GPU 0
within each pair. No arm pair exceeded 3% drift in this comparison.

| Stratum | Keys | Best / JQ geometric | Best / JQ median | Keys with residual drift | 76c16aa / new paired geometric |
|---|---:|---:|---:|---:|---:|
| All | 300 | 0.417 | 0.405 | 101 | 2.233 |
| B 1–4 | 80 | 0.383 | 0.359 | 49 | 1.943 |
| B 8 | 20 | 0.407 | 0.371 | 11 | 1.843 |
| B 16–256 | 140 | 0.483 | 0.480 | 28 | 2.180 |
| B 512–1024 | 60 | 0.332 | 0.314 | 13 | 3.028 |
| Natural, internal | 75 | 0.414 | 0.414 | 28 | 1.977 |
| All external routes | 225 | 0.418 | 0.403 | 73 | 2.325 |
| Uniform | 75 | 0.435 | 0.423 | 27 | 2.117 |
| Zipf 1.2 | 75 | 0.402 | 0.382 | 22 | 2.514 |
| Hot 8 | 75 | 0.417 | 0.398 | 24 | 2.362 |
| W1 Qwen3-30B-A3B | 60 | 0.359 | 0.376 | 26 | 2.662 |
| W2 Qwen3-235B-A22B | 60 | 0.541 | 0.560 | 10 | 2.083 |
| W3 OLMoE-1B-7B | 60 | 0.346 | 0.337 | 25 | 2.694 |
| W4 Mixtral-8x7B | 60 | 0.483 | 0.558 | 16 | 1.590 |
| W5 DeepSeek-V2-Lite with shared | 60 | 0.386 | 0.373 | 24 | 2.334 |

[Release strata](results/release_summary.csv) use GPU 1.
[Revision strata](results/revisions_summary.csv) use GPU 0.
[Raw attempts](results/release.jsonl.gz) include graph admission,
configuration sources, clocks, drift, first attempts and retries.
The seven external candidates ran without the Jacquard plugin.
Models used seed 919, layer-specific weights and the E1 rotation count.
Natural points include routing. For external routes every worker gets
the same selected inputs. Each layer invocation is counted separately.
The benchmark admits methods at B=8 and 64 and checks every natural
point. A separate JQ correctness run covers all inputs and layers.

Of 117 keys retried once, 101 retained some method over 3% drift.
Excluding all 101 gives 0.438× on 199 keys with zero wins.
Only one key retained a JQ drift flag. Excluding keys flagged on either
JQ or the selected winner gives 0.432× on 266 keys. FlashInfer and
DeepGEMM were flagged on 78 and 60 keys respectively, with overlap.
Selection of the smallest observed median favors the winner in noise.
The best ratio was 0.734× on W2 uniform 64. The worst was 0.227× on
W4 natural 1024. GPU 1 samples ranged from 32 to 50 °C, 1950 to
1980 MHz SM clock and a constant 2619 MHz memory clock.

| [Method](results/admission.csv) | Version | Eligible | Fastest |
|---|---|---:|---:|
| SGLang Triton, tuned | 0.5.5 | 300 | 264 |
| SGLang triton-kernels | 0.5.5 | 240 | 21 |
| vLLM Triton, tuned | 0.11.0 | 300 | 15 |
| TensorRT-LLM CUTLASS | 0.21.0 | 300 | 0 |
| FlashInfer | 0.5.0 | 300 | 0 |
| Torch grouped | 2.8.0+cu128 | 300 | 0 |
| DeepGEMM | Installed module returned `{}` | 300 | 0 |

SGLang triton-kernels failed W5 admission compiling
`tl.arange(0, N_EXPTS_ACT)`. All 60 exclusions refer to that path.
There were no other missing, eager-only or untuned final entries.
The raw records retain the DeepGEMM library path and exported symbols.
Its version string was unavailable.

For W1 natural B=1 the winner took 48.331 µs and JQ took 153.277 µs.
Both were drift-flagged. At B=1024 the corresponding stable times were
502.152 and 1643.044 µs. The streaming estimates were 25.019 and
400.462 µs using 3.039 TB/s. Over 300 keys the geometric streaming
time divided by JQ time was 0.365. The best external time was shorter
than this estimate on 44 keys. Logical traffic ranged from 75,505,664
to 4,849,729,536 bytes. Neither the estimate nor the effective bytes
identify actual DRAM traffic.

The [acceptance summary](results/acceptance.csv) uses signed prediction
error predicted / measured − 1. The production estimator underpredicted
286/300. Absolute median, p90 and maximum were 43.19%, 69.24% and
88.02%, with median signed error −42.36%. On W2 hot:8 64 it predicted
266.097 µs against 1999.920. On W4 zipf:1.2 3 it predicted 837.086
against 445.208. The largest modeled component was work on 274 keys,
opening on 25 and tail on one. These are model estimates. See Q11 for
the independent post-count study and the effect of menu coverage.

For historical context E1 reported 0.188×. Historical E1 time divided
by the new JQ measurement was 2.216× without pairing. Two earlier
full comparisons gave [0.325× at 6f355b2](results/intermediate_summary.csv)
and [0.406× at f7595b5](results/main_summary.csv). These runs used
separate sessions and GPUs. Use `release.csv` for the final comparison.

## Reproduction and interpretation

Run `python reports/m5.2/rebuild.py` from a checkout with NumPy. It reads
the retained archives, validates keys, reconstructs the tables and runs
the unchanged [D6 simulator](../m5.1/diagnosis/D6/replay/model.py).
For new measurements see [the experiment guide](experiments/README.md).
Install the revision being measured into its own environment and run the
report drivers by absolute path from that clean tree. The final code is
8e0a91c. [Environment](env.txt), [reference environment](results/reference-env.txt)
and [clean gate](check.log) include the revisions and GPU mapping.

| Physical GPU | UUID without GPU prefix | Use |
|---|---|---|
| 0 | 73c1a37e-d3c0-dc24-b81d-6a5563ebe677 | Core sequence, final frame and role comparisons, admission, prefix probes |
| 1 | 344fa712-6ca8-3673-b04b-33b9c3cbffac | Final external comparison, intermediate frame test, earlier adapter probes |
| 2 | 701b606f-5e57-e434-5e2b-d5cc774c3c9e | Menus, forced layouts, calibration, handoff and installed worker |
| 3 | 5b5e235a-09a2-fe8b-7754-916b7eb85976 | Independent old sample, intermediate external comparison |

All devices were H800 with 132 visible SMs. CUDA 12.8, driver
580.173.02, Python 3.10 and Torch 2.8.0+cu128 were used for JQ. The
TensorRT-LLM environment is separate. Only ratios are compared across
devices. Counters returned `ERR_NVGPUCTRPERM`. Reported bytes are logical,
including the streaming estimates in the main tables. Physical HBM and L2
traffic, instruction miss rates and hardware busy cycles were unmeasured.

Times below are microseconds per invocation unless indicated. A ratio is
control time divided by tested time. Geometric means weight input keys
equally. A drift flag uses the final attempt after at most one retry above
3%. The separate ±3% band for an effect is descriptive. It gives no
confidence interval. Each ABBA arm replays two traversals with five
warmups and 50 timed samples. Core repeats two identical arms, then
averages their pooled medians. The core sequence ran one revision at a time on GPU 0.
Only the separate revisions experiment alternates old and new binaries.

## WP0 regression sample and instrumentation

[Raw control](results/control.jsonl.gz) and [final](results/final.jsonl.gz)
cover W1 and W5 at B=1,4,16,64,256,1024 with natural, uniform, zipf:1.2
and hot:8. W2 and W4 add natural and hot:8 at B=1,64,1024. The independent
[GPU 3 reference](results/reference.jsonl.gz) measured 345.664 and
6916.816 for W1 natural at the smallest and largest B. The principal
[core table](results/core.csv) uses the GPU 0 control as denominator.

| Archive stem | Commit | Core cumulative ratio | W1 natural 1 | W1 natural 1024 | Median CTA bootstrap | Last notification to exit |
|---|---|---:|---:|---:|---:|---:|
| control | 76c16aa | 1.000 | 346.991 | 6961.068 | 24.224 | 47.232 |
| opening | 0c38ec9 | 1.056 | 292.111 | 6791.464 | 10.496 | 10.272 |
| tail | 27a04ae | 1.839 | 195.196 | 2597.786 | 10.624 | 10.848 |
| selected | e89d532 | 2.322 | 158.881 | 1892.304 | 10.480 | 10.272 |
| controlprice | cdf6d75 | 2.348 | 160.091 | 1813.678 | 10.656 | 6.128 |
| routed | f7595b5 | 2.309 | 155.308 | 1814.998 | 10.608 | 7.376 |
| final | 8e0a91c | 2.443 | 151.252 | 1625.922 | 10.496 | 5.872 |

No core control or final point retained drift. The larger W1 point moved
far more than its first page. In the timing launch the first MMA moved
from 193.856 to 116.704, the last from 6541.152 to 1493.408. The trace
w2 span moved from 5919.488 to 1152.320 even though the executor idle
fraction during that span rose from 66.0% to 71.4%. Overall traced pages
per uninstrumented microsecond rose from 7.778 to 66.601. Page K changed
from 128 to 64, so a page rate alone overstates equivalent work.

The single-layer measurement repeats plain, timestamps, plan, trace and
timing separately. Final core median overheads were +0.077%, +15.370%,
+3.358% and +6.485% in that order after plain. The CSV gives every
revision and point. Timing and trace use distinct diagnostic cubins.
Some diagnostic builds used stack or spills. Their observations are
perturbed. Plan leases are checked for unique issue and a completion
time at or after issue. The first layer is compared bitwise after each
instrumented invocation. Raw event arrays stay in scratch. Archived
reductions retain counts, distributions and boundary classes. All time
differences use the same invocation, with no addition of CTA quantiles.

The [opening probes](results/prefixes.jsonl.gz) use the generated ABI,
grid, thread count, opt-in shared bytes, PDL waits and graph launcher.
They stop at successive boundaries. The bank case runs distributed
departure. Route adds the production opening. Bootstrap additionally
exports one forecast per worker to prevent elimination. Pack adds
selected rows. These prefixes omit shared direct issue to avoid leaving
an outstanding TMA. Registers differ across prefixes. No prefix produces
a valid layer output or enters a performance ranking.

| Input | Empty | Bank | Route | Bootstrap | Pack |
|---|---:|---:|---:|---:|---:|
| W1 natural 1 | 8.428 | 8.332 | 15.112 | 27.512 | 28.768 |
| W1 natural 64 | 8.180 | 8.280 | 21.444 | 32.512 | 37.236 |
| W1 natural 1024 | 7.952 | 8.316 | 56.192 | 67.184 | 92.172 |
| W5 natural 1 | 5.728 | 6.552 | 13.400 | 26.808 | 28.176 |
| W5 natural 64 | 5.576 | 6.448 | 16.412 | 29.112 | 32.456 |
| W5 natural 1024 | 5.204 | 6.416 | 36.048 | 48.724 | 66.988 |
| W4 hot:8 1024 | 5.672 | 6.264 | 11.400 | 22.008 | 31.764 |

## Q1 and Q9. Capability selection, supply and actual overlap

`ChooseCapabilities.cpp` searches F alongside windows and pages.
`Capabilities.cpp` checks a compatible chain, combine and control
coverage and independent feed progress for every reachable allocation.
All-MMA can fill its groups if all chains feed themselves. Each such
chain drains its page reads and returns to an election. Delegation
requires an independent supplier or more eligible groups than active
consumers. A supplier can take a long feed only after its consumer
started. A borrowed warp can take at most one control or combine job.
The elected collective owns the chain exclusively. The non-collective
path closes the round at a group barrier after the bounded claims, with
no queue lock held. A pair still requires both groups, equal caps and
one collective election. This is a limited form of role flexibility.

The frame experiment crosses borrowing and migration (bits in that order).
The F=1 arm also caps scan, preissue fragments and mode lookahead at one.
It retains tile, page K, window, slots, P, supply, runtime price tables,
controller count and input. Both arms returned the same first-layer
bits. See [paired frame data](results/final_frames.csv).

| Bits | Core F1/F2 | Core above 1.03 | Residual drift | W4 F1/F2 |
|---|---:|---:|---:|---:|
| 00 | 1.2282 | 47/48 | 0 | 1.1433 |
| 01 | 1.2358 | 48/48 | 2 | 1.1374 |
| 10 | 1.2410 | 48/48 | 0 | 1.1530 |
| 11 | 1.2459 | 48/48 | 1 | 1.1501 |

The [role experiment](results/final_roles.csv) uses one cubin and
φ=0. With migration on, spare claims yielded 0.99928× over 48 points,
one gain and one loss outside the band. With migration off it yielded
1.00562× with two gains and zero losses. The enabled trace recorded
36,007 short items on nonleader warps with migration. A physical warp
can hold multiple work types over time. For group and pair traces the
accounting expands the recorded executor count to four or eight physical
warps. A low-cap warp already claiming independently is also a nonleader,
so this count alone cannot identify a borrowed job on mixed layouts.

The [three-group experiment](results/supply.csv) forces the stream
region with caps 152/176/176 unless otherwise indicated. Fixed masks
allow feed, combine and control on the light group and chain on the other
two. Ready-based elections allow all eligible executors. The fixed masks
were specified before these trials. The compiled variants and initial
cuts are shared. These are forced comparisons on GPU 2.

| Change | Ratio over 48 | Above 1.03 | Below 0.97 |
|---|---:|---:|---:|
| Fixed to ready, self supply | 0.95869 | 0 | 33 |
| Fixed to ready, delegated | 0.94733 | 0 | 43 |
| Ready to borrowing | 0.99554 | 0 | 0 |
| Self to delegated, ready | 1.00163 | 10 | 2 |
| Self to delegated, fixed | 1.01364 | 9 | 0 |
| Compute to automatic mode | 0.98275 | 0 | 6 |
| Stream to automatic mode | 1.03463 | 31 | 3 |
| Gather to selected packed | 1.11815 | 47 | 0 |

None of these contrasts retained drift on the core. There were 149,574
feed items in delegated traces and zero in the self arm. Automatic mode
had zero in-call transitions here. A starting mode and a change of
mode are distinct. The extra election opportunities do not establish a
net win. The competitive fixed assignment often performed better.
The available work is constrained by frames, queue readiness and long
feeds. Data do not isolate queue contention from regroup waiting.

In [core timing](results/core.csv), the median fraction with no exposed
first-pair gap reached 100%. For later boundaries it was only 16.11%.
Among points with each class, the median of median gaps moved from
23.344 to 0 within a lease, 25.024 to 15.440 between leases, and
26.416 to 26.576 across projections. Initial overlap does not establish
steady-state supply. Cross-projection and moved categories can overlap
the same/new lease split. Each gap starts at the prior last MMA and ends
at the next first MMA on that SM, clipped at zero.

### Resources and physical page protocol

[Final admission](results/final_oracle.csv) covers ten entries. All
selected F=2, P=1 and PageK=64 in both projections. All ten production
entries had zero stack and spills. Each table row gives external then
internal values. Workspace includes invocation state and intermediate
storage.

| Workload | Groups | D | Registers | Dynamic SMEM bytes | Workspace bytes | Feasible search records |
|---|---|---|---|---|---|---|
| W1 | 2 / 2 | 3 / 3 | 245 / 247 | 192512 / 229376 | 327535240 / 331729544 | 164 / 78 |
| W2 | 2 / 3 | 3 / 2 | 245 / 168 | 225280 / 231424 | 653380232 / 657574536 | 115 / 31 |
| W3 | 2 / 2 | 3 / 3 | 245 / 255 | 190464 / 227328 | 366057096 / 368154248 | 164 / 78 |
| W4 | 3 / 3 | 3 / 2 | 168 / 168 | 222208 / 173056 | 654977288 / 655239432 | 115 / 38 |
| W5 | 2 / 2 | 3 / 3 | 249 / 255 | 190464 / 227328 | 330004104 / 332101256 | 164 / 78 |

[The resource experiment](results/caps.json.gz) augments the isolated
probe requests in scratch. The cap triplet 96/208/208 violates
conservation at 512 vs 504. The following complete W1 external entries
were assembled even when the standalone probes passed. Only the first
was admitted for measurement.

| Stream caps | Launch registers | Stack B | Spill stores B | Spill loads B |
|---|---:|---:|---:|---:|
| 136/184/184 | 168 | 0 | 0 | 0 |
| 120/192/192 | 168 | 40 | 52 | 136 |
| 104/200/200 | 168 | 48 | 60 | 228 |
| 88/208/208 | 168 | 96 | 156 | 532 |
| 48/48/208/208 | 128 | 184 | 312 | 816 |

The [IR and emitter archive](results/audit.jsonl.gz) contains complete
dumps for default self supply, a mixed region and a two-group pair.
Warp pool attributes constrain the producer, consumer, initial phase,
depth, page K, allocation unit and barrier budgets. Flipping phase zero
to one produced `invalid initial phase or window depth`. The slot is
`base + stride * (i % D)`. Ring parity is XORed with physical history.
A full barrier budgets 33 arrivals and separate transaction bytes. The
empty budget is eight arrivals. Group participation and arrival credits
are distinct. Wait and drain precede slot reuse. The mixed cap transition
requires all participating groups to release registers before the
increasing groups can finish their blocking requests. The reverse
transition returns to the initial allocation. No cap change is used to
justify a spill.

At BF16, (128+64)×128×2 is 48 KiB per full page. Two three-deep windows
alone take 288 KiB, exceeding 232448 bytes opt-in before metadata.
[Source trials](results/sources.jsonl.gz) use the production weight
mapping with 128 pages per chain, 30 repetitions and SM counts
1,8,33,66,132. The following values are logical weight B/ns per active
SM for source 0 with dense activations and MMA. The denominator spans
the earliest start through the latest completion. The p16 window here
is a probe. Its optimum need not fit a full layer.

| Active SMs | D2 | D3 | D4 |
|---:|---:|---:|---:|
| 1 | 27.304 | 47.131 | 52.873 |
| 8 | 25.172 | 46.087 | 52.884 |
| 33 | 23.300 | 41.302 | 50.734 |
| 66 | 20.578 | 36.153 | 41.024 |
| 132 | 20.108 | 22.234 | 22.335 |

The separate joint-service calibration measured 2011.0 to 1417.5 ns
per page per SM from one to two frames on the full device for its
token-128, K128, D2, P1 case. One active SM measured 1195.75 to
764.0 ns. Concurrent service, individual chain latency and graph layer
time have different denominators.

### Role and frame interaction

The [crossed trial](results/cross.csv) uses W1 and W5 with uniform and
zipf:1.2 at B=1,16,256,1024. The stream entry and masks are the same as
the supply experiment. The two binaries differ in capacity and its
dependent bounds. The last bit enables migration. Each cell divides the
left-hand time by the right-hand time. All 192 final cells passed the
drift screen and first-layer bitwise comparison.

| Migration | F1/F2 fixed | F1/F2 ready | F1/F2 borrowing | Fixed/ready at F1 | Fixed/ready at F2 | Ready/borrowing at F1 | Ready/borrowing at F2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Off | 1.3000 | 1.2433 | 1.2280 | 0.9980 | 0.9544 | 1.0060 | 0.9936 |
| On | 1.3043 | 1.2352 | 1.2251 | 1.0157 | 0.9619 | 1.0034 | 0.9953 |

Every matched frame contrast exceeded 1.03 on all 16 inputs. In the
two-frame condition the competitive fixed masks win against broader
eligibility. No two-frame ready-to-borrowing contrast left the ±3% band.
The expensive part of sustained work still belongs to whole groups.

### Fixed-address replay

[The replay](results/stages.csv) expands actual routed leases in issue
order per executor and alternates units between two groups. The saved
job arrays fix every weight row, dense span, K segment, part index,
group and transaction size. Each covered output has a checked contiguous
K partition. Three separate cooperative kernels use the same buffers,
grid, CTA width and shared memory reservation. The first drains TMA
through the actual three-slot Pipe with no MMA step. The next retains
WGMMA through a checksum. The last adds LastArrival, SwiGLU and weighted
stores. Each kernel ran in forward and reverse order with five warmups
and 50 CUDA event samples, without a graph. Maximum arm drift was 0.47%.
The three variants used 32, 106 and 147 registers with no local bytes.

| Input | Chains | Pages | Supply | + MMA | + split and stores |
|---|---:|---:|---:|---:|---:|
| W1 natural 1 | 448 | 4608 | 32.720 | 33.376 | 45.056 |
| W1 natural 64 | 3500 | 72000 | 402.096 | 406.112 | 423.536 |
| W1 natural 1024 | 5264 | 108288 | 556.976 | 570.672 | 725.376 |
| W5 natural 1 | 456 | 6336 | 46.560 | 50.912 | 69.168 |
| W5 natural 64 | 2432 | 67584 | 393.568 | 402.640 | 412.544 |
| W5 natural 1024 | 4864 | 135168 | 770.896 | 782.880 | 872.048 |
| W4 hot:8 1 | 1024 | 43008 | 244.944 | 250.192 | 270.080 |
| W4 hot:8 64 | 4096 | 172032 | 978.384 | 999.136 | 1117.824 |
| W4 hot:8 1024 | 10368 | 774144 | 3856.736 | 3978.880 | 4283.280 |

The supply-only run still pays the empty barrier, wait and descriptor
cost. Adding MMA changes W1 B=1024 by 2.46% and adding the remaining
stores and partials by another 27.1% relative to MMA. These are marginal
elapsed times with overlap. The payload is synthetic zero BF16 with
prepopulated activation sources, dense output rows and private output
storage. The extra shared expert on W5 is excluded. The control CTA and
unused groups return early. There is no numerical result, cross-projection
dependency, final sum, router or runtime scheduling in this probe.
Actual control appears in the full core measurement, where the issue
order and buffers can differ. The difference from production cannot be
assigned to control alone.

## Q2. Work per chain and dependency checks

[Reference](results/base0_detail.csv) and [final](results/final_detail.csv)
summarize separate timing, trace and plan runs. A chain means one MMA
unit. Control rows count calls to `Expert::control` including unsuccessful
ones. Successful direct issues need no such call. Counts below are
medians of point ratios across the core.

| Measure | 76c16aa | 8e0a91c |
|---|---:|---:|
| Calls per chain | 19.487 | 3.891 |
| Readiness checks per chain | 1.148 | 1.592 |
| Blocked checks per chain | 0.163 | 0.134 |
| Issue window miss per issued lease | 0 | 0.433 |
| Lost ownership per issued lease | 0.022 | 0.009 |
| Control call p50 | 0.640 | 1.984 |
| Inbox p50 | 0.704 | 0.736 |
| Selection p50 | 3.728 | 4.000 |
| Issue success to return p50 | 0.736 | 0.736 |
| Completion transition p50 | 0.960 | 1.024 |
| Progress p50 | 0.096 | 0.128 |
| Global completion publish p50 | 0.416 | 0.448 |

A call can find no available frame and exit without selection. More work
is done per surviving call. `Dispatch::expand` reuses the initial
coordinate from `Bootstrap::create`. A later unit is located from the
lease cursor. The [two alternate decoders](results/decode.csv) used a
two-entry CTA descriptor cache or a two-candidate preview. The preview
enumerates without taking holes, decodes on separate lanes and uses the
even and odd lanes to check all distinct producer blocks of each
candidate. The regular elected writer still orders inbox insertions,
selects and commits, rechecking any new candidate. Positive observations
are monotone and the warp joins before the elected thread uses them.
The ordinary CAS remains authoritative. No candidate holds a window
during preview. The cache cost 1.0011× final time and preview cost
1.0672× over 16 matched external points. Neither was promoted. The
second traversal of the set and the extra warp joins remain confounders.

[Additional counters](results/contention.csv) increase median time by
11.42%. Event 100/101 counts successful and unsuccessful shared queue
lock attempts with elapsed ns. Median counts per chain were 60.41 and
11.69, with median failure fraction 15.97%. Events 102/103 record hidden
and packed acquires, 0.796 and 0.586 per chain. Events 104/105 cover
opening lock duration and retries. Median per-point wait was 1.936.
Event 106 surrounds regroup and is close to timer resolution, with
median point p50 zero and median p99 32 ns. This cannot establish
zero waiting. Events 107/108 found 32,197 successful extra claims from
1,869,120 attempts. Median per-point success was 1.222%. Event 109
counts token-panel arrivals. Codes 111–113 count grant, issue and
completion requests. Codes 115–117 count actual CAS instructions
requested after state checks. There were 1.009 issue attempts, 1.000
issue CAS and 1.000 completion CAS per issue at the median. Events
118/119 record move time in ns and moved leases. Out of 3,050 move
batches, 673 were nonempty. No event stream overflowed. Software marks
count participating leaders. The compiler and hardware may implement a
given operation with several instructions.

The [randomized readiness replay](results/readiness.jsonl.gz) exercises
the production HiddenReady and LocalSet templates on GPU 0. It shuffles
the producers for 1–32 blocks with 1–16 arrivals each. Sixteen ranges
include wrapping, nested and repeated block spans. A host set reference
requires every distinct block to reach its own target. It then takes
the first ready pending ID within the current scan, combining a strided
local range and received odd IDs. Across 1,024 orders, 147,384 snapshots
and 2,358,144 eligibility comparisons, all masks and 2,223 selections
matched, including 952 skips over an earlier unready ID. The observed
32-bit word contains a 16-bit ready mask and the winner plus one in the
upper half. Each step observes state after a CTA rendezvous. This checks
the predicate and selection under different orders, without racing
publication or simulating a mailbox.

### Publication ordering

The dependency remains the exact packed expert or each distinct hidden
block at its own producer count. Each hidden producer publishes ordinary
stores to the async proxy, joins its group, then one thread makes a GPU
acquire-release increment. Each downstream issuer acquires the required
events. SMEM full completion and the shared proxy fence precede WGMMA.
The final asynchronous read drains before empty and reuse. Split and
combine arrivals need the returned prior value. Completion notifications
without an elected reader use an ordered device fence and positive
increment. Issue, move and completion validate generation, owner and
state before a CAS. Receipt publication orders the reserved inbox entry.
Progress influences rankings only. Exact termination uses globalDone.
These protocols remain distinct in `counters.cuh`, `lease_table.cuh`,
`dispatch.cuh` and `expert.cuh`.


## Q3 and Q4. Partial sums and output ownership

`LastArrival::merge` forms M from the lane row plus 8 times bit 1 of
the fragment index, and N from the lane column plus eight times the
four-element slice and the low bit. Token-major uses M as the token
and N as the output row. Row-major uses N as the token and M plus the
state offset as the row. A shared-weight pair offsets the second
group's tokens. A shared-activation pair offsets its rows. Only live
coordinates access a part. The writer joins before the GPU RMW and the
unique winner reloads all parts in increasing order with `__fadd_rn`.
This costs one extra winner read. Retaining the original accumulator
across the reduction exceeded register resources in development. No
numerical comparison relies on that unadmitted prototype.

W1 natural B=1 has **14,680,064** full versus **229,376** active
logical FP32 bytes written at the same cuts. At B=1024 there are no
split writes at the selected cuts. These are counts of element stores.
Allocator capacity has to cover the upper bound. Physical transactions
were unmeasured. The [active tile calculation](experiments/core/detail.py)
sums the issued leases, counting each split part once.

The common counter unit remains one token and 64 output columns, including
for 128-row handlers. Every valid choice contributes once per covered
panel after split completion. Dropped choices contribute zero. Empty rows
are cleared. The weighted BF16 slot stores join before the work item is
published. After acquisition, each participating lane performs one
independent arrival. A warp join propagates the RMW winners' acquisitions
to the summing subgroups. Eight lanes process 64 BF16 values and up to
four winners proceed at once. Each output visits choices in original
order then shared, using FP32 and a single final cast.

`Dispatch` reserves one of F+1 tickets before publication. It snapshots
the list offset, count, panels, expert, row and ticket in the bounded
queue. The consumer uses this snapshot after the frame returns. Token
lists and slots outlive all consumers. A producer that does not need a
sum releases both responsibilities. Otherwise the sum consumer publishes
done after its last store and warp join. Retirement first waits for the
frame and feed, independently acquires the done bits in order, then
completes a lease only on its last ticket. An early sum can finish before
the frame. A late sum can survive a frame reuse. Ring distance bounds
prevent ticket aliasing. Each ticket adds at most one entry to a given
queue. Queue locks end before job execution. A full ticket ring inhibits
expansion while leaving combine work executable. Mode change requires
drain. Fair execution of queued consumers is a progress assumption.

| W1 natural B=1024 | Reference | Final |
|---|---:|---:|
| Item with at least one winning arrival, median µs | 196.304 | 28.224 |
| Item without a winner, median µs | 137.984 | 4.672 |
| w2 interval in trace, µs | 5919.488 | 1152.320 |

The additional counter launch saw 262,144 panel arrivals and 2,196
lease completion notifications at this point. At k=8 and 132 active
SMs, the isolated P19 service at 64 columns took 1.152 to 1.920 µs
for arrival and 3.296 to 38.528 for a final item as rows grew from
one to 64. At 128 columns the corresponding values were 1.152 to
1.920 and 3.264 to 73.280. The 128-column trial is probe-only.

The [paired build comparison](results/paired.jsonl.gz) tested f7595b5
against 238b602 using the same schedule and verified identical layer
bits. The ratio was 1.0445 on the 48 core points, 1.0248 on W2 and
1.0021 on W4. W4 natural B=1024 regressed to 0.9685. This comparison
also includes verified pool budgets and the first-unit locate change.
It does not isolate ticket costs.

### Single changes at the final plan

Each [withdrawal](results/withdraw.csv), [opening variant](results/entry.csv)
and [descriptor variant](results/decode.csv) uses W1 and W5, uniform
and zipf:1.2 at B=1,16,256,1024. The table divides alternate time by
production time. All 160 paired contrasts passed the drift screen and
rotated-layer bitwise comparison. The dense control adds a separate
nonoverlapping partial arena to preserve other addresses. The one-sum
and serial controls overlap in scope.

| Alternate in a disposable cubin | Alternate / final |
|---|---:|
| Dense part slots | 1.0504 |
| One winning sum at a time | 1.2450 |
| Serial arrivals and sums | 1.4890 |
| Original early credit checks | 1.0326 |
| General water-level solve | 1.0299 |
| One-row publication | 1.0169 |
| Single-bank last-CTA clear | 1.0857 |
| Single elected direct writer then parallel prime | 1.0136 |
| Two-entry decode cache | 1.0011 |
| Parallel candidate preview | 1.0672 |

## Q5 and Q7. First issue and exit

`Bootstrap::build` tests equality of the base static loads. If equal,
round-robin shared work makes an extra-cost prefix of length r. It fills
the W−r cheaper workers up to the breakpoint, then distributes the rest
over all W using ceiling division. The projected total still includes
the pool. Unequal bases retain the general solver in worker order.
`packSelected` partitions contiguous spans by CTA and publishes the live
row count once per contiguous expert run. Vector writes join before
release. Direct priming still takes a complete window and wins ownership
before issuing any TMA.

| W1 natural timing, µs | Old B=1 | Final B=1 | Old B=1024 | Final B=1024 |
|---|---:|---:|---:|---:|
| Counts to first routed page | 47.200 | 33.760 | 122.112 | 40.064 |
| First MMA from entry, final only | | 61.504 | | 116.704 |
| Last numerical finish from entry, final only | | 148.448 | | 1630.848 |

The CTA pack median on the large point fell from 75.392 to 18.464.
W5 natural B=1024 illustrates why the two page types must be kept
separate. Its first shared page was at 11.776, first MMA at 104.608,
first routed page at 572.576, last MMA at 2236.032, last finish at
2370.528, last notification at 2373.056 and departure at 2378.720
in one timing invocation.

`Counters::depart` stripes the inactive bank across the grid. The same
cooperative invocation uses one selector after the PDL predecessor wait.
A CTA joins after clearing its slice then performs its departure RMW on
the active bank. Only the last CTA toggles the selector. A separate epoch
advances with zero skipped and a lease-word clear at wrap. The first
workspace is zero initialized. The next invocation waits for predecessor
completion before touching the workspace. Counts, pack, hidden, ticket
targets represented by events, split, combine, inbox cursors, completion
and departure use the active bank. Opening rewrites token targets and
lists, workers rewrite progress and local queues, and credits are
guarded by their publication protocol. The selector cannot be derived
from the epoch's low bit. The single-bank reversal retains the same
workspace size and pays for its reset in the same timed call.

The last notification to controller exit fell from 8.176 to 4.128 at
the core median. Notification to last departure fell from 47.232 to
5.872. In the isolated departure calibration, 256 to 4,194,304 counters
took 1.040 to 5.408 µs distributed versus 0.864 to 298.800 on a
single CTA. These probes do not compare against per-counter epoch tags.


### Alternative counters and panel sizes

The [counter study](results/counters.csv) measures the same 16 external
inputs on GPU 3. Each arm uses the same weight order and oracle. Here a
ratio below one means the alternative was faster.

| Experimental change | Alternative / production | Residual drift |
|---|---:|---:|
| Epoch-tagged split and combine counts | 1.0199 | 0/16 |
| One token, 128 columns | 0.9796 | 0/16 |
| Two tokens, 64 columns | 1.0694 | 0/16 |
| Two tokens, 128 columns | 1.0426 | 0/16 |

The epoch probe packs the epoch and count into a 64-bit CAS word for the
large RMW-only suffix. The smaller prefix retains a single last-CTA
clear. Tag wrap clears the whole range. A full cost is therefore still
paid on the rare wrap path. The production double bank is faster here.
For the width probe every routed handler writes a full 128-column span.
Each 64-column shared contribution counts once with two required per
panel. The two-token variant assigns one writer to derive the exact
target from all valid choices and subpanels of that block. A block with
no contributions has one clearing producer. This uses immutable external
IDs. The one-token wide panel took 0.9607× production time on W1 at
B=1024 and 1.0259× on W5 at B=16. The small aggregate gain merits
further validation across runtime row handlers and internal routing.
The restricted probe cannot safely accept all existing runtime updates.

## Q6. Router decisions at the effective prefix

The new `compile.route` array is deduplicated by interval end, form
and split count. `RuntimeTables.cpp` evaluates all positive lengths
through capacity from local opening calibration. The generated
`Opening::run` takes the device prefix and uses the same branch on each
CTA. Zero valid tokens give no assignments. The external entry takes
supplied IDs and weights directly. No later histogram is available to
this choice. W1 selected GEMV/8, GEMV/4, GEMV/2, GEMV/1, MMA/8, MMA/4
through lengths 2, 4, 30, 46, 922 and 1024 respectively.

[Substeps](results/substeps.csv) cover 162 points including automatic
and eight forced entries. Each value is the median of three launch-local
medians. Body and logits barrier are CTA measurements. Reduction, top-k,
append and publish are per active token. The last wait includes warps
without any token. Time to counts is a direct timestamp interval.
Additional marks 120–123 identify route start, pre-append, pre-publish
and selectDone observed. The full timing overhead was 5.99% at median.

| Default | Body | Logits barrier | Split | Top-k | Append | Publish | Last wait | Ready to counts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W1 B=1 | 1.344 | 2.592 | 0.608 | 4.736 | 0.512 | 0.672 | 7.168 | 14.112 |
| W1 B=64 | 0.896 | 8.592 | 0.704 | 5.088 | 0.544 | 0.864 | 8.160 | 20.768 |
| W1 B=1024 | 48.208 | 2.992 | 0.608 | 5.600 | 0.672 | 1.632 | 2.528 | 65.744 |
| W2 B=1024 | 60.640 | 14.176 | 0.768 | 5.152 | 0.864 | 2.432 | 5.280 | 93.152 |
| W5 B=1024 | 25.376 | 3.136 | 2.016 | 3.616 | 1.632 | 1.792 | 1.552 | 51.168 |

A short body at the median CTA can reflect uneven coverage. On W1 at
B=1024 the production ready-to-logits time actually increased from
51.424 to 54.176 while the total layer became faster. In the
[forced sweep](results/sweep.csv) zero of 240,240 compared IDs changed
and maximum absolute weight difference was 0.002480. Each configuration
passed the original legality and output checks. The full-layer winner
need not have the shortest logits interval. W1 at B=1 had the best
forced layer ratio with GEMV/4 while GEMV/8 had the fastest logits.
Splits of 16 failed compile-time eligibility for both forms on all
three shapes. [Rejected entries](results/rejected.csv) retain diagnostics.

## Q8. Migration and control service

The controller samples progress, rejects donors inside the horizon,
reduces durations for late and early candidates, then checks the chosen
ring and credits. Mandatory pool grants retain an eligibility check
before probing space. Transfer attempts retain hysteresis, reserved
capacity, the ordered suffix and the exact lease CAS. An owner may issue
before that CAS. No receipt is published for a lost transfer. The
controller's sampled progress affects priority and never authorizes
completion. The limit and horizon reduce recycling opportunities. With
zero horizon, progress still assumes fair service and eventual issue
before another successful transfer. There is no general bound on
adversarial retransfer delay.

| Core median of point statistics | Reference | Final |
|---|---:|---:|
| Rounds before final poll | 36 | 20.5 |
| Round, µs | 15.704 | 9.216 |
| Sample, µs | 0.864 | 0.928 |
| Decision, µs | 13.920 | 7.416 |
| Candidate reduction, µs | 11.352 | 6.720 |
| Receipt, µs | 0.832 | 0.848 |
| Sleep, µs | 0.608 | 0.672 |
| Transfers per plan | 55 | 24.5 |
| Last minus median active worker finish, µs | 274.432 | 70.784 |

With borrowing enabled, the migration-off / migration-on ratio was
1.00255 across the core, 12 gains and 10 losses beyond 3%, with one
residual drift. With borrowing disabled it was 1.00891 with 12 gains,
seven losses and no drift. W4 with borrowing gave 0.97239 on its six
stress points. Candidate screening lowered the control cost in the
single-change withdrawal. Migration itself gives no uniform improvement.


A [separate resource comparison](results/extra_worker.csv) disables
migration and sets phi to zero on both arms. Converting the controller
to a 132nd worker gave 1.0774× on the 48 points, with 43 gains and two
losses beyond 3%. W4 gave 1.0090× with three gains and one loss. None
had residual drift. All 54 first-layer outputs were bitwise equal and
lease counts matched. Other compile fields were unchanged. Worker
assignment and termination differ, and equal lease counts do not prove
identical cuts. This is a diagnostic of the opportunity cost of a
dedicated controller. Production keeps one.

## Q9. Window depth in the complete layer

[Device layout extraction](results/storage.csv) compiles the selected
generated types into PTX constants. Sizes below are bytes. The prefix
is the offset of the controller/worker union. It includes phase state,
opening storage, context, data and alignment. Worker totals include
the page and resident buffers. The dynamic request is checked against
the actual manifest.

| Entry | Phase | Opening | Prefix | Worker | Pages | Resident | sizeof Storage | Request |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W1 external | 4212 | 2 | 5120 | 183296 | 147456 | 32768 | 188416 | 192512 |
| W1 internal | 4212 | 36864 | 43008 | 183296 | 147456 | 32768 | 226304 | 229376 |
| W2 external | 4212 | 2 | 5120 | 216064 | 147456 | 65536 | 221184 | 225280 |
| W2 internal | 4244 | 55296 | 61440 | 166912 | 98304 | 65536 | 228352 | 231424 |
| W3 external | 2676 | 2 | 4096 | 183296 | 147456 | 32768 | 187392 | 190464 |
| W3 internal | 2676 | 36864 | 40960 | 183296 | 147456 | 32768 | 224256 | 227328 |
| W4 external | 1364 | 3 | 2048 | 216064 | 147456 | 65536 | 218112 | 222208 |
| W4 internal | 1364 | 3 | 2048 | 166912 | 98304 | 65536 | 168960 | 173056 |
| W5 external | 2676 | 2 | 4096 | 183296 | 147456 | 32768 | 187392 | 190464 |
| W5 internal | 2676 | 36864 | 40960 | 183296 | 147456 | 32768 | 224256 | 227328 |

In each entry the 3072-byte worker prefix contains dispatch (2016),
mail (384 or 576), winners (8 or 12) and alignment. Dispatch includes
448 for queues, 48 for completion records, 232 for frames, 12 for mode
and 968 for the pool including 768 for barriers. The controller uses
8808 bytes of the same union. Opening and resident memory stay separate
because shared work can precede counts.

For the [window grid](results/windows.csv), the isolated
[compiler change](experiments/depth/windows.patch) permits an unused
1 KiB resident allocation. Every entry is explicitly restricted to
packed input with resident width zero, F=2 and PageK=64. This removes
the unconditional width-eight minimum from the measurement. All eight
initial P=0 or P=3 requests then failed the step calibration bounds.
Extending [p10](experiments/depth/steps.patch) and measuring the
[expanded axis](results/steps.json.gz) supplied the missing prices.
All 608 rotated-layer contrasts passed bitwise comparison against
production. The table gives geometric means of production time divided
by test time for W1 and W5, B=1,16,256,1024, uniform and zipf:1.2.
Each cell covers 16 keys. No residual drift exceeded 3%.

| D | P | SMEM W1 / W5 | D_pre 0 | 1 | 2 | 3 | 4 |
|---:|---:|---|---:|---:|---:|---:|---:|
| 2 | 0 | 111616 / 109568 | 1.0317 | 1.0075 | 1.0172 | | |
| 2 | 1 | 111616 / 109568 | 0.9956 | 0.9759 | 0.9760 | | |
| 3 | 0 | 160768 / 158720 | 1.0165 | 0.9966 | 1.0002 | 1.0024 | |
| 3 | 1 | 160768 / 158720 | 1.0188 | 0.9975 | 1.0020 | 1.0024 | |
| 3 | 2 | 160768 / 158720 | 0.9841 | 0.9656 | 0.9660 | 0.9657 | |
| 4 | 0 | 210944 / 208896 | 1.0212 | 0.9978 | 0.9986 | 0.9973 | 1.0024 |
| 4 | 1 | 210944 / 208896 | 1.0292 | 1.0111 | 1.0112 | 1.0074 | 1.0140 |
| 4 | 2 | 210944 / 208896 | 1.0328 | 1.0127 | 1.0156 | 1.0078 | 1.0154 |
| 4 | 3 | 210944 / 208896 | 0.9987 | 0.9747 | 0.9764 | 0.9750 | 0.9822 |

D4/P2 with preissue zero and D2/P0 with zero are within 0.2% of
each other in this sample. That difference cannot justify a unique
optimum. Every experiment changes the resident bound relative to
production. Internal W1 would also need the router allocation. A
dedicated packed-only entry would require a verifier that prevents
later runtime updates from activating resident input.


## Q10. What a larger token traversal saves

[The tile sweep](results/sweep.csv) covers W1 hot:8 and W2 and W4
natural and uniform at B=256,512,1024. Here "mixed" requests three
groups, "single" requests one frame and "wide" constrains two groups
to a row menu through N=64, one frame and D=2. The fourth candidate
uses two groups of 32 for a common 64-token panel. The initial request
for a 128-token pair plus a single row-128 variant failed the ptxas
menu check in all five shape/mode builds. It is listed separately
from the legal alternatives.

| Candidate | Geometric mean default / test | Keys |
|---|---:|---:|
| Three groups | 1.0020 | 15 |
| Single frame | 0.8552 | 15 |
| Wide row menu | 0.4903 | 15 |
| Row pair 2×32 | 0.3944 | 15 |
| [Row pair 2×64](results/pairwide.csv) | 0.3817 | 15 |
| [Token pair 2×64](results/tokenpair.csv) | 0.6119 | 15 |

The isolated [compiler patch](experiments/pair/paired.patch) accounts
for the maximum paired span without requiring a matching single
row-128 handler. It uses the supplied schedule prices and omits the
unsupported paired repricing path. The second probe specializes the
generated pair case and [coordinate mapping](experiments/token_pair/geometry.patch)
to give each WG a 64-token slice of a transposed tile with 128 output
columns. Both paired entries use F=1, D=2, PageK=64, self supply, gather,
exclusive two-WG acquisition and the same physical arrival totals.
They differ in output rows, logical page count and cuts. The token
pair ran without spills. It was 1.6024× faster than the row pair in
their direct comparison, lost all 15 comparisons to default, and
matched default bits on 13. Maximum oracle difference was 0.015625.
No pair is promoted based on reduced traffic.

| W4 natural B=1024 | Units | Pages | Logical weight bytes | Graph µs |
|---|---:|---:|---:|---:|
| Default | 10368 | 774144 | 12683575296 | 7335.384 |
| Token pair against default | 5760 | 430080 | 7046430720 | 8419.728 |
| Row pair against token pair | 11520 | 860160 | 7046430720 | 14149.376 |
| Token pair against row pair | 5760 | 430080 | 7046430720 | 8436.168 |

Even the strongest point for token pairing achieved only 0.8712×.
The 55.56% weight ratio cannot distinguish actual HBM transfers.
The separate p16 experiment traversed 1 MiB per SM on all 132 SMs.
The successive passes took 56.272, 45.288, 43.512 and 33.904 µs.
Cache residency is unmeasured.

### What slowed the paired handler

[Timed chains](results/page_wait.csv) use the same 15 keys and three
layouts. Each participating warp reports one set of totals after the
chain. Codes 130–137 carry page count, full wait, first full wait,
addressing through MMA issue, WGMMA wait plus accumulator fence,
retire plus any local refill, drain including final releases, and the
last epilogue barrier. Durations are ns. Counts and elapsed times are
unsigned and bounded by one chain. The host rejects overflowing event
streams. First wait is included in full. A refill can itself wait for
the other group's credits. Values below are launch medians of per-warp
chain averages, then medians across three launches on W4 natural 1024.
Drain and the final barrier are per chain. First wait is for one page.

| Layout | First | Full/page | Issue/page | Wait/page | Release/page | Drain | Final barrier | Overhead |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Default | 32 | 1038 | 79.43 | 2.57 | 28.00 | 96 | 0 | 2.43% |
| Row pair | 32 | 1892 | 134.86 | 6.86 | 71.14 | 32 | 0 | 9.24% |
| Token pair | 32 | 1906.5 | 143.14 | 7.00 | 65.50 | 96 | 0 | 7.15% |

The longer full wait dominates the measured page loop on this key.
The isolated final barrier often fell below the 32 ns timer quantum.
These intervals include timing instruction overhead. Across all keys
median overhead was 3.32%, 9.24% and 6.70% respectively. The diagnostic
default and row pair incurred up to 48 and 4 bytes of spill stores.
The diagnostic token pair had none. Every timed output matched its
own plain call. The greater full wait, reduced concurrency and gather
are simultaneous changes. This evidence cannot isolate a pure pair
synchronization tax.

### Service at the selected PageK

The [K64 source experiment](results/joint.csv) specializes p16 to
the standard transposed 128×64 output with a real Pipe, dense input,
and a separate weight address per active chain. It flushes the cache
before each trial. Five active SM counts, two frame counts, nine
D/P pairs and five chain lengths give 450 samples of 30 trials each.
Payload is 24 KiB per slot. At F2/D3 it is 144 KiB. The three-page
case includes the drain. Local time is a single chain per page.
Joint time spans the first start to last finish divided by pages per
SM across both frames when F=2. The table gives D3/P1 medians in ns.

| Active SMs | Pages | Local F1 | Local F2 | Joint F1 | Joint F2 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1616 | 1856 | 1616 | 944 |
| 1 | 12 | 570.67 | 693.33 | 570.67 | 348 |
| 1 | 32 | 527.50 | 643 | 527.50 | 321.75 |
| 1 | 128 | 502.25 | 622.38 | 502.25 | 311.25 |
| 132 | 1 | 2816 | 4160 | 3088 | 2160 |
| 132 | 12 | 1216 | 2158.67 | 1322.67 | 1186.67 |
| 132 | 32 | 1101 | 1793 | 1170 | 944.5 |
| 132 | 128 | 858.5 | 1525.25 | 899.63 | 790.81 |

For 32 pages on all SMs the second frame lengthens the local chain by
63% yet improves joint throughput by 24%. With one active SM the joint
gain is 64%. These probes omit scheduling and epilogues. This is a
separate measurement for pricing follow-up, outside the shipped profile.

## Q11. Selection and pricing

### Calibration and cold start

An opening sampler used to call the ordinary chooser before the
dispatch and prologue groups existed. The calibration path now collects
independent measurements first, constructs a fixed admissible sampling
entry, then collects those two groups. The regular chooser still
requires the complete profile. [The cold experiment](results/cold6.jsonl.gz)
contains the 18 raw groups and validation with a different empty probe
cache. Both call modes passed at B=1,64,1024 on W1 and W5. Maximum
error over the 12 cases was 0.015625. The one-layer natural medians
were 154.848, 789.440, 1661.264 on W1 and 223.616, 759.488, 2391.856
on W5. This validates local calibration on one device class.

[Schedule v4](../../docs/schedule.md) and [schema 6](../../docs/calibration.md)
separate legal resource choices from service prices. A 64-column
panel pays one arrival per contributor and a fraction of the additional
final-store cost based on top-k plus shared. The estimator charges
this on active rows, outside split multiplication. It uses nominal k
for dropped inputs. Page service takes the largest of shape service,
stream demand and compute. Joint service replaces that term for the
measured K128, D2, P1 packed self-supplied token-128 case. None of the
ten selected K64 entries use that replacement. This limitation matters
when interpreting an improvement after the price revision.

The compile-time estimator combines expected active counts and mean
conditional occupancy for three demand distributions. The opening table
is chosen before counts. The device uses actual counts to look up the
expert strategy and form cuts. `RuntimeTables.cpp` still adds two
per-phase throughput estimates, a dependency approximation, one
residual unit and separate packing, combine and exit terms. It lacks
a resource-constrained event forecast for the last store. In particular,
it can misprice an overlapped term and miss an exposed gap. The per-key
largest modeled component in the release table is a model attribution.
An independent counter attribution is unavailable.

### Candidate coverage and sorting

[Forced measurements](results/grid.jsonl.gz) contain 444 valid trials
and 11 compile rejections. [Menu results](results/menus.csv) use the
ratio within each pair and include default with relative time one.
Top-1 counts an exact minimum. Regret is selected time divided by the
smallest measured time in that menu minus one, clipped at zero when
the selected entry wins. The best forced choice column is retained
even when default wins. The 3% band uses this regret. All 444 final
comparisons passed the drift rule.

| Study | Keys | Forced per key | Top-1 | Within 3% | Median regret | p90 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Router | 18 | 8 | 3 | 18 | 0.60% | 2.92% | 2.95% |
| Minimum × parts | 16 | 15 | 5 | 11 | 1.61% | 18.15% | 36.74% |
| Original tile menu | 15 | 4 | 6 | 10 | 0.07% | 10.36% | 11.23% |
| Held-out histograms | 24 | 6 | 6 | 16 | 0.94% | 15.90% | 22.87% |

For the [51 compiled entries](results/ranking.jsonl.gz), first-entry
ptxas ranged from 4.360 to 15.098 s and cubin size from 2376136 to
4486664 bytes. [Ordering](results/ranking.csv) agreed on 542 of 630
non-tied router pairs and 117 of 126 non-tied tile pairs, with 18
and 24 ties respectively. The internal prediction averages all three
pre-router scenarios. Ties retain default when it is first. The paired
tile's pricing proxy can tie the wide menu. The original tile submenu
covers all four admitted alternatives per key and excludes the later
patched probes. No exhaustive full-space ranking or estimate of losses
from early pruning is available.

### Lease granularity with overlap

Holding the selected layout and changing the minimum and max_parts
gave the following geometric means over W1/W5, uniform and zipf:1.2
at B=1,16,256,1024. The [raw cuts summary](results/sweep.csv) includes
actual maximum parts, lease count and moves. A larger upper limit need
not create an extra split.

| Minimum | 2 | 3 | 4 |
|---:|---:|---:|---:|
| 1 | 1.0052 | 0.9980 | 1.0065 |
| 2 | 1.0062 | 0.9613 | 0.9666 |
| 4 | 1.0210 | 0.9552 | 0.9349 |
| 7 | 0.9994 | 0.9350 | 0.9159 |
| 14 | 0.9262 | 0.8283 | 0.8030 |

At B=16 the best tested setting was 2/2 for W1 and 1/3 for W5.
All four default regrets exceeded 10%. W1 zipf:1.2 reached 36.74%
with 1568 leases in the winning plan. At B=1024 W1 selected plans
beat every forced alternative on both distributions. The data support
revisiting medium-input splitting. They provide little support for a
uniformly finer minimum.


### A conditional completion estimate

A separate [offline estimator](experiments/path/estimate.py) takes
838955 [logical leases](results/logical.jsonl.xz) over 300 keys.
These inputs contain the original owner, phase, bounds, part, block
geometry and device price. They exclude actual executors, migration
outcomes and measured start or end times. The estimator also receives
published counts, so it cannot make a decision before routing. Measured
layer times enter the analysis only after computing every prediction.

Each worker has two frame clocks, a serialized issue clock and a
separate collector clock. Issue takes the maximum of the free frame,
control availability, input availability and required hidden blocks.
The worker keeps original lease order within each projection. Shared
work may begin before counts. Device-predicted packing and opening
delay routed work. Chain times interpolate the independent K64
measurements in length and active SMs. Active SM count is the number
of distinct initial owners per projection. Shared work uses its lease
price. Split writes use the cold profile's reduction cells for live
64-column panels with the minimum cell for a short panel. The latest
part enables a single merge. Each w2 panel pays arrival plus expected
winner cost once. The prediction takes the last collector or compute
completion plus launch and departure.

[Matched GPU 0 evaluation](results/conditional.csv) uses the new arm
of the direct revision comparison. It is separate from the release
experiment on GPU 1.

| Estimate | Median absolute error | p90 | Max | Median signed error | Low predictions |
|---|---:|---:|---:|---:|---:|
| Compiled | 42.57% | 68.69% | 87.16% | −42.21% | 286/300 |
| Conditional event study | 20.55% | 33.76% | 41.00% | −12.15% | 210/300 |

The conditional estimate still missed W1 natural 1024 by 33.2%
(1095.46 vs 1640.34) and W5 by 29.8% (1658.63 vs 2361.78).
It omits transfer decisions, changing occupancy within a phase,
control retries and the capacity limit on completion records. It
assigns the merge clock to the final numbered part after checking all
part ends. An actual arrival can elect a different owner. Expected
winner time does not identify the actual last writer. More information
and different service data both contribute to the smaller error.
The study does not demonstrate a better compile-time ranking.

## Q12. Skew at fixed demand

[Held-out inputs](results/skew.csv) use seed 1373 and B=5,19,73,513.
The layer, hidden states, scores, binary and B stay fixed. The balanced
IDs rotate through experts. Either zero, half rounded down or all tokens
use a common set of k distinct experts. The strategy controls include
packed token-major, gathered token-major, three packed row widths,
and width-eight resident or outer for eligible counts. Acquisition,
migration and lease counts can vary. No point in the seven-way
comparison retained drift above 3%.

| B=513 | Concentrated rows | Pairs | Active experts | Peak | Leases | Moves | w13 end | w2 end | Last minus median worker | Plain µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W1 | 0 | 4104 | 128 | 33 | 2560 | 48 | 500.832 | 1142.336 | 444.000 | 1179.640 |
| W1 | 256 | 4104 | 128 | 273 | 2240 | 56 | 592.608 | 1276.864 | 420.992 | 1315.432 |
| W1 | 513 | 4104 | 8 | 513 | 2880 | 23 | 382.848 | 843.680 | 164.576 | 875.984 |
| W5 | 0 | 3078 | 64 | 49 | 4472 | 34 | 763.200 | 1529.728 | 568.672 | 1430.096 |
| W5 | 256 | 3078 | 64 | 281 | 4416 | 46 | 842.976 | 1750.432 | 588.416 | 1669.336 |
| W5 | 513 | 3078 | 6 | 513 | 4956 | 34 | 623.776 | 1433.088 | 333.504 | 1383.000 |

End and tail times come from the instrumented plan, which can take
longer than a plain invocation. A partially concentrated distribution
can retain every cold expert while also requiring deep hot chains.
At full concentration fewer experts remain and the tail contracts.
The default strategy stayed packed across all counts on these two
entries. For W5 balanced B=5 it took 552.208 vs 449.408 for resident.
W1 took 458.520 vs 395.632. These are single-layer stress trials.
They expose missed strategies without establishing a deployment
threshold. Changes in claims alone cannot show adaptive tile selection.

At natural B=1024, W1's last worker changed from 94 to 123. Tail
fell from 1956.864 to 542.464, transfers from 233 to 55 and w2 idle
rose from 66.0% to 71.4%. W5's last worker changed from 130 to 129.
Tail fell from 2669.312 to 648.448, transfers from 36 to 23 and w2
idle fell from 68.4% to 56.0%. The last eight winning combine completions
preceded the last notification by the following intervals in the
[final timing sample](results/final_detail.jsonl.gz).

| Workload | Latest | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W1 | 2.656 | 35.072 | 74.304 | 117.824 | 123.936 | 124.896 | 126.592 | 127.584 |
| W5 | 2.720 | 27.040 | 43.936 | 57.824 | 145.888 | 166.688 | 170.688 | 182.016 |

### D6 replay

The unchanged simulator consumes the measured per-chain intervals
and actual ownership from the same timing launch. Lease geometry comes
from the deterministic plan. It predicts the interval from the first
through last MMA. Each CSV includes each point's signed error and all
counterfactuals. Only points within ±15% enter the median time ratios.

| Layout | Eligible | Median absolute error, all | K-ready | Striped | Both | Scan 32 |
|---|---:|---:|---:|---:|---:|---:|
| [f7595b5](results/replay.csv) | 34/60 | 11.60% | 1.0004 | 0.9957 | 0.9989 | 1.0000 |
| [Final default](results/final_replay.csv) | 38/60 | 10.39% | 1.0001 | 1.0012 | 1.0036 | 1.0000 |
| [Final mixed](results/mixed_replay.csv) | 47/60 | 7.67% | 1.0000 | 0.9950 | 1.0030 | 1.0000 |

These within-sample perturbations are smaller than typical model error.
They do not justify changing the hidden publication scope. The replay
uses no independent migration policy. It cannot establish a causal
benefit from changing readiness or lookahead.


## Reuse, addresses and the two routing boundaries

`jq.prepare` keys a local artifact by canonical spec, schedule, queried
device, hashes of installed compiler and runtime inputs, target and
calibration files, Torch and CUDA version. A per-key file lock protects
temporary construction and atomic publication. Loading verifies the
integrity of manifest, runtime table, schedule and cubin. Device checks
remain in the Engine and loaded function. Read-only loading requires
the matching installed package. It does not invoke nvcc. Different
devices or schedules can require preparation. There is no service-time
compilation on a miss in read-only mode.

[Two processes](results/contracts.json) preparing the same new key took
17.306 and 17.303 seconds and published a single entry. A new reader
took 0.351 s. A changed schedule missed the key. A 131-SM artifact,
CC 8.0 artifact and excessive SMEM request all failed on the H800. The
SMEM diagnostic was only the CUDA invalid argument. Dropped IDs and
an empty prefix passed. Duplicate, below −1, out-of-range IDs and an
overlong prefix triggered detectable CUDA failures in separate processes.
A trapped context is discarded. These checks avoid per-call device to
host synchronization.

[Boundary trials](results/paths.csv) replay the exact IDs and weights
from each natural internal invocation into the independently compiled
external entry. All 152 rotated-layer comparisons over 75 keys were
bitwise identical. The maximum oracle error was 0.015625. The geometric
mean internal/external time was 1.0867 with no residual drift. W1 B=1
measured 150.264/144.043 and B=1024 measured 1626.164/1599.540.
External excludes its caller's routing. Differences can include static
layout and overlap. They are not isolated router times. [Graph edges](results/edges.csv)
vary device valid lengths at, just below and just above compressed
boundaries, including zero and capacity. All 59 padded-1024 trials
matched compact calls on output, IDs and weights. Inactive prefixes
were checked for zero outputs and scores and sentinel IDs.

[Runtime op checks](results/opcheck.json) passed the four PyTorch
checks for each real op including fake registration and dynamic AOT
dispatch. The internal op takes k explicitly for symbolic outputs.
Dynamic fullgraph compilation with an eager graph-module backend
used three graphs per op for general rows, one row and zero rows.
Changing only the device prefix caused no further specialization.
No graph break was allowed in this op test. Two live eager outputs
had separate addresses. A hundred graph replays per path recorded
zero new Torch allocator calls and zero bytes allocated after capture.
The existing output allocation remains. Weight pointers and TMA maps
are still initialized one at a time. One external/internal bind on W1
took 7.962/1.859 ms with the original source retained.

The [48-layer experiment](results/retention.json) loads all synthetic
W1 expert weights before binding. It releases the source gate/up
tensor after each call to `set_layer`, retaining the original contiguous
down tensor. The original weights occupied 57982058496 bytes (54 GiB).
The Engine added 327601664 Torch-allocated bytes, including a
327535240-byte workspace. Each binding peaked 805306368 bytes
(768 MiB) above the immediately preceding allocation. Net change after
release was zero for every layer. Total synchronized binding time was
87.943 ms. Reconstructing each original layer from its seed gave maximum
oracle error 0.0004883. A graph rotating through all 48 independent
B=1 inputs with common IDs and hidden values took 6.714 ms at median.
This measures a sequence of expert calls. It excludes attention, KV,
framework overhead and decode dependencies. Torch allocation omits
non-allocator driver resources. The real model peak remains unknown.

A mutex at host submission cannot order graph execution. Each
concurrent domain requires a separate Engine or explicit stream ordering.
The graph owns its output lifetime. Keep the Engine, mapped weights and
input storage alive across replays, and order runtime updates before
subsequent calls. Worker reload and sleep are unsupported by the plugin.
The independent-stream stress uses different Engines. It does not
establish independent cooperative residency for arbitrary concurrent
workloads.

## Installed framework evidence

### vLLM external experts

[Installation and serving](../../docs/serving.md) use the wheel built
from 8e0a91c in an isolated Python 3.10 environment with vLLM 0.11.0,
Torch 2.8.0 and Transformers 4.57.1. The plugin is off by default.
Set `JQ_VLLM=1` before starting the worker. Unset it and start a new
worker to disable. If general plugin discovery is filtered, include
`jacquard` in `VLLM_PLUGINS`. A prepared worker can require an exact
existing entry with `JQ_READ_ONLY=1`. Nothing was published or installed
into a baseline environment.

| Item | Pinned 3badf95 source | Installed 0.11.0 path |
|---|---|---|
| Registration | PluggableLayer / CustomOp OOT | `UnquantizedFusedMoEMethod.register_oot` by class name |
| Gate | Qwen3 block and runner | Qwen3MoeSparseMoeBlock gate before FusedMoE |
| Selection | MoERunner, router, RoutedExperts.forward_modular | `apply(layer,x,router_logits,top_k,renormalize,**kwargs)` calls `FusedMoE.select_experts` |
| Logical weights | Before native repacking | BF16 [E,2I,H] gate then up and [E,H,I] down at post-load |
| Result | Selected IDs and weights available on modular path | Weights first, then int32 IDs, then zero-expert result. Engine receives named arguments and returns [B,H] |

The installed version lacks RoutedExperts. The OOT quant method binds
the packed domain in its weight hook, skips native expert initialization
and requires every configured layer to have bound before execution.
The framework owns the gate and top-k. No second weighting or reduction
runs. The maximum batched-token setting sets the capacity. This path
treats every presented row as an independent executable row, including
framework graph padding. It does not translate arbitrary masks or
extract a shorter valid prefix from framework metadata. Standalone
valid-prefix graphs are tested separately.

[Installed smoke](results/vllm6.json) uses a local deterministic
two-layer Qwen3 MoE with H=2048, I=768, eight experts, top-2 and
capacity 64. Seeds are 381 for checkpoint generation and 731 for
vLLM. The actual loader, worker subprocess, eager and graph paths ran.
A single prepared cache entry served both layers. Both source gate/up
parameters were released. Both bound layers passed the original oracle
at 1,3,17,64 with maximum absolute error 0.0078125. The
[negative launches](results/reject.json) rejected FP16 and an empty
read-only cache. Calling the registration entry twice left CUDA
uninitialized. The disabled-discovery test imports neither Torch nor
vLLM in a clean process.

Four generation batches of sizes 1,3,2,1 ran six steps each with
seven requests and 42 output tokens. Nsight Systems correlated actual
GPU kernels with each batch. Expected expert launches are 4×6×2=48.

| Path | Top-k | JQ | JQ graph nodes | Native fused kernels | Native reductions |
|---|---:|---:|---:|---:|---:|
| Enabled | 48 | 48 | 44 | 0 | 0 |
| Disabled | 48 | 0 | 0 | 96 | 48 |

The JQ kernel median was 99.392 µs. One request in the batch of three
generated [125,9,0,110,65,238] versus native [125,9,0,238,125,238].
[Teacher-forced comparison](results/teacher.json) used fixed prefixes
of length 1,3,10 through 15. Maximum absolute gaps for MLP0, MLP1,
hidden and logits were 0.00390625, 0.0078125, 0.03125 and 0.01953125.
The last-position greedy choice agreed on eight of eight prefixes.
Six of 79 positions changed argmax. Per-layer oracle success does
not guarantee an identical generation trajectory.

### Block and multi-layer decode

[Block replay](results/block.csv) is per MLP invocation in the installed
model, rotating two layers twice per graph, including a common input
restore, five warmups and 50 samples per arm. Top-k IDs were identical.
The native synthetic shape logged an untuned configuration. This
comparison measures the installed default. It is outside E1.

| B | Native block | JQ block | JQ external only | Gate plus selection in JQ worker | Input restore |
|---:|---:|---:|---:|---:|---:|
| 1 | 38.844 | 103.376 | 89.864 | 11.992 | 2.848 |
| 3 | 47.232 | 125.596 | 111.356 | 12.024 | 2.880 |
| 17 | 70.996 | 168.444 | 153.932 | 12.400 | 2.904 |
| 64 | 72.328 | 262.656 | 249.748 | 13.016 | 2.748 |

[Backbone decode](results/decode_steps.csv) takes the first kernel
start through last kernel end for each complete two-layer CUDA graph
correlation ID with two top-k calls. Each batch has five such decode
steps after prefill. Both arms retain all events. Only 18 of 20
steps per arm had the same incoming token prefix in every request.
On that subset the native/JQ median spans were 156.127/294.126 at
B=1, 159.487/297.597 at B=2 and 167.487/328.926 at B=3. Nodes per
step fell from 45 to 37 while the median span over the comparable
steps grew from 156.959 to 295.854. This profiled sample excludes
CPU scheduling and sampling outside the graph.

### Loopback service

The [functional server](results/serve.json) and [streaming measurements](results/stream.csv)
use the installed OpenAI API and synthetic model. Streaming uses one
outstanding request, eight prompt tokens, six generated tokens,
greedy sampling, no prefix caching, five warmups and 50 requests per
process. Each process serves a fresh ABBA arm. All 400 measured requests
returned [125,9,107,125,106,90]. TTFT is request start to the first
SSE token. ITL pools adjacent token receipt gaps. TPOT is the mean
of five gaps per request. Throughput divides generated tokens by summed
request durations, including response completion.

| Attempt | Worker | Tokens/s | TTFT p50/p95 ms | ITL p50/p95 ms | TPOT p50/p95 ms |
|---|---|---:|---|---|---|
| First | Native | 780.58 | 3.213/3.396 | 0.852/1.056 | 0.870/0.930 |
| First | JQ | 711.78 | 3.301/3.554 | 1.008/1.135 | 0.999/1.072 |
| Retry | Native | 720.16 | 3.510/3.737 | 1.001/1.144 | 1.016/1.072 |
| Retry | JQ | 709.63 | 3.619/4.556 | 0.919/1.130 | 0.945/1.097 |

The retry retained substantial drift. Native arms alone ranged from
667.77 to 781.48 tokens/s. No stable service advantage is established.
Native/JQ model loading used 0.1779/0.1827 GiB. KV capacity was
8121328/8118752 tokens. Graph capture took 0.07 GiB on both.
No local real checkpoint was available. These service measurements
apply only to the two-layer synthetic configuration.

### Other frameworks

[The SGLang probe](results/sglang6.json) used source b1319a0 ahead
of the installed libraries. A temporary entry registers the backend
choice and runner before parsing and uses the official AROUND hook
on `create_moe_runner`. It verifies the selected core and absence of
a fused bypass. The CUDA method maps StandardDispatchOutput through
the existing external Engine into StandardCombineInput. A 17-row
BF16 layer passed the reference with maximum error 0.00000190735
and ten bitwise graph replays. Python 3.10, Torch 2.8 and FlashInfer
0.7.6.post1 are a limited import and dispatch test. The full pinned
dependency matrix and service worker remain open.

[TensorRT-LLM](results/trtllm.json) installed 0.21.0 with Torch 2.7.1
constructed its real CutlassFusedMoE and RenormalizeMoeRoutingMethod.
The test logits gave int32 IDs 7 and 6 and FP32 weights 0.73105854
and 0.26894143. Parameter shapes were [8,1536,2048] for w3_w1 and
[8,2048,768] for w2. There was no JQ launch. The source audit at
2bb7137 distinguishes Modeling V1 resolution and tactic selection,
family ordering, descriptor checks and construction from V2 and engine
plugins. [M9](../../docs/plan/todo_v4.md) records the remaining
factory, finalize, layout and deployment checks.

## Test results

[The clean build log](check.log) starts with 8e0a91c. All gates used
`scripts/check.sh`. There were zero failures and one optional Python skip
per gate. The missing `JQ_QWEN3_30B_A3B_PATH` accounts for that skip.
The final report gate used 8b4b4e0 with the decision evidence updated.
The test runner checks the build, lit, CUDA, Python, ruff and clang-format.
The new report drivers are linted and rebuilt separately.

| Commit | Change | lit | CUDA | Python passed |
|---|---|---:|---:|---:|
| 39f4d86 | Frozen baseline | 25 | 36 | 371 |
| 0c38ec9 | Opening, pack and invocation state | 25 | 36 | 371 |
| 27a04ae | Partial and combine | 25 | 36 | 371 |
| 6f355b2 | Reusable preparation and runtime ops | 25 | 36 | 373 |
| a48227c | vLLM plugin | 25 | 36 | 374 |
| e89d532 | Concurrent frame search | 25 | 36 | 374 |
| cdf6d75 | Transfer reduction | 25 | 36 | 374 |
| ce52bfa | Fixed calibration entry | 26 | 36 | 374 |
| f7595b5 | v4, routing intervals and borrowing | 26 | 36 | 375 |
| e803f22 | Verified page budgets | 26 | 36 | 375 |
| 58b72c5 | Concurrent service and tail probes | 26 | 36 | 375 |
| 238b602 | Completion tickets | 26 | 36 | 375 |
| 36e3eae | Schema 6 and prices | 26 | 36 | 375 |
| 8e0a91c | Concurrent replay stress | 26 | 36 | 376 |
| 8b4b4e0 | Serving and protocol documentation | 26 | 36 | 376 |
| This report | Measurements, drivers and decision evidence | 26 | 36 | 376 |

[Default admission](results/final_admit.jsonl.gz) verifies each output
using the original `tests/checks.py` tolerance and independently checks
router membership and weight bounds. All 608 layer invocations over
300 keys passed with maximum absolute error 0.015625 and had identical
repeated values. The [frozen control](results/bitwise.jsonl.gz)
compares the old plan with its explicit v4 equivalent, with borrowing
disabled and at most two parts. A total of 816,894 first-layer leases
matched on the recorded coordinates, owners, prices, strategy and cuts.
The [byte comparison](results/routing.jsonl.gz) observed zero changed
bytes across all 608 outputs including internal IDs and weights.

On the two default schedules, 102 of 152 natural layer calls changed
router form or split. All 29,742 tokens passed the router and weight
checks. Zero of 190,352 choice positions changed ID. Maximum absolute
weight difference was 0.000601113 and maximum output difference
0.0078125. These differences include changes in routing arithmetic
and expert partitioning. This test does not imply identical selection
near every possible tie.

[The integer reference](experiments/path/verify.py) checked the 838,955
logical descriptors in the full sample. Another [70 independent inputs](results/random.jsonl.xz)
exercised 149,268 descriptors on five shapes, including shared work,
dropped choices, arbitrary static loads, large bases and different
lease minima. Fourteen lengths span 1 to 1023. The uniform dataset key
selects the source activations. Seed 21101 supplies new unique IDs and
drops, with every choice dropped at length one. The device plan matched
the integer calculation and maximum output error was 0.015625.

[Poisoning](results/poison.jsonl.gz) changed inactive dense and gather
vectors to NaN or 1.0, invalidated old frame lease fields after release
and delayed consumers on every eighth key. All 108 cases and 1,080
replays matched bitwise. Plans contained 105,744 leases, 96,344 split
leases, 962 transfers and zero in-call mode changes. This is evidence
for snapshot lifetime across reuse. Production keeps padding initialization.
[Dropped routes](results/drops.jsonl.gz) tested W1 and W5 with 131
padded rows, eight prefixes, three patterns and five variants for
240 comparisons. The [48 production cases](results/memcheck.jsonl.gz)
under CUDA memcheck reported [zero errors](results/memcheck.log).
No race or cache behavior is inferred from memcheck.

The two-stream test in `tests/e2e/test_cuda_graph.py` rotates device
prefixes 17, 0, 1, 16 and 3 and varies the route, with two separately
bound Engines. It checks 1,000 eager calls and 1,000 replays per stream
against expected bytes. `test_plan_matrix.py` checks issue and completion
ledgers on repeated invocations. `test_lease_table.cu` starts the epoch
at UINT32_MAX−2, replays 1,000 times and requires epoch 998. The CUDA
suite also exercises bootstrap, controller races, last arrival, page
drain and route selection. Several existing test cases were extended
in place.

### Source and assembly audit

The [source search](results/source-audit.txt) found no H800, H100,
literal 132 or 131, 3.35e12, resetLastCTA or exact old active-frame
assignment in the specified production trees. The output lists
remaining constraints and the loaded Engine checks. The architecture
path still explicitly targets sm90a, including the production sampler.
Measured profile filenames identify a local device. The automatic
frame loop retains a group for a mixed layout. The resident reserve
and P=1..2 constraint remain in Capabilities. Token-major now uses
active partials, parallel combine arrivals and bounded spare-warp
work. Generation state selects the counter bank. The old schema
converter exists only in the frozen comparison driver.

On 8e0a91c the [observer audit](experiments/audit/audit.py) removed
disabled trace and timing blocks from private copies of generated code
and jq-lib. Keeping compile options, input IR and schedule fixed, the
default, mixed and pair32 production builds matched all 95,681, 164,993
and 125,025 compared disassembly lines respectively, including encoded
instructions. The test retains production polling timers. It compares
only same-revision disabled observers. Diagnostic buffers in separately
enabled launches and outputs of different optimization revisions were
outside that equality check.

[Tawa section III](https://arxiv.org/abs/2510.14719) places consumption
after the final asynchronous read. In the pinned
[backend](https://github.com/triton-lang/triton/blob/ff67854c6872af6cdf41c59fd413fb4012e6b194/third_party/nvidia/backend/compiler.py#L287-L309)
the specialization branch runs group assignment and propagation,
aref canonicalization, TMEM insertion, aref insertion, splitting,
Blackwell FA, asynchronous operations, optimization, indexing and
depth. The optional Hopper math loop pipeline precedes lowering.
Jacquard retains physical slot history through ownership changes,
and verifies local page extents and barrier budgets. Its dynamic
execution uses capability masks. It has no Triton compilation dependency.

## Decisions

The following table is shared with [the design](../../docs/design.md#m52-decisions).
Rows citing report sections refer to the experiment drivers in this commit.

| Where | Options | Choice | Evidence | Impact | Commit |
|---|---|---|---|---|---|
| Bootstrap and opening | General solve or conditional closed form | Verify equal bases, solve the two segments directly, retain the general solver for explicit tables | Core bootstrap median 24.224 to 10.496 µs in the opening package, integer reference in test_bootstrap | Same worker order, cuts and price axes | 0c38ec9 |
| Invocation state | Per-counter tags or alternating banks | Distribute next-bank clearing with independent selector | Core exit lag 47.232 to 10.272 µs, wrap and replay stress. Restricted tags later cost 1.020× double-bank time | Twice the event storage, no per-event generation CAS | 0c38ec9 |
| Partial and combine | Keep winner accumulator or reread all ordered parts | Compact active coordinates, reread all parts and submit independent panel arrivals per lane | The register-retaining prototype spilled. The package moved the 48-point cumulative ratio from 1.056 to 1.839 | One extra winner read, deterministic summation | 27a04ae |
| Engine and vLLM | New launcher, model alias or OOT method | Reuse current-stream ops and bind all compatible layers to a worker domain | 48 of 48 expert launches, one generation divergence | External routing only in the framework | 6f355b2, a48227c |
| Frames and roles | Reserve one group universally or prove supply per layout | Permit full self supply and bounded short claims | Matched frame contrast 1.319×, borrowing alone 0.995× at f7595b5 | No claim of speed from borrowing alone | e89d532, f7595b5 |
| Transfer selection | Read every ring or check after reduction | Restrict early filtering to progress and horizon, validate the selected pair | Core cumulative 2.322 to 2.348×, migration results vary by input | Preserves one dedicated controller and serialized CAS order | cdf6d75 |
| Opening and cost model | Require old profile or sample a fixed verified kernel | Collect independent probes first, permit only the two dependent groups to be absent in sampling, choose router by valid length | Empty-cache 18-group collection and 12 oracle points | Schema 6 and schedule 4 require regeneration | ce52bfa, f7595b5, 58b72c5, 36e3eae |
| Page reuse | Literal emitter constants or verified attributes | Check physical page and barrier budgets in Warp and emit them | Invalid phase rejected, production SASS comparison in the audit | Preserves pool phase ownership | e803f22 |
| Sum ownership | Retain frame or reserve independent completion | Ordered ticket ring and immutable queue snapshots | Paired 48-point 1.044×, W4 natural B=1024 0.968× | F+1 records, retirement remains ordered | 238b602 |
| Local selection | Two-entry decode cache, parallel preview or elected traversal | Keep elected traversal and the authoritative ownership CAS | Cache took 1.001× and preview took 1.067× the reference time over 16 paired keys | Avoid a second traversal while retaining per-block readiness | M5.2 report, Q2 |
| Output counters | Tagged common arrivals, 64 or 128 columns, one or two tokens | Keep the single-token 64-column protocol across runtime menus | Tagged control took 1.020×, wide alone took 0.980× in a restricted token-major test | A wider panel still needs admission rules for narrow handlers | M5.2 report, Q4 |
| Resident reserve | Unrestricted runtime strategy or packed-only entry | Keep the general reserve and measure the restricted alternative separately | Dense F2/D4/P2 with zero prime gave 1.033× on 16 external keys | A production packed-only entry must prohibit later resident updates | M5.2 report, Q9 |
| Hot shapes | Shared weight with row or transposed groups, or unpaired chains | Retain the existing production families | Transposed pair beat the row pair by 1.602× and lost to default on every tested key | The isolated specialization stays outside the registry | M5.2 report, Q10 |
| Completion forecast | Pre-route demand or post-count original-owner event replay | Evaluate the latter offline using K64 service measurements | Conditional median absolute error 20.55% versus compiled 42.57% on GPU 0 | Counts and original ownership are unavailable at compile time | M5.2 report, Q11 |
| Output ownership | Preallocated shared output or independently allocated Torch outputs | Preserve independently held outputs and captured graph storage | Both runtime ops had zero allocator calls over 100 replays | Concurrent execution needs separate domains or ordered streams | 6f355b2, 8e0a91c |

## Coverage and deviations

| Package | Status and implemented scope | Remaining evidence or limitation |
|---|---|---|
| WP0 | Measured. Clean control, 48 core and 12 pressure points, five launch types and fixed-address deletion probes | Q1 and Q2 retain different order and buffer contents between the static replay and production. The probe excludes W5 shared and full control. |
| WP1 | Partial. Warp pool verifier, physical phases and credits, emitted budgets, cold sampling, v4 and schema 6 migration | No complete typed producer and last-reader graph through all dialects. Global readiness, lease and final output order rely partly on jq-lib invariants and runtime validation. Negative lit coverage is strongest for local pools. |
| WP2 | Implemented. Q5 and Q7 use equal-base closed form, general integer solver, contiguous pack and alternating banks | No universal fast path through the issue CAS. The tagged control covers selected counters. The entry comparison includes different prefix resources. |
| WP3 | Partial. Q2 uses first-coordinate reuse, separate readiness checks, transaction probes and ownership tests | The elected cursor still performs serial traversal. The cache and preview probes failed to improve it. Full lane-wise candidate reduction and per-instruction fence counts remain open. The randomized predicate test excludes concurrent publication. |
| WP4 | Implemented at 64 columns. Q3 and Q4 include compact partials, ballot arrivals, independent tickets, ordered drain and delayed sums | Larger panels, shared counters across tokens and tags are restricted experiments. General handler menus can cover fewer rows. Wider updates need a common event domain and verifier. |
| WP5 | Partial. Q1 and Q9 have concurrent self supply, mixed groups, bounded claims, pair exclusion, masks and cap checks | No continuous independent claim rounds for MMA groups. Long delegated feeds can wait on empty slots. No wider asymmetric pair admitted. The full-kernel spill results exclude higher caps. |
| WP6 | Partial. Q6 and Q8 select an interval by effective length and rank sources before checking credits | Transfer decisions lack a joint forecast of both tails and receiver readiness. Serialized receipt publication remains. No complete counterfactual for each move. |
| WP7 | Measured. Q9 and Q10 cover service surfaces, depth, hot pairs and cuts | Packed-only D4, P0 and P3 and transposed pairs remain experimental. The small external benefit of a restricted layout does not resolve legality under arbitrary strategy updates. |
| WP8 | Partial. Q11 has schema 6, v4, measured opening, service and panel prices, independent cold start and submenu ranking | The production model lacks the conditional event study, K64 concurrent coverage and complete pruning error. Full per-group uncertainty and interpolation metadata remain incomplete. |
| WP9 | Implemented on H800. Atomic cache publication, both runtime interfaces, symbolic shapes, graph and stream stress | Individual TMA bindings remain. No second model of compatible device, guaranteed overlapping grids, automatic graph invalidation on reload or cross-process handle transfer was tested. |
| WP10 | Installed vLLM external smoke, SGLang dispatch and graph probe, TensorRT-LLM construction | Only vLLM external was installed as a service plugin. Internal is independent. No real checkpoint was available. M9 records the remaining hooks, pinned versions and tests. |
| WP11 | Clean build, all 300 release and revision pairs, D1–D4 and D6–D11 studies, Q12 holdouts and service trials | No instruction-cache attribution or new D5 menu family. External drift, unmatched variants and the limitations below constrain the conclusions. |

The [progress argument](../../docs/design.md#progress-argument) assumes
a resident cooperative grid, fair scheduling, eventual completion of
submitted transfers and fair short locks. The simultaneous claim
experiment uses a bounded opportunity per spare warp. Independent
claiming would require safe handoff of the long supplier or an
independent executor. The measured fixed masks are explicit controls.
No calibration search established an optimal fixed assignment. The
factorial subset covers 16 external points. Initial cuts, actual
work ownership, in-call mode changes and physical warp activities are
different variables. The tested routes give no general speed claim
for dynamic borrowing or migration.

The timing additions are scratch edits in [control](experiments/control/contention.py),
[router](experiments/router/substeps.py) and [page waits](experiments/page_wait/segments.py).
The archives preserve per-launch observations or sufficient statistics
for the reported summaries. The full device buffers, uncompressed
timelines and compiler scratch files exceed the report budget. Recreate
them from the drivers for a different reduction. Per-event loss and
cycle-level ownership across all launches are incomplete. Several
stress drivers use an external timeout. The debug build exports worker
records and a device timeout, but there is no universal external
watchdog that saves all queue and generation state after a hang.
No hang was observed in the reported completed runs.

The price calibration, seed 1373 skew study and seed 919 main comparison
serve different purposes. Most forced submenus use the same seed as
the release. They measure paired sensitivity and cannot provide an
independent fit-and-test claim. Detailed diagnostics sample the core
or a named subset. W4 and W2 overlap studies include changes in
concurrency or supply when resource-matched alternatives were
unavailable. Physical DRAM traffic, cache behavior and hardware
utilization remain unmeasured because profiler counters were denied.
The experiments instead use effective bytes, CUDA events, global
timestamps, graph nodes and forced same-device contrasts.

The tested H800s share one device class. The different-resource tests
reject incompatible artifacts. **A second device model is untested.**
The vLLM smoke uses the installed 0.11.0 path. The pinned upstream
modular path has only source review. The plugin handles the presented
rows as a complete batch and requires all of them to be legal. A
non-prefix mask or an unknown padding convention requires a different
adapter. The small-model serving results cannot establish checkpoint
correctness, available KV capacity or sustained production throughput.

## Open issues for the next iteration

1. Reconcile the sustained interval with the page and issue clocks.
   W1 natural 1024 still takes 1643.044 µs against 502.152. W4 natural
   1024 takes 7323.300 against 1659.764. Test a K64 service surface in
   the actual chooser, retaining an independent demand holdout and all
   rejection reasons. Separate sustained underpricing from final-worker
   and collector delay.
2. Investigate the control work that remains after two active frames.
   Test the competing fixed capability masks with full supply guarantees.
   Track receiver-ready time and last-store ownership before changing
   migration policy. Preserve the single controller and both price axes.
3. For small inputs, measure the gap from the first successful issue
   through execution and the residual exit path. Include all startup
   and cleanup work in the layer interval. Validate a restricted
   packed-only entry through the complete runtime update verifier.
4. Reproduce the diverged vLLM token under identical preceding IDs.
   Compare gate logits, order, BF16 slot rounding and final logits
   against the native block. Require real checkpoint and second-device
   trials before recommending the plugin for production latency.
