# M4 report

## Summary

M4 adds cluster launches, ordered handoff within a CTA, across a cluster and through global memory, and two kinds of static prefix. All 85 [forced repeatability cases](results/e3_determinism.json) passed. The device profile has nine measured groups. The full clean gate passed with one optional checkpoint skip. The [default Qwen3 medians](results/e1_mechanisms.json) were 58.81 µs at one token and 2749.19 µs at 1,024 tokens. The default median was below the M3 observation at all 11 measured sizes. Forced cuts and ring prefixes increased latency. On the [single-token uniform trace](results/e4_balance.json), enabling all cuts changed peak-to-mean busy time from 1.074 to 1.619. M5 will choose configurations using cost and load.

## Implemented items

| TODO v3 | Prompt | Implementation | Status | Commits |
|---|---|---|---|---|
| M4.1 | 3.3, 9.1 | Resident launch at the requested cluster size, PDL, logical ranks and graph capture | done | 4305f1a, ddc8d8d |
| M4.2 | 9.2 | Page cuts, snapping and ordered final-owner partials on both projections | done | 1354a3d, cdb4f7c, 1c6d23b |
| M4.3 | 9.3, 11 | Three state transfer paths. Suspend and resume are explicitly deferred by §9.3. | done | bf7e713, 1354a3d, 1c6d23b |
| M4.4 | 10.1 | Weight hints and both reuse orders, activation hint control | done | 7e734d3, 07858d3, c3384da, 039fc8f |
| M4.5 | 10.2 | Static tables for hinted prefetch, staged pages and inactive release | done | 7e734d3, 07858d3, 1c6d23b |
| M4.6 | 10.3 | Per-bucket functions and manifest retained from M3, with checked launch geometry | done | 4305f1a |
| M4.7 | 3.4, 4 | Five new cost groups in the compiler and measured H800 profile | done | f1badd7, 9668018 |
| M4.8 | 12 | Prune unverified options before the expected warp-sync registry rejection | done | cdb4f7c, ddc8d8d |
| M4.9 | 13 | Library, lit, graph, mechanism and deterministic repeat tests | done | bf7e713, 1354a3d, 7e734d3, ddc8d8d, 1c6d23b |
| Experiments | 14–16 | Experiment reproducibility, design, measurements and this report | done | 9668018, c3384da, 039fc8f |

## Decisions

- M4-D01 cluster.size and launch attributes
  - Where: §§3.3, 9.1 and 10.4, policy.yaml, ObjectLowering.cpp and runtime/csrc
  - Options: Use a compiled-in shape or one launch config for both occupancy checks and execution. Choose one or two CTAs by default.
  - Choice: Use the launch attribute with size two. Take resident cluster count from the device snapshot. Check the actual loaded function with the same attributes, threads and shared bytes. Keep physical SM count separate from grid size.
  - Evidence: M2 K1–K4 measured full coverage at two and demonstrated cooperative launch with PDL. test_cuda_graph exercises the attribute tuple.
  - Impact: M5 must replace the cluster policy. The rank is the cluster index times cluster size plus the intra-cluster rank.
  - Commit: 4305f1a

- M4-D02 State transfer lifetime
  - Where: §§9.2–9.3, lib/jq/l1/state_transfer.cuh and docs/plan/todo_v3.md
  - Options: Reserve a local slot per sender or grant senders access in order.
  - Choice: Grant credit for one receiving slot per worker. Use a fresh global slot per sender. Defer local suspend and resume and omit mid-kernel register changes.
  - Evidence: test_state_transfer repeated bit comparisons across all three scopes. No config requests other register allocations within a kernel.
  - Impact: M5 should revisit local suspension only with a consumer.
  - Commit: bf7e713

- M4-D03 Stable page boundaries
  - Where: §§9.2 and 11, plan_lines.cuh and partial.cuh
  - Options: Allow independent thresholds to cross or take the monotone envelope. Store peer lists or reconstruct them from boundaries.
  - Choice: Take the prefix maximum of snapped CTA boundaries with separate maxima for intra-cluster and inter-cluster edges. Clamp WG edges inside the CTA interval. Reconstruct nonempty peers and reduce in increasing page order after the owner's own fragment.
  - Evidence: test_plan_lines compares page coverage on all distributions. test_partial uses a cancellation case that distinguishes the order. The scratch test initially misaligned its float4 slot and passed after 16-byte alignment.
  - Impact: M5 replaces the equal division and fixed Q16 thresholds. The ordering invariant remains.
  - Commit: 1354a3d

- M4-D04 fixup.sigma_cta
  - Where: §§9.2 and 10.4, policy.yaml and ObjectLowering.cpp
  - Options: Split within CTA by default or preserve unsplit work.
  - Choice: Use 1 in units of a row, with strict less-than snapping.
  - Evidence: No measurement. This preserves M3 owner geometry unless cuts are requested.
  - Impact: M5 replaces the CTA threshold.
  - Commit: cdb4f7c

- M4-D05 fixup.sigma_cluster
  - Where: §§9.2 and 10.4, policy.yaml
  - Options: Enable remote handoff for the default two-CTA cluster or require an override.
  - Choice: Use 1. A value of zero leaves any page boundary unchanged.
  - Evidence: No measurement. This isolates the default cluster launch from the transfer cost.
  - Impact: M5 replaces cluster snapping.
  - Commit: cdb4f7c

- M4-D06 fixup.sigma_global
  - Where: §§9.2 and 10.4, policy.yaml
  - Options: Start with partial rows or align to complete rows.
  - Choice: Use 1. All three thresholds accept floats in [0,1] and lower to Q16 for integer device planning.
  - Evidence: No measurement. Thresholds above half snap all cuts including ties.
  - Impact: M5 replaces GPU snapping.
  - Commit: cdb4f7c

- M4-D07 fixup.push_max_bytes
  - Where: §§9.2 and 10.4, policy.yaml and partial.cuh
  - Options: Allow the largest tile or cap at an intermediate size from P4.
  - Choice: Start at 8192 bytes. Only the final worker in the CTA directly preceding the owner CTA can push remotely. Additional senders use independent global slots.
  - Evidence: M2 K11 includes 8 KiB. Forced trace and test_state_transfer distinguish the scopes. No optimality claim.
  - Impact: M5 should cost individual senders.
  - Commit: cdb4f7c

- M4-D08 Cut storage and activation consumers
  - Where: §§6.3 and 9.2, Geometry.h, ObjectLowering.cpp and WarpToSched.cpp
  - Options: Pair adjacent activation consumers or keep private rings. Allocate slots per edge or per worker.
  - Choice: Use private activation rings for unequal page intervals. Cap receiving storage at half the CTA budget and choose the largest fitting power of two subject to register constraints. Use one receiver slot per WG and one global fragment per worker per projection. Trace one sending leader per move.
  - Evidence: test_partial, test_plan_lines and forced trace on Qwen3. Sharing a ring across workers with unequal page intervals would release unconsumed slots.
  - Impact: M5 must include receiver storage and variant changes in comparisons.
  - Commit: cdb4f7c

- M4-D09 Prefix ownership and transfer
  - Where: §§9.2 and 10.2, plan_lines.cuh and partial.cuh
  - Options: Use blocking local credits between static owners and dynamic consumers or independent publication per expert.
  - Choice: Remove P pages from the first row of each active expert before partitioning. Map compressed coordinates with per-expert endpoints. Publish a prefix fragment to an independent global slot and add it before all regular senders. Inactive experts consume a DROP.
  - Evidence: test_plan_lines reconstructs the compressed temporal order and inactive assignment. Static owners can be in cyclic order relative to consumers. A blocking send before regular commands could deadlock.
  - Impact: M5 must account for publication cost and revisit local prefix handoff.
  - Commit: 7e734d3

- M4-D10 sharing.order
  - Where: §10.1, policy.yaml and PlanLines
  - Options: Spatial or temporal reuse per bucket.
  - Choice: Default to spatial to preserve the original ordering. Accept one entry per bucket as well. Within paired activation groups, temporal order traverses token blocks within a row pair. Weight fills use evict_last for reused experts and the prefetched first row, otherwise evict_first.
  - Evidence: test_plan_lines checks the temporal page order. M2 K17 measured L2 hints on weight streams. No measurement establishes a preferred activation hint, so activation gathers retain their default.
  - Impact: M5 replaces the fixed order and should measure activation reuse.
  - Commit: 07858d3

- M4-D11 prefix.pages
  - Where: §10.2, policy.yaml and RoleLoops.h
  - Options: No prefetch or a positive page count.
  - Choice: Use zero. Positive counts assign W13 experts round-robin with one strided prefetch per weight row for the L2 form.
  - Evidence: No measurement. With sparse routing, static pages also cover inactive experts. E1 separately measures the cost.
  - Impact: M5 selects the length.
  - Commit: 07858d3

- M4-D12 prefix.ring
  - Where: §10.2, policy.yaml and Geometry.h
  - Options: Enable by default or require an explicit positive page count and ring request.
  - Choice: Default to false. Reserve separate static ring slots per CTA so that router and shared work never wait on unresolved prefix occupancy. Prepartition expert assignments between the compute WGs. Require a nonempty W13 suffix. A slot is released by either the owner of a prefix command or DROP.
  - Evidence: Forced skew execution and test_plan_lines. Shared memory accounts for all slots including inactive assignments.
  - Impact: M5 must include reserved bytes and prefix transfer cost.
  - Commit: 07858d3

- M4-D13 Calibration grid and timing boundaries
  - Where: §4, bench/calibrate and CostModel.cpp
  - Options: Use nominal delays or bin measured issue-to-issue ages. Use sender start or last contribution for reduction.
  - Choice: Use 30 repetitions, five cache treatments and seven age bins from 0 to 200 microseconds. Reverse the second traversal to sample short ages on large sets. Reduce each repetition before computing percentiles. Use last contribution to completion for reduction and secondary entry minus primary end for PDL.
  - Evidence: P7 records both issue times and the initial scan duration. A forward traversal of 16 MiB can itself exceed a requested short delay. TestCostModel checks all six queries.
  - Impact: M5 must price these timing boundaries consistently. Cache hit classifications use the midpoint of two latency baselines.
  - Commit: f1badd7

- M4-D14 Forced mechanism coverage
  - Where: §§12–13, tests/e2e/test_mechanisms.py and tests/lit
  - Options: Compile the entire Cartesian product or force each path in a matrix across all distributions.
  - Choice: Use five configurations for both synthetic internal distributions and the five external Qwen3 distributions. Include both large buckets. Require explicit move and DROP trace evidence at B=1. Check order and repeatability on every case. Keep the complete suite in check.sh.
  - Evidence: The 85 cases passed as an isolated suite in less than two minutes. The negative target test checks both the pruned menu and registry error.
  - Impact: Keep path evidence when M5 replaces manual policies.
  - Commit: ddc8d8d

- M4-D15 Ordered prefix handoff supersedes M4-D07 and M4-D09
  - Where: §9.2 and §10.2, plan_lines.cuh, partial.cuh and RoleLoops.h
  - Options: Publish all seeds first through global slots or interleave active seeds by expert.
  - Choice: Emit a seed immediately before ordinary work on its expert. Inactive entries DROP. Use the same scope rule for seeds and ordinary fragments with one remote sender per owner. Choose the last nonempty remote interval if no seed uses that slot. A self transfer does not wait on itself.
  - Evidence: test_plan_lines compares seed recipients to observed owners. Scratch trace and reference checks passed for skewed Qwen3 with temporal order, ring prefixes and simultaneous cuts at valid counts 1, 7, 64 and 1000.
  - Impact: M5 must preserve a common order for blocking transfers.
  - Commit: 1c6d23b

- M4-D16 Matched mechanism comparisons
  - Where: §§10.1 and 15.3, reports/m4/experiments
  - Options: Compare complete configurations only or include a control for each mechanism and isolate the activation cache hint.
  - Choice: Measure natural routes for the sweep. Add repeated external experts for order. Compare activation hints in ABBA order using a temporary include overlay, leaving jq-lib unchanged. Reuse the exact clean-gate test outcomes for determinism. Measure 20 traced launches per balance point.
  - Evidence: The all-same distribution guarantees repeated pages in both large buckets. Measurement-only scripts avoid checking product outputs.
  - Impact: Retain both distributions and control points for M5.
  - Commit: c3384da

- M4-D17 Cost comparison boundaries
  - Where: §15.3 E2, experiments/e2_costs
  - Options: Time a whole MoE or use separate samples of P4, P5 and P7 with explicit model queries.
  - Choice: Use jq-test-cost-model for estimates. For hinted prefixes, combine the predicted hit fraction at the mean in-range page age with the two first-page estimates. Record the hint issue span separately.
  - Evidence: The model predicts hit probability. It has no independent hint issue term. Comparing the read after the hint is possible within the existing interface.
  - Impact: M5 needs an issue cost and a model for concurrent traffic.
  - Commit: c3384da

- M4-D18 Activation caching at the gather boundary
  - Where: §10.1, lib/jq/l2/mem/gather_rows.cuh and docs/design.md
  - Options: Use cp.async with its default policy or issue the same gather with evict-last.
  - Choice: Keep ordinary cp.async on activations. Require a consistent improvement across the sampled sizes to apply one hint globally.
  - Evidence: M4 E1, results/e1_activation.json. The two-run means of graph medians, default/hinted microseconds at B=1,64,1024, were 56.15/55.64, 1177.19/1224.18, 2737.76/2770.51. The paired order controls some timing drift. This run uses two layers and three buckets.
  - Impact: M5 may revisit per-bucket hints. Weight cache policy is independent.
  - Commit: 039fc8f

## Deviations

- §14 items 29 and 35. Manifest, launch attributes and logical rank form one ABI change. They land together to keep every intermediate revision executable. M3-D25 and M3-D39 already selected and loaded one function per bucket. Section 10.3 needs no additional function split.

- §9.3 supersedes the local suspend and resume entry of TODO v3. The tracked copy has one annotation under M4.3 as requested. See M4-D02.

- §9.2. M4-D08 bounds the receiver width in addition to the register cap. Cut and uncut runs can have different variants and ring sizes. M4-D07 reserves the remote slot for the preceding CTA's final worker. If that worker is empty an earlier sender in the cluster uses a global slot.

- §§9.2 and 10.2. Prefix fragments always use the global transfer mechanism, including cases where the destination is nearby. Static assignments can form cycles. M4-D09 keeps credit-based local and remote sends for the ordered line only.

- §§5.3 and 10.2. The tile menu lists eligible channels, orders and prefix forms as typed axes on each routed contract. Exact capacity depends on the bucket and page choice and is checked during object lowering. M4-D12 requires P to leave at least one dynamic page for the owner and uses a dedicated prefix ring.

- §4.2. The retention collector uses a reverse traversal and nearest age bins to give large sets short-age observations. Zero denotes the shortest bin, not an instantaneous re-read. See M4-D13. A scratch collection retained expanded samples beyond the report size limit. The collector now persists latency and age distributions, sample counts and per-bin percentiles.

- The routing restrictions described above under M4-D07 and M4-D09 applied to intermediate commits. M4-D15 resolves both. Each expert has separate prefix signals and shares the receiver payload slot with its ordinary fragments. This additional change follows the forced matrix in §14.

- §15.3 E2. The prefetch comparison uses the second reader as the prediction boundary. The independent issue time is measured without a ratio because §4.1 specifies no issue-time query. See M4-D17. P5 slots measure the fixed-order global reduction primitive. A complete split projection also includes command and ownership overhead.

- §1.4. The M4-D13 hash temporarily pointed to the following data commit because the collector and the profile were committed separately. This report and docs/design.md resolve it to f1badd7, which contains the original decision.
- §7.5. Handler-level register attribution has the same compiler limitation recorded for M3 E4. This report includes the whole-entry allocation, spill totals and approximate inline-frame detail in the resource file.
- §15.3 E3 uses the clean run's full forced matrix as the source of bitwise comparisons, respecting the single-verification rule. The experiment extracts those outcomes without running another correctness oracle.

## Commit checks

| Commit | Commit date and subject | scripts/check.sh | Time (s) |
|---|---|---|---:|
| 4305f1a | 2026-12-14 13:37:10 +0800 [runtime] launch resident clusters with checked bucket geometry | passed | 136 |
| bf7e713 | 2026-12-14 13:40:44 +0800 [lib] add synchronized state transfer across three scopes | passed | 132 |
| 1354a3d | 2026-12-14 13:43:15 +0800 [lib] partition routed lines at pages and reduce ordered fragments | passed | 134 |
| cdb4f7c | 2026-12-14 13:47:24 +0800 [compiler] lower page cuts and select ordered transfer scopes | passed | 140 |
| 7e734d3 | 2026-12-14 13:50:21 +0800 [lib] compact prefetched pages and plan temporal reuse | passed | 146 |
| 07858d3 | 2026-12-14 13:52:46 +0800 [compiler] emit static prefixes and ordered weight reuse | passed | 140 |
| f1badd7 | 2026-12-14 13:55:18 +0800 [bench] calibrate transfers, reuse, reduction and launch costs | passed | 133 |
| 9668018 | 2026-12-14 13:57:40 +0800 [bench] record five measured calibration groups on the target GPU | passed | 125 |
| ddc8d8d | 2026-12-14 14:01:36 +0800 [tests] verify forced transfers, prefixes and target exclusions | passed | 231 |
| 1c6d23b | 2026-12-14 14:05:39 +0800 [lib] order prefix handoffs by expert across transfer scopes | passed | 239 |
| c3384da | 2026-12-14 14:09:17 +0800 [reports] add reproducible M4 mechanism experiments | passed | 215 |
| 039fc8f | 2026-12-14 14:13:54 +0800 [docs] describe cluster execution, transfers and calibration | passed | 239 |
| Report | This report commit | See the commit body for the gate outcome and elapsed seconds | see body |

The first commit attempt after the successful 7e734d3 check encountered a transient Git index lock. The staged paths matched the tested snapshot when Git retried. No source changed between the check and the commit.

## Self-checks

- The ordered Git log and the gate records above agree for 12 pre-report commits. Each recorded duration is wall time. See M3-D01 for the final report row.
- The section 16 device-constant expression had no matches under compiler, runtime or lib. The only Calibration.h references are in CostModel.cpp and AttachSpecs.cpp.
- The eight removed identifiers had no matches in compiler, runtime, lib, python, tests, bench, specs or the current design. Historical reports and the original plans were excluded.
- No C7509 or C7510 appeared in the clean log. The driver also rejects these codes when compiling any kernel.
- A recursive audit of §3.1 capabilities, shared-memory and thread limits found provenance for sm120a 26/26, sm90a 26/26 entries. The six unverified entries on sm120a are both cluster limits, DSMEM, st.async, remote arrival and PDL. Multicast is documented false. Both device-pass macro checks passed.
- lit uses synthetic calibration. Renaming the installed matching JSON during an isolated compile raised CompileError with `PYTHONPATH=bench python -m jqcalibrate --device 0 --groups stream,sync,step,dispatch --out calibration/nvidia-h800-cc90-sm132-mem2619.json`. The file was restored in a finally block.
- The decision records match docs/design.md and point to the introducing commits. Deviations and the M5 list follow the priority rules. The plan matches the original. The TODO has only the §9.3 annotation under M4.3. `cmp AGENTS.md CLAUDE.md` succeeded.
- The clean log and environment identify 039fc8f582adfd1d8702468f2b1c89cf00b3c419. All 11 JSON results are stamped clean and total 1,178,006 bytes. None exceeds 5 MiB. Reproduction uses an output directory outside the checkout until measurement ends.

## Test results

[check.log](check.log) begins with `039fc8f582adfd1d8702468f2b1c89cf00b3c419`. A clean build after removing build/ took 310 s. PYTEST_ADDOPTS=-rA exposes individual outcomes. The full gate fits within 30 minutes, so there is no separate check_full.sh.

| Suite | Passed | Failed | Skipped |
|---|---:|---:|---:|
| lit | 26 | 0 | 0 |
| CTest | 24 | 0 | 0 |
| pytest tests/python | 32 | 0 | 0 |
| pytest tests/e2e | 152 | 0 | 1 |

The only skip is the optional checkpoint because JQ_QWEN3_30B_A3B_PATH was unset. Ruff and clang-format passed.

## Experiments

The drivers run from the repository root with `PYTHONPATH=bench`. To keep the tree clean, set `JQ_RESULTS` to an empty directory outside the checkout until all measurement runs have finished. The log extractor also accepts `JQ_CHECK_LOG`. E5 updates the profile and writes group results directly, so run it in a separate clean checkout. Every file records its exact command and revision. Benchmarks require an idle selected device at startup. The clean gate and experiments used separate GPUs on a shared machine. GPU frequencies were not locked. The idle checks do not exclude subsequent contention for the host or GPU. The environment recorded ERR_NVGPUCTRPERM. These experiments use timing, static assembly inspection and application traces. The retention values are latency classifications.

### E1. Latency by mechanism

What changes when the runtime enables one object mechanism? Run `JQ_BENCH_DEVICE=1 reports/m4/experiments/e1_mechanisms/run.sh`. The [natural runs](results/e1_mechanisms.json) use the Qwen3 spec with the same graph harness, device index, seed and natural internal routes as the [M3 baseline](../m3/results/m3_internal.json). Each observation is the median of 50 replays after five warmups, normalized by calls per graph. Each row uses the indicated bucket as valid. The raw rows include p10, p90 and layer counts. Times are microseconds.

| Column | Overrides and comparison |
|---|---|
| Single | Cluster size one, ordinary row alignment |
| Cluster | Default M4 with cluster size two and ordinary alignment |
| Local | Single plus zero CTA threshold |
| Remote | Cluster plus zero cluster threshold and 65,536 byte push limit |
| Global | Single plus zero global threshold |
| L2 | Cluster plus one page per expert via L2 |
| Ring | Cluster plus one page per expert staged in the prefix ring |
| Temporal | Cluster with temporal order for the two largest buckets |

| B | M3 | single | cluster | local | remote | global | l2 | ring | temporal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 59.51 | 58.65 | 58.81 | 60.98 | 67.65 | 76.58 | 59.77 | 72.57 | — |
| 2 | 97.92 | 90.12 | 90.15 | 95.73 | 116.39 | 111.60 | 91.18 | 110.07 | — |
| 4 | 170.75 | 153.45 | 155.55 | 163.70 | 211.53 | 194.35 | 157.00 | 211.22 | — |
| 8 | 416.36 | 403.42 | 397.14 | 513.29 | 659.90 | 621.99 | 398.94 | 591.67 | — |
| 16 | 727.29 | 682.70 | 688.89 | 947.67 | 1087.76 | 1040.52 | 697.83 | 1153.77 | — |
| 32 | 956.88 | 883.68 | 899.90 | 1327.71 | 1574.40 | 1475.30 | 897.10 | 2068.68 | — |
| 64 | 1339.62 | 1177.72 | 1199.14 | 1756.01 | 1818.73 | 1749.92 | 1199.99 | 3774.49 | — |
| 128 | 1217.13 | 1105.30 | 1093.55 | 2305.09 | 2777.80 | 2616.20 | 1085.26 | 6177.39 | — |
| 256 | 1731.85 | 1602.54 | 1595.65 | 2381.46 | 3868.75 | 3264.80 | 1624.76 | 7989.16 | — |
| 512 | 2166.74 | 2011.50 | 2064.30 | 3380.86 | 6906.92 | 4969.65 | 2113.64 | 10601.64 | 2005.46 |
| 1024 | 2801.36 | 2667.87 | 2749.19 | 5452.62 | 13538.95 | 8708.63 | 2759.56 | 16335.90 | 2653.16 |

Percentage change relative to the M3 median at the same bucket. Negative values are faster.

| B | single | cluster | local | remote | global | l2 | ring | temporal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | -1.44% | -1.17% | +2.47% | +13.69% | +28.69% | +0.43% | +21.94% | — |
| 2 | -7.97% | -7.94% | -2.24% | +18.86% | +13.97% | -6.89% | +12.40% | — |
| 4 | -10.13% | -8.90% | -4.13% | +23.88% | +13.82% | -8.05% | +23.71% | — |
| 8 | -3.11% | -4.62% | +23.28% | +58.49% | +49.39% | -4.18% | +42.10% | — |
| 16 | -6.13% | -5.28% | +30.30% | +49.56% | +43.07% | -4.05% | +58.64% | — |
| 32 | -7.65% | -5.95% | +38.75% | +64.53% | +54.18% | -6.25% | +116.19% | — |
| 64 | -12.09% | -10.49% | +31.08% | +35.76% | +30.63% | -10.42% | +181.76% | — |
| 128 | -9.19% | -10.15% | +89.39% | +128.23% | +114.95% | -10.83% | +407.54% | — |
| 256 | -7.47% | -7.86% | +37.51% | +123.39% | +88.51% | -6.18% | +361.31% | — |
| 512 | -7.16% | -4.73% | +56.03% | +218.77% | +129.36% | -2.45% | +389.29% | -7.44% |
| 1024 | -4.76% | -1.86% | +94.64% | +383.30% | +210.87% | -1.49% | +483.14% | -5.29% |

Within M4, each delta below uses its indicated control.

| B | cluster vs single | local vs single | remote vs cluster | global vs single | l2 vs cluster | ring vs cluster | temporal vs cluster |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | +0.27% | +3.96% | +15.03% | +30.57% | +1.62% | +23.38% | — |
| 2 | +0.04% | +6.23% | +29.11% | +23.84% | +1.14% | +22.09% | — |
| 4 | +1.37% | +6.68% | +35.99% | +26.65% | +0.93% | +35.79% | — |
| 8 | -1.56% | +27.23% | +66.17% | +54.18% | +0.45% | +48.98% | — |
| 16 | +0.91% | +38.81% | +57.90% | +52.41% | +1.30% | +67.48% | — |
| 32 | +1.84% | +50.25% | +74.95% | +66.95% | -0.31% | +129.88% | — |
| 64 | +1.82% | +49.10% | +51.67% | +48.59% | +0.07% | +214.77% | — |
| 128 | -1.06% | +108.55% | +154.02% | +136.70% | -0.76% | +464.89% | — |
| 256 | -0.43% | +48.60% | +142.46% | +103.73% | +1.82% | +400.68% | — |
| 512 | +2.62% | +68.08% | +234.59% | +147.06% | +2.39% | +413.57% | -2.85% |
| 1024 | +3.05% | +104.38% | +392.47% | +226.43% | +0.38% | +494.21% | -3.49% |

**Order control.** The external all-same runs in the same JSON select the same first k experts with equal weights for every token. This guarantees repeated blocks in each active expert. Two distinct layers execute twice per graph.

| B | Spatial µs | Temporal µs | Change |
| --- | --- | --- | --- |
| 512 | 1484.08 | 1482.82 | -0.08% |
| 1024 | 1922.98 | 1922.21 | -0.04% |

**Activation control.** Run `JQ_BENCH_DEVICE=1 reports/m4/experiments/e1_mechanisms/run.sh activation`. [Paired medians](results/e1_activation.json) use two layers and the order default, hinted, hinted, default. A temporary L0 include changes only the activation copy hint. This measurement preceded the documentation commit. Each cell averages two graph medians.

| B | Default µs | Evict-last µs | Change |
| --- | --- | --- | --- |
| 1 | 56.15 | 55.64 | -0.90% |
| 64 | 1177.19 | 1224.18 | +3.99% |
| 1024 | 2737.76 | 2770.51 | +1.20% |

**Observations.** All 11 default medians were below the M3 observations. The largest difference was 10.5% at B=64. Changing just cluster size within M4 moved the median by −1.6% to +3.0%. This is much smaller than the full M3 to M4 difference at B=64. All forced cut controls were slower at every size. Ring staging increased the median by 22.1% to 494.2% against the default. An L2 prefix changed the median by −0.8% to +2.4%. At B=1,024 the two external orders differed by less than one microsecond. The paired activation treatment lowered B=1 latency slightly and raised the other two medians.

**Interpretation.** The single-CTA cluster control also changes the weight hints relative to M3. The observations do not isolate a benefit from clustering. A one-page ring prefix creates handoffs and reserves receiving memory even if ordinary work rounds to whole rows. This changes the set of feasible variants and rings. E4 shows waits rising in the separate forced-cut trace. These observations do not determine how much of the prefix penalty comes from each factor. Temporal order on the forced reuse input showed no clear advantage in this sample. M4-D18 keeps the default activation treatment.

**Limitations.** Each natural configuration has a separate compile, allocation and graph capture. Reported deltas combine placement and resource changes. In particular, the cut paths reserve receive storage, lower the maximum width where required, and use private activation rings. The ring prefix also reserves extra storage. At some boundaries a single requested cut scope produces no actual split. E4 counts actual sends in the all-cut case. A natural route need not visit every token block. The all-same control forces reuse.

### E2. Transfer, reduction and prefix costs

How close are independent observations to the calibrated predictions? Run `JQ_BENCH_DEVICE=2 reports/m4/experiments/e2_costs/run.sh`. The [cost comparison](results/e2_costs.json) reruns P4, P5 and P7 with 30 samples and invokes `jq-test-cost-model` on the production profile. The test pass prints two decimal places. The ratio is measured time divided by predicted time. Transfer measures sender start to receiver readiness. Reduction covers last producer to completion. All sizes count FP32 payload bytes.

| Query | Observed ns | Model ns | Ratio |
| --- | --- | --- | --- |
| move cta 2048 | 334.8 | 334.8 | 1.000 |
| move cta 8192 | 480.3 | 480.3 | 1.000 |
| move cta 32768 | 1089.3 | 1086.8 | 1.002 |
| move cluster 2048 | 256.0 | 256.0 | 1.000 |
| move cluster 8192 | 512.0 | 512.0 | 1.000 |
| move cluster 32768 | 1280.0 | 1280.0 | 1.000 |
| move global 2048 | 1024.0 | 1024.0 | 1.000 |
| move global 8192 | 1024.0 | 1024.0 | 1.000 |
| move global 32768 | 1792.0 | 1792.0 | 1.000 |
| reduce push 2 2048 | 1024.0 | 1024.0 | 1.000 |
| reduce push 2 16384 | 5632.0 | 5376.0 | 1.048 |
| reduce push 3 2048 | 1024.0 | 1024.0 | 1.000 |
| reduce push 3 16384 | 5632.0 | 5632.0 | 1.000 |
| reduce push 8 2048 | 1280.0 | 1280.0 | 1.000 |
| reduce push 8 16384 | 8192.0 | 8192.0 | 1.000 |
| reduce slots 2 2048 | 2560.0 | 2560.0 | 1.000 |
| reduce slots 2 16384 | 13312.0 | 13312.0 | 1.000 |
| reduce slots 3 2048 | 2560.0 | 2560.0 | 1.000 |
| reduce slots 3 16384 | 15104.0 | 16640.0 | 0.908 |
| reduce slots 8 2048 | 2560.0 | 2560.0 | 1.000 |
| reduce slots 8 16384 | 12544.0 | 12544.0 | 1.000 |

For a prefetched page the model gives an estimated retention probability p. The read estimate is p × 416 ns + (1 − p) × 992 ns, using first-page estimates. P7 includes background traffic. Issue time divides the median first-reader span by page count. Read time averages page observations with age at most 200 µs, and the lookup uses the mean of those ages. The 1 MiB point interpolates between measured sizes.

| KiB | Delay µs | Age ns | Pages | Issue ns/page | p | Read ns | Model ns | Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 512 | 0 | 19563 | 960 | 71.00 | 0.65 | 901.5 | 617.6 | 1.460 |
| 512 | 28 | 40248 | 960 | 71.00 | 0.95 | 553.1 | 444.8 | 1.244 |
| 512 | 85 | 96276 | 960 | 71.00 | 0.97 | 523.1 | 433.3 | 1.207 |
| 1024 | 0 | 31188 | 1920 | 71.00 | 0.93 | 691.4 | 456.3 | 1.515 |
| 1024 | 28 | 50067 | 1920 | 71.00 | 0.98 | 522.1 | 427.5 | 1.221 |
| 1024 | 85 | 106500 | 1920 | 71.00 | 0.97 | 509.4 | 433.3 | 1.176 |
| 4096 | 0 | 87393 | 7680 | 71.25 | 0.97 | 521.6 | 433.3 | 1.204 |
| 4096 | 28 | 110384 | 7680 | 71.25 | 0.97 | 504.0 | 433.3 | 1.163 |
| 4096 | 85 | 141591 | 5242 | 71.25 | 0.95 | 522.8 | 444.8 | 1.175 |

**Observations.** Observed-to-model ranges were 1.000–1.002 for state movement, 0.908–1.048 for reduction and 1.163–1.515 for second reads. The first two use independent samples at calibrated points. Every hinted read exceeded its estimate. The largest ratio was 1.515 for the 1 MiB set at zero imposed delay. The median hint issue spans per page were 71.00–71.25 ns. This checks repeatability and query wiring at those points. It provides no evidence about unseen producer counts. Prefix estimates combine separate experiments with different traffic. Applying a nonlinear retention curve to a mean age also discards within-scan variation. M4-D17 records the absent hint issue term.

### E3. Repeatability under forced placement

Does changing the mechanism preserve byte-for-byte repeatability for a fixed input? Run `PYTEST_ADDOPTS=-rA scripts/check.sh` with `JQ_TEST_DEVICE=cuda:0`, then `JQ_BENCH_DEVICE=0 reports/m4/experiments/e3_determinism/run.sh`. The extractor reads individual cases from [check.log](check.log) into [the outcome list](results/e3_determinism.json). Each test first compares to the existing reference and then repeats the call. The byte view includes padding. Internal mode compares values, IDs and probabilities. External mode compares values. The metadata GPU identifies the device used for the test run.

| Case | Internal passes | External passes | Bit mismatches |
| --- | --- | --- | --- |
| local | 2 | 15 | 0 |
| remote | 2 | 15 | 0 |
| global | 2 | 15 | 0 |
| prefetch | 2 | 15 | 0 |
| drop | 2 | 15 | 0 |

All 85 cases passed. Internal cases use the synthetic shape with seven valid rows and natural or skewed routing. External cases cover uniform, Zipf 1.2, hot 8, all-same and missing pairs at 1, 500 and 1,000 valid rows. The drop case combines all three zero thresholds with temporal order and a one-page ring prefix. The all-same single-token trace must contain the requested move or DROP where applicable. The prefetch case has no dedicated trace marker. The direct evidence for issuing hinted prefetch comes from the L0 test and the prefix experiment. Each comparison uses two launches with the same configuration. Distinct decompositions can have different floating-point addition orders.

### E4. Work distribution

Do page cuts reduce the ratio of peak to mean busy time across the grid? Run `JQ_BENCH_DEVICE=3 reports/m4/experiments/e4_balance/run.sh`. Each [balance row](results/e4_balance.json) contains 20 traces for a fixed layer and input. The measure is the median of 20 maximum-to-mean ratios. Busy time is the union of compute command intervals per logical CTA including waits, matching the earlier interval-union convention. The grid uses two-CTA clusters in both cases. The cut case sets all three thresholds to zero and raises the push limit to 65,536 bytes. Send counts are medians of leader trace record counts.

| Routing | B | Aligned | All cuts | Change | Local | Remote | Global |
| --- | --- | --- | --- | --- | --- | --- | --- |
| uniform | 1 | 1.074 | 1.619 | +50.84% | 196 | 98 | 110 |
| uniform | 16 | 1.147 | 1.644 | +43.33% | 216 | 96 | 96 |
| natural | 1 | 1.056 | 1.591 | +50.70% | 196 | 98 | 110 |
| natural | 16 | 1.178 | 1.498 | +27.17% | 252 | 120 | 120 |

**Observations.** All four measured cases have a higher peak-to-mean ratio with the forced cuts. The B=1 natural route has 404 sends per call. Its median summed wait-record duration rises from 14.01 to 50.62 ms across the grid (`samples[].commands.wait.duration_ns`). These are sums over parallel warps. They overlap in wall time. The [M1.5 natural trace](../m1.5/results/e2_trace.json) recorded 1.956 for B=1 in one sample. The [M1.5 uniform trace](../m1.5/results/e3_trace_uniform.json) recorded 1.325 at B=16. Those results used the previous execution model.

**Interpretation.** More even page counts alone did not equalize measured busy times. Waits, ownership and blocking receiver credits add work on specific ranks. The trace includes waits nested in command intervals and perturbs first-page timing. This metric does not isolate active math cycles or establish a speedup.


#### Production entry points

`JQ_BENCH_DEVICE=2 JQ_RESULTS=reports/m4/results reports/m3/experiments/e4_code/run.sh` reuses the inline resource audit on M4. Each of the 22 default kernels in [the inventory](results/e4_code.json) has a handler table with attributed bytes, live register peaks and local load and store instruction counts. Whole-kernel registers per thread and stack and spill bytes come from ptxas. The attributed column sums the MMA step and epilogue frames only. Section 7.5 has the same inlining limit as M3. Optimized handlers do not have independent ptxas resource records. All diagnostics lists were empty.

| Spec | B | Estimate B | Attributed B | Entry B | Regs | Stack B | Spill W / R bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3_30b_a3b | 1 | 2125 | 6800 | 84224 | 168 | 40 | 40 / 92 |
| qwen3_30b_a3b | 2 | 2125 | 6832 | 82048 | 168 | 40 | 44 / 92 |
| qwen3_30b_a3b | 4 | 2125 | 6832 | 82048 | 168 | 40 | 44 / 92 |
| qwen3_30b_a3b | 8 | 2834 | 5184 | 79872 | 168 | 32 | 36 / 52 |
| qwen3_30b_a3b | 16 | 5667 | 12240 | 96640 | 168 | 32 | 36 / 52 |
| qwen3_30b_a3b | 32 | 8500 | 24672 | 120320 | 168 | 32 | 32 / 48 |
| qwen3_30b_a3b | 64 | 8500 | 38320 | 135680 | 168 | 32 | 32 / 48 |
| qwen3_30b_a3b | 128 | 8500 | 63968 | 142336 | 168 | 0 | 0 / 0 |
| qwen3_30b_a3b | 256 | 8500 | 118912 | 197760 | 168 | 0 | 0 / 0 |
| qwen3_30b_a3b | 512 | 8500 | 118912 | 197760 | 168 | 0 | 0 / 0 |
| qwen3_30b_a3b | 1024 | 8500 | 118912 | 197760 | 168 | 0 | 0 / 0 |
| shared_ext | 1 | 2834 | 10848 | 69632 | 168 | 32 | 56 / 100 |
| shared_ext | 16 | 5667 | 24064 | 99712 | 168 | 64 | 128 / 216 |
| shared_ext | 128 | 8500 | 101808 | 176768 | 168 | 0 | 0 / 0 |
| small_f16 | 1 | 2125 | 5552 | 68480 | 168 | 40 | 40 / 44 |
| small_f16 | 8 | 2834 | 6304 | 64640 | 168 | 40 | 36 / 40 |
| small_f16 | 64 | 8500 | 40912 | 122496 | 168 | 32 | 36 / 56 |
| synthetic | 1 | 2125 | 5984 | 73728 | 168 | 40 | 36 / 36 |
| synthetic | 3 | 2125 | 6032 | 71168 | 168 | 40 | 40 / 40 |
| synthetic | 17 | 8500 | 26800 | 112512 | 168 | 32 | 32 / 48 |
| synthetic | 64 | 8500 | 41456 | 128768 | 168 | 32 | 32 / 48 |
| synthetic | 300 | 8500 | 122112 | 190848 | 168 | 0 | 0 / 0 |

### E5. Five additional calibration groups

How do measurements on the new collector compare with M2? Run `JQ_BENCH_DEVICE=2 reports/m4/experiments/e5_calibration/run.sh` with the M3 profile in place. The measured command is the equivalent module invocation recorded in each stamp at f1badd7. The collector preserves the four M3 groups. All nine groups agree with their source data. Five warmups and 30 repetitions were used per new point. The new group timers sum to 8.42 seconds. The M3 group timers sum to 2.63 seconds. These totals exclude build time and interpreter startup.

**Delivery.** M4 / M2 delivered-throughput ratios V2 over V1 from [share](results/calibration_share.json) and [P2](../m2/results/p2_pages_0.json). The page size is 16 KiB, depth four, all groups active. Delay zero selects touch.

| Consumers | 0 ns | 500 ns | 2000 ns |
| --- | --- | --- | --- |
| 2 | 0.578 / 0.585 | 0.715 / 0.711 | 0.864 / 0.866 |
| 4 | 0.515 / 0.511 | 0.722 / 0.721 | 0.866 / 0.866 |
| 8 | 0.542 / 0.546 | 0.724 / 0.728 | 0.865 / 0.867 |

**Movement.** M4 / M2 median ns for one transfer without background traffic, from [move](results/calibration_move.json) and [P4](../m2/results/p4_state_move.json). Both global runs use the first two visible SMs (0 and 1).

| N | CTA | Cluster | Global |
| --- | --- | --- | --- |
| 8 | 334.8 / 329.8 | 256.0 / 256.0 | 1024.0 / 1280.0 |
| 16 | 468.7 / 460.1 | 256.0 / 256.0 | 1024.0 / 1024.0 |
| 32 | 480.3 / 472.6 | 512.0 / 512.0 | 1024.0 / 1280.0 |
| 64 | 757.6 / 743.1 | 768.0 / 768.0 | 1280.0 / 1280.0 |
| 128 | 1086.8 / 1069.0 | 1280.0 / 1280.0 | 1792.0 / 1792.0 |

**Reduction.** Last producer to completion in ns, M4 / M2 from [reduce](results/calibration_reduce.json) and [P5](../m2/results/p5_reduce.json). The coordinate is (producer count, N). R1 pushes into cluster memory and R6 uses ordered global slots. M2 did not sample three producers. No activation or concurrent stream is included.

| Producers | N | Push | Slots |
| --- | --- | --- | --- |
| 2 | 8 | 1024 / 1024 | 2560 / 2560 |
| 2 | 64 | 5376 / 5376 | 13312 / 13312 |
| 3 | 8 | 1024 / — | 2560 / — |
| 3 | 64 | 5632 / — | 16640 / — |
| 8 | 8 | 1280 / 1280 | 2560 / 2560 |
| 8 | 64 | 8192 / 8192 | 12544 / 12288 |

**Retention.** Median estimated hit fraction under background traffic by age in microseconds from [retention](results/calibration_retention.json), group values with age varying fastest. The first reader requests evict-last in the second and fourth treatments. The background stream requests evict-first in the third and fourth. Prefetch includes evict-last.

| Policy | MiB | 0 | 10 | 25 | 50 | 100 | 150 | 200 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 0.5 | 1.000 | 0.800 | 0.437 | 0.496 | 0.560 | 0.635 | 0.536 |
| default | 4 | 1.000 | 0.452 | 0.197 | 0.190 | 0.156 | 0.098 | 0.076 |
| default | 16 | 1.000 | 0.364 | 0.097 | 0.063 | 0.036 | 0.051 | 0.085 |
| evict_last | 0.5 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.902 |
| evict_last | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 0.994 | 0.964 | 0.734 |
| evict_last | 16 | 1.000 | 1.000 | 1.000 | 0.972 | 0.963 | 0.971 | 0.773 |
| evict_first | 0.5 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| evict_first | 4 | 1.000 | 1.000 | 0.988 | 0.947 | 0.901 | 0.913 | 0.939 |
| evict_first | 16 | 1.000 | 0.938 | 0.914 | 0.919 | 0.944 | 0.952 | 0.938 |
| both | 0.5 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| both | 4 | 1.000 | 0.955 | 0.945 | 0.946 | 0.944 | 0.943 | 0.948 |
| both | 16 | 1.000 | 0.938 | 0.905 | 0.896 | 0.899 | 0.932 | 0.937 |
| prefetch | 0.5 | 0.000 | 0.205 | 0.902 | 0.978 | 0.971 | 1.000 | 0.833 |
| prefetch | 4 | 0.000 | 0.426 | 0.953 | 0.962 | 0.974 | 0.947 | 0.558 |
| prefetch | 16 | 0.833 | 0.926 | 0.938 | 0.960 | 0.957 | 0.936 | 0.934 |

M2 [P7](../m2/results/p7_l2_0.json) recorded a 4 MiB default estimated hit fraction of 0.130 at zero imposed delay. The M4 shortest age bin for the same size is 1.000. These observations use different clocks for the independent variable. M2's second scan began after a full forward scan. M4 reverses traversal and measures the time between issues to the same page. It uses the nearest bin center through 225 µs and requires at least 20 populated repetitions. A page in the shortest bin can have a nonzero age. M2's prefetch treatment also lacked the new hint.

**Launch.** [Launch results](results/calibration_launch.json) give a 2,432 ns adjacent eager cooperative gap at cluster size two, compared with 2,048 ns in [M2 K5](../m2/REPORT.md#findings). The median host call also increased from 2,100 ns to 2,666.5 ns. The PDL offset was 2,048 ns for a 50 µs primary and a halfway trigger, within the 0–2,304 ns range from K4.


**Observations.** All nine delivery ratios are below one and within 0.01 of the earlier ratios. Cluster movement medians match at each width. Two global medians moved by one 256 ns step. The N=8 and N=32 p10–p90 intervals from the two runs both include 1,024 ns. The 4 MiB prefetch series rises from 0.000 to 0.953 between the first and third age centers. The first timestamps measure issue, so an early read can precede completion of the asynchronous prefetch. The nonmonotone results remain in the profile.

**Limits.** M4 used device 2 for collection. Neither device placement nor clocks were matched to the original runs. Host submission and device gap changed together. The measurements cannot isolate the cause of the gap difference. The P4 and P5 timings are single-transfer observations without a background stream. They do not estimate concurrent stream loss.

## Open issues

- **Scheduling.** M5 replaces equal byte partitioning, the fixed ordering thresholds and the current bounds with static synthesis, partitioning that accounts for static work, costed snapping and tail claims. E1 and E4 show the costs and changes in imbalance under forced choices.
- **Policy inputs.** The full provisional list is `ring.page_k`, `ring.min_depth`, `ring.act_depth`, `router.gemv_max_tokens`, `select.replicate_max_tokens`, `select.task_tokens`, `states.per_wg`, `act.pair_min_n`, `combine.token_block`, `cluster.size`, `fixup.sigma_cta`, `fixup.sigma_cluster`, `fixup.sigma_global`, `fixup.push_max_bytes`, `sharing.order`, `prefix.pages` and `prefix.ring`. M5 should keep the router accuracy cases when considering changes to `router.kblocks_per_task`.
- **Cost model.** M5 needs the plan group and query, a model for handler size under production inlining, independent hint issuance and overlap costs, and concurrent transfer and reduction costs. E2 measures subsequent reads separately. E5 shows why nominal delay cannot identify page age. Local suspend and resume remain deferred until there is an actual user.
- **Coverage.** The optional checkpoint remains unmeasured because the checkpoint path was unset. The second architecture has offline tests only. Hardware verification and calibration are scheduled for M8.
