# M4 report

## Summary

## Implemented items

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
  - Commit: 9668018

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
  - Commit: this change

## Deviations

- §14 items 29 and 35. Manifest, launch attributes and logical rank form one ABI change. They land together to keep every intermediate revision executable. M3-D25 and M3-D39 already selected and loaded one function per bucket. Section 10.3 needs no additional function split.

- §9.3 supersedes the local suspend and resume entry of TODO v3. The tracked copy has one annotation under M4.3 as requested. See M4-D02.

- §9.2. M4-D08 bounds the receiver width in addition to the register cap. Cut and uncut runs can have different variants and ring sizes. M4-D07 reserves the remote slot for the preceding CTA's final worker. If that worker is empty an earlier sender in the cluster uses a global slot.

- §§9.2 and 10.2. Prefix fragments always use the global transfer mechanism, including cases where the destination is nearby. Static assignments can form cycles. M4-D09 keeps credit-based local and remote sends for the ordered line only.

- §§5.3 and 10.2. The tile menu lists eligible channels, orders and prefix forms as typed axes on each routed contract. Exact capacity depends on the bucket and page choice and is checked during object lowering. M4-D12 requires P to leave at least one dynamic page for the owner and uses a dedicated prefix ring.

- §4.2. The retention collector uses a reverse traversal and nearest age bins to give large sets short-age observations. Zero denotes the shortest bin, not an instantaneous re-read. See M4-D13. A scratch collection retained expanded samples beyond the report size limit. The collector now persists latency and age distributions, sample counts and per-bin percentiles.

- The routing restrictions described above under M4-D07 and M4-D09 applied to intermediate commits. M4-D15 resolves both. Each expert has separate prefix signals and shares the receiver payload slot with its ordinary fragments. This additional change follows the forced matrix in §14.

- §15.3 E2. The prefetch comparison uses the second reader as the prediction boundary. The independent issue time is measured without a ratio because §4.1 specifies no issue-time query. See M4-D17. P5 slots measure the fixed-order global reduction primitive. A complete split projection also includes command and ownership overhead.

## Commit checks

## Self-checks

## Test results

## Experiments

## Open issues

