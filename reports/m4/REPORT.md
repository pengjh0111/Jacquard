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
  - Commit: this change

## Deviations

- §14 items 29 and 35. Manifest, launch attributes and logical rank form one ABI change. They land together to keep every intermediate revision executable. M3-D25 and M3-D39 already selected and loaded one function per bucket. Section 10.3 needs no additional function split.

- §9.3 supersedes the local suspend and resume entry of TODO v3. The tracked copy has one annotation under M4.3 as requested. See M4-D02.

## Commit checks

## Self-checks

## Test results

## Experiments

## Open issues

