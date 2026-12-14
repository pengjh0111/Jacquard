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
  - Commit: this change

## Deviations

- §14 items 29 and 35. Manifest, launch attributes and logical rank form one ABI change. They land together to keep every intermediate revision executable. M3-D25 and M3-D39 already selected and loaded one function per bucket. Section 10.3 needs no additional function split.

## Commit checks

## Self-checks

## Test results

## Experiments

## Open issues

