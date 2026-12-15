# M4.6 scheduling infrastructure

## Summary

Work in progress from M4.5 at 8c08bf0.

## Decisions

- M4.6-D01 Separate schedule selection from lowering
  - Where: WP14 and §9.7
  - Options: Introduce runtime storage immediately or move the existing choices through a module attribute first
  - Choice: First move selection into jq-choose-schedule. Preserve the existing per-config projection to keep emitted bytes comparable. Carry register allocations and layout parameters with each bucket.
  - Evidence: WarpRoles previously recomputed register allocations and WarpToSched consulted the original prefix policy across buckets. The four-spec migration check covers both consumers.
  - Impact: M5 replaces the rule chooser. Object lowering and emission consume the same schedule contract regardless of its source.
  - Commit: this change

## Deviations

## Process

WP13 at 8c08bf0 passed scripts/check.sh in 448 seconds and was pushed before WP14.

## Test results

The first WP14 lit run exposed two issues. A width assertion depended on
adjacent attribute spelling, and the unsupported-target diagnostic was
masked by cluster selection. Split the assertion and resolve the step
registry entry before cluster selection. All 26 lit tests then passed.

## Experiments
