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
  - Commit: be53319

- M4.6-D02 Schedule file identity and derived values
  - Where: WP14 §9.5
  - Options: File basename or canonical layer description
  - Choice: Use the layer dimensions, routing and types as the spec identity since imported modules have no spec filename. Compute layouts after scheduling and compare any supplied derived object at export.
  - Evidence: The Python driver accepts both in-memory MoESpec and exported programs. Only the lowered layout contains aligned workspace ranges.
  - Impact: M5 can supply partial overrides without duplicating the layout calculator. M5 replaces rule defaults.
  - Commit: f5d1f46

- M4.6-D03 Separate panel layout from policy
  - Where: WP14 §§9.1 and 9.7
  - Options: Read policy during tile decomposition or express physical constraints before choosing a schedule
  - Choice: Treat SWIZZLE_128B as a layout requirement of both activation implementations. Defer combine blocking and register allocation to schedule selection. Enumerate tile choices using target dimensions and register capacity.
  - Evidence: Both registry entries accept only a 128-byte panel. The layer has one combine op but schedules can request distinct combine sizes per bucket.
  - Impact: M5 sets combine.tokens and per-bucket registers directly. Panel alignment is a physical constraint.
  - Commit: this change

## Deviations

WP14 introduces file fields alongside the mechanisms that consume them.
The current runtime choices still require code generation until WP15.
Static placement, claims, cache and cost fields remain open.

## Process

WP13 at 8c08bf0 passed scripts/check.sh in 448 seconds and was pushed before WP14.
WP14's selection refactor at be53319 passed scripts/check.sh in 392 seconds.

WP14 schedule files at f5d1f46 passed scripts/check.sh in 410 seconds.

## Test results

Two negative lit tests initially failed after policy parsing moved to
jq-choose-schedule. The sigma case ended before selection and the type
error fixture omitted the prologue object. Both now reach the intended
diagnostic. All 27 lit tests passed after correction. The combine test
now checks invalid top-k in tile IR. Token blocking is a bucket field.

The first WP14 lit run exposed two issues. A width assertion depended on
adjacent attribute spelling, and the unsupported-target diagnostic was
masked by cluster selection. Split the assertion and resolve the step
registry entry before cluster selection. All 26 lit tests then passed.

## Experiments

### Selection migration

The clean builds at 3c2223f and be53319 produced identical SHA-256 digests
for kernel.cu and manifest.json for each of the four specs covering 22 buckets.
See [before](results/before14.json) and [after](results/after14.json).
Run the same driver in each checkout with that revision's installed package.

```sh
"$drivers/migration/run.sh" "$JQ_RESULTS/before14.json"
"$drivers/migration/run.sh" "$JQ_RESULTS/after14.json" --before "$JQ_RESULTS/before14.json"
```
