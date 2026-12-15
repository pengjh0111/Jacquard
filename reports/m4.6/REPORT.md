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
  - Commit: this change

## Deviations

## Process

WP13 at 8c08bf0 passed scripts/check.sh in 448 seconds and was pushed before WP14.
WP14's selection refactor at be53319 passed scripts/check.sh in 392 seconds.

## Test results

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
