# M4.5 execution framework report

## Summary

Work in progress from M4 at `27c3cf2`. This milestone covers the operand
pipeline, routing, planning, widths, spills and resource isolation.

## Implemented items

| Work package | Prompt section | Implementation | Status |
|---|---|---|---|
| 1 | 0, 1.2, 16 | Agent rules, evidence and [comparison protocol](../../docs/benchmarking.md) | partial |

## Decisions

- M4.5-D01 Source evidence
  - Where: Prompt 3 §0 and WP1, reports/m4.5/REPORT.md
  - Options: Wait for original reviews or proceed from the supplied prompt and audited releases with owner approval
  - Choice: Use the second option. Leave the missing originals unmodified and unrepresented.
  - Evidence: The owner confirmed this scope. The baseline is 27c3cf2. No measurement.
  - Impact: M5 can use the implementation and measurements. References to the reviews rely on the excerpts in Prompt 3.
  - Commit: this change

- M4.5-D02 Comparison admission
  - Where: Prompt 3 §§1.2 and 16.7, docs/benchmarking.md
  - Options: Interpret rule 4 as excluding all checks or apply the specific comparison requirement
  - Choice: Apply rule 14 to compared methods and keep independent calibration and ablations free of extra reference checks.
  - Evidence: The comparison requires the same input layout and an admission result. No measurement.
  - Impact: M5 can reuse the same admission and timing procedure for synthesized schedules.
  - Commit: this change

## Deviations

- §0 and WP1. The workspace supplied Jacquard_prompt_3.md without the two
  original acceptance and lowering reviews. The owner explicitly authorized
  proceeding from Prompt 3 and the existing [M3](../m3/REPORT.md) and
  [M4](../m4/REPORT.md) reports. There are no reconstructed copies in
  docs/reviews. See M4.5-D01.
- §§0, 1.1, 18. The prompt moves execution of scheduling decisions ahead of
  the synthesis algorithm described in plan v3 §§6–8 and TODO v3 §5. WP14
  introduces the schedule after this milestone. Until then Geometry and
  policy carry its fields. M5 replaces the rules for choosing them.

## Process

The gate for each commit is `scripts/check.sh`. The commit body retains the
elapsed time. Each work package ends with a push to main.

## Test results

## Experiments

### E1. Default latency

### E2. Prologue and planning

### E3. Cumulative and single changes

### E4. Code and resources

### E5. Calibration changes

## Open issues

- The source reviews remain unavailable. Their status is recorded under Deviations.
