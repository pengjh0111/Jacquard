# M3 report

## Summary

## Implemented items

## Decisions

- M3-D01 Commit references and check times
  - Where: prompt sections 1.4 and 15.1, reports/m3/REPORT.md
  - Options: amend a commit after computing its hash or resolve references in the following change
  - Choice: Record the decision with its change and resolve the reference in the following change. Store the gate duration in the commit body.
  - Evidence: A Git commit includes its tree, so adding its own hash changes its identity. No measurement.
  - Impact: The release report refers to its own commit by subject and the duration in its body. No M5 action.
  - Commit: this change

## Deviations

- D01. Self-references use the convention in M3-D01. The two original v3 files were supplied beside the repository. Both are preserved byte for byte under docs/plan.

## Commit checks

## Self-checks

## Test results

## Experiments

## Open issues
