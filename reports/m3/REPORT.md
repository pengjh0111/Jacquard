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
  - Commit: 6a2d4a4

- M3-D02 Capability evidence
  - Where: §3.1, targets and compiler/lib/Support/Specs.cpp
  - Options: Per-element records or a single record for each supported set
  - Choice: Use one dotted key per scalar or list. Treat each list as the complete supported set. Require trusted evidence for the MMA geometry and architecture limits. Optional capabilities are excluded through TargetSpec::has.
  - Evidence: tests/lit/specs/provenance.mlir and M2 K1–K20. List order has no capability semantics.
  - Impact: M5 can select only verified or documented mechanisms. No plan changes.
  - Commit: a6dfc13

- M3-D03 Macro checks
  - Where: §3.2, lib/jq/l0/caps.cuh and tests/python/test_caps.py
  - Options: Read host preprocessor output or compile device assertions
  - Choice: Use nvcc device assertions for every target. Host parsing sees declarations. Macro presence follows the advertised value independently of verification status.
  - Evidence: test_capability_macros compiles for both targets without launching code. The offline result does not imply runtime availability.
  - Impact: The planner still gates unverified features. No change for M5.
  - Commit: 8184b5a

- M3-D04 Device occupancy query
  - Where: §3.3, runtime/csrc/residency.cu and module.cpp
  - Options: Measure residency via launches or query CUDA with a probe entry
  - Choice: Use the occupancy API with a grid divisible by the requested size. Report CUDA driver API version and device clock attributes. Use an explicit device guard.
  - Evidence: M2 K1 distinguishes host capacity from actual coverage. The probe needs no execution.
  - Impact: These are device properties. Loading the actual kernel requires a second query in M4.
  - Commit: this change

## Deviations

- D01. Self-references use the convention in M3-D01. The two original v3 files were supplied beside the repository. Both are preserved byte for byte under docs/plan.

## Commit checks

## Self-checks

## Test results

## Experiments

## Open issues
