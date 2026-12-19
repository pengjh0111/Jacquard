# M5 runtime warp scheduling and control

## Summary

Work in progress on single-GPU BF16 execution. The reference revision is
0df8dd6. This report tracks [the v4 plan](../../docs/plan/technical_plan_v4.md)
and [its implementation checklist](../../docs/plan/todo_v4.md). The existing
M4.6 measurements describe the reference only.

## Progress

| TODO | Scope | Package | Status and revision |
|---|---|---|---|
| M5.1 | Warp IR and legality | WP3 | New IR checked, old operations removed at WP6 cutover |
| M5.2 | Pools, ready work and local queues | WP4 | Pending |
| M5.3 | Worker loop and selection | WP6 | Pending |
| M5.4 | Count and publish routes | WP5 | Pending |
| M5.5 | Bootstrap | WP5 | Pending |
| M5.6 | Static leases and prefetch | WP5 | Pending |
| M5.7 | Ownership and inboxes | WP4 | Pending |
| M5.8 | Progress and controller | WP4, WP9 | Pending |
| M5.9 | Completion and generation | WP4 | Pending |
| M5.10 | Last-arrival reduction | WP4 | Pending |
| M5.11 | Issue horizon and reserved capacity | WP4, WP6 | Pending |
| M5.12 | Activation strategies | WP7 | Pending |
| M5.13 | Register feasibility | WP2 | Probe built, clean measurement pending |
| M5.14 | Register modes | WP8 | Pending |
| M5.15 | Capability chooser | WP6, WP10 | Pending |
| M5.16 | Schedule v2 | WP6, WP10 | Pending |
| M5.17 | Layout and emission | WP6 | Pending |
| M5.18 | Engine and observability | WP6 | Pending |
| M5.19 | Cost model and integer tables | WP11 | Pending |
| M5.20 | Device calibration | WP11 | Pending |
| M5.21 | Remove displaced mechanisms | WP6, WP12 | Pending |
| M5.22 | Correctness and robustness | WP13 | Pending |
| M5.23 | Measurements and acceptance | WP14 | Pending |

WP1 archives the two v4 documents, keeps v3 in place, updates the agent
rules and illustrates the design in the README. No execution change.

## Decisions

- M5-D01 Preserve both register transitions in one loop
  - Where: Prompt 4 §9.1 and §9.3, bench/probe/p12_reconf.cu and lib/jq/l1/reconfigure.cuh. The code layout and timing boundaries are implementation choices.
  - Options: Join the paths after selecting the cap, or enclose the wide chain within a statically bounded region. Restrict changes to startup if the probe fails.
  - Choice: Use a template per cap and a common medium-cap region. Each participating group decreases its limit if needed, meets at a counted barrier, increases if needed, then meets again. Use the unaligned form of barrier.sync because the groups can reach distinct instructions. Derive the medium limit by rounding the equal allocation down to a register quantum. Transfer one rounded quarter of that limit to each wide group from the light group.
  - Evidence: The joined prototype produced C7507 and no register changes in SASS. The bounded probe checks both WGMMA widths, all four allocation instructions, initial register use, spills, stack, diagnostic codes and each output element. E3 records the clean repeat. Switch time starts at the last warp arrival and ends at the last departure. Arrival spread is reported separately.
  - Impact: The protocol accepts a participant count so M6 transfers can run outside a transitioning group. M7 must validate each new accumulator and conversion region against its caps. A clean probe alone cannot verify the eventual worker loop.
  - Commit: [bench] verify persistent warpgroup register transitions


- M5-D02 Express capabilities as attributes and symbol references
  - Where: Prompt 4 §3, compiler/include/jq/Dialect/Warp and compiler/lib/Dialect/Warp.
  - Options: Regions within each work type or a flat symbol table in the config. Use integer masks or references for mode membership.
  - Choice: Only config owns a region. Work kinds, executor shapes and projections are enums. Mode lists reference work type symbols by group. Order lines by static or routed stage and then projection. Each line uses the fixed expert, token block, row and page order within that rank. A down projection names its matching up projection. A static lease names a line or a prefetch work type.
  - Evidence: tests/lit/warp/capabilities.mlir exercises the independent IR and its rejection paths. An explicit rank lets the verifier check every dependency locally and excludes cycles.
  - Impact: M6 can add a source without duplicating executor regions. M7 can introduce new eligible work types with independent register and scratch requirements.
  - Commit: [compiler] verify typed work and lease dependencies in warp IR

## Deviations

Prompt 4 §16 stages the replacement of the existing execution path in
WP6. Rules 13 and 15 are the target contract for that replacement.
The M4.6 reference still contains fixed roles and per-size schedules.

## Test results

A prototype built for both generic and architecture-specific CUDA targets
failed on the generic target because it lacks WGMMA. The probe now compiles
only for the architecture named by the target. A joined register path failed
the instruction check with C7507. A single-warp timing prototype included
the wait for the wider groups in the switch interval. D01 separates the
two intervals. None of those trials supplies a reported latency.

WP3's first lit run rejected the expected SMEM diagnostic. The test
miscomputed the total, and inspection showed that scratch for independent
warps must be reserved four times per group. The verifier now accounts for
that concurrency. The corrected fixture checks the entire byte count.
All 28 lit cases passed on the repeat. The previous IR remains in use
until WP6, as required by the execution cutover in §16.

The final counts require the WP13 clean build. The optional checkpoint
test depends on a local checkpoint.

## Experiments

| Experiment | Setup | Results | Observations |
|---|---|---|---|
| E1 | Five workloads, four routes and 15 valid lengths | Pending | Same-device reference required |
| E2 | A0–A4, F1, F4 and leave-one-out | Pending | A1 also changes the execution layer |
| E3 | Bootstrap, selection, migration, register and page costs | Pending | WP2 determines the scope of switching |
| E4 | W1 SM timelines and loss breakdown | Pending | Counter access unconfirmed |
| E5 | Whole-layer, per-SM and item forecasts | Pending | Requires WP11 calibration |
| E6 | Determinism, progress, trace and log overhead | Pending | Width-only comparison unconfirmed |

## Acceptance

| Prompt 4 §17.2 | Status |
|---|---|
| W1 matched latency, small inputs and geometric mean | Unmeasured |
| W2–W5 geometric means | Unmeasured |
| Weight streaming ratios | Unmeasured |
| First weight issue and bootstrap | Unmeasured |
| Tail fraction | Unmeasured |
| Correctness, migration and progress | Pending |
| Removal audit | Pending |
| Schema and value coverage | Pending |
| P1–P6 and determinism | Pending |
| E1–E6 and ablation attribution | Pending |
| Publication and self-check | Pending |

## Self-check

1. `cmp AGENTS.md CLAUDE.md` checks the complete rule sets, including
   the schedule contract and the prohibition on fixed warp roles.
2. Items 2–13 and 15 await their corresponding work packages.
14. `cmp ../Jacquard_technical_design_v4.md docs/plan/technical_plan_v4.md`
    and `cmp ../Jacquard_TODO_v4.md docs/plan/todo_v4.md` compare the inputs.
    `git diff --exit-code 0df8dd6 -- docs/plan/*v3.md` checks the prior plan.

## Commits

| Package | Commit | scripts/check.sh |
|---|---|---|
| WP1 | [docs] introduce the v4 design and M5 execution contract | See commit body |
| WP2a | [bench] verify persistent warpgroup register transitions | See commit body |
| WP3 | [compiler] verify typed work and lease dependencies in warp IR | See commit body |
