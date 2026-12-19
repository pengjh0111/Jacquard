# M5 runtime warp scheduling and control

## Summary

Work in progress on single-GPU BF16 execution. The reference revision is
0df8dd6. This report tracks [the v4 plan](../../docs/plan/technical_plan_v4.md)
and [its implementation checklist](../../docs/plan/todo_v4.md). The existing
M4.6 measurements describe the reference only.

## Progress

| TODO | Scope | Package | Status and revision |
|---|---|---|---|
| M5.1 | Warp IR and legality | WP3 | Pending |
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
| M5.13 | Register feasibility | WP2 | Pending |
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

## Deviations

Prompt 4 §16 stages the replacement of the existing execution path in
WP6. Rules 13 and 15 are the target contract for that replacement.
The M4.6 reference still contains fixed roles and per-size schedules.

## Test results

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
