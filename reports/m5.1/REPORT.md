# M5.1 data movement and work distribution

## Summary

The [remediation plan](../../docs/plan/m5.1_plan.md) targets the latency
of the single-GPU BF16 implementation at c24225e. This report tracks
Prompt 5. No final performance or correctness result is available yet.

### Pipeline at the starting revision

1. The Python compile driver imports the graph, queries the device and
   passes the target, registry, policy and calibration to jq-compile.
   Graph normalization and layout establish routing, gate/up interleaving
   and tensor bindings. Tile lowering materializes the contractions,
   dependencies, activation strategies and legal MMA shapes.
2. ChooseCapabilities prices that menu. TileToWarp binds work types,
   modes, pools and lease lines. WarpWorkers binds the handlers.
   WarpToSched allocates events, tensor buffers and launch metadata.
   The emitter instantiates jq-lib, exports the schedule and runtime
   tables, and the driver builds and inspects the cubin.
3. Engine checks cooperative residency, binds tensor maps and launches
   a persistent CTA per SM. Opening distributes route and select through
   local queues. All CTAs acquire the expert counts. Bootstrap orders
   both projections on a single cost axis. The controller can transfer
   unissued work by CAS.
4. Dispatch expands bounded frames. Each page needs separate weight and
   activation tickets. A chain can reenter selection between MMA steps.
   Down projection readiness is checked after issue. Last arrivals merge
   FP32 partials, publish hidden rows and combine weighted outputs.
5. The existing price fit uses production chain intervals that include
   stalls. The new measurements must separate isolated service, ordinary
   graph latency, trace and lease diagnostics. The comparison protocol is
   in [benchmarking.md](../../docs/benchmarking.md).

## Progress

| Package | Scope | Status |
|---|---|---|
| WP1 | Archive, executor rule and tracking | Included in this revision |
| WP2 | Isolated reference and route attribution | Pending |
| WP3 | Fragment primitives and numerical tests | Pending |
| WP4 | E0 and assembler probe | Pending |
| WP5 | Opening and phase bootstrap | Pending |
| WP6 | Worker cutover | Pending |
| WP7 | Modes, families and activation | Pending |
| WP8 | Parallel controller | Pending |
| WP9 | Chooser and schedule v3 | Pending |
| WP10 | Isolated calibration and cost model | Pending |
| WP11 | Removal and design audit | Pending |
| WP12 | Coverage and clean verification | Pending |
| WP13 | Final campaign and audit | Pending |

### Prompt 5 issue ledger

| # | M5 issue | Implementation area | Required evidence | Status |
|---|---|---|---|---|
| 1 | Per-page dispatch | Fragment loop and window | E0, E3, E1 | Pending |
| 2 | Disjoint projection owners | Bootstrap and dependency gate | E4 | Pending |
| 3 | Width limits and repeated weight reads | Variant menu and key order | Probe, E1, E4 | Pending |
| 4 | Serial packing | Gather and packing | E0, E1 | Pending |
| 5 | Router and first issue latency | Opening and bootstrap | WP2, E3 | Pending |
| 6 | Global polling in selection | Local accounting | Audit 8, E3 | Pending |
| 7 | Serial controller and single transfer | Controller and inbox | E3, E2 | Pending |
| 8 | Waiting in price estimates | Calibration and model | E5 | Pending |
| 9 | Coarse small-batch leases | Phase targets | E2, E4 | Pending |
| 10 | Identical executor shapes | Register modes | E2 | Pending |
| 11 | Contention under open masks | Fragment selection | E2 | Pending |
| 12 | Instrumentation overhead | Runtime timestamps and trace | E6 | Pending |
| 13 | Late shared work | Static preissue | W5 E3 | Pending |
| 14 | Incomplete bandwidth grid | Stream calibration | E0, WP10 | Pending |
| 15 | FP32 combine traffic | BF16 slots and ordered vector sum | E4, E6 | Pending |

## Decisions

## Deviations

Prompt 5 §9.3 supersedes the schedule v2 reference in the plan.
The replacement format is v3. Sections 3.5 and 4.4 require parallel
first issue and complete window acquisition before CAS. They supersede
the single-thread, CAS-first description in plan §3.4. The phase key
in §4.2 also places shared work first within each projection. Sections
14–15 reserve the full comparison for the final revision. The earlier
M5 performance thresholds do not apply.

## Test results

Pending clean verification. No tolerances changed.

## Experiments

| Study | Setup | Results | Observations |
|---|---|---|---|
| E0 | Controlled fragment and stream sweeps | Pending | Pending |
| E1 | Matched graph latency | Pending | Pending |
| E2 | Single-field controls | Pending | Pending |
| E3 | Opening and mechanism timestamps | Pending | Pending |
| E4 | Worker timelines and attribution | Pending | Pending |
| E5 | Service and prediction errors | Pending | Pending |
| E6 | Correctness and instrumentation | Pending | Pending |

## Gap analysis

Pending the matched baseline campaign.

## Open issues

The issue ledger records outstanding work.

## Self-check

Pending the final source and data audit.

## Commits

| Package | Subject | Gate |
|---|---|---|
| WP1 | [docs] archive the M5.1 plan and clarify register cap lookup | Result and elapsed time in the commit body |
