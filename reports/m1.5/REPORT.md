# M1.5 Report

## Deviations

| # | Prompt section | What differs | Why | Where | Decision |
|---|---|---|---|---|---|
| 1 | 2.2, 11.2 | Captured both files at clean 40cfd71 before step 1 using the exact script subsequently committed in step 2. Moved the old build aside. Committed the records in step 3. | Preserve the original HEAD and the required commit order. Shell execution rejects recursive force deletion. | reports/m1 | none |
| 2 | 7.3 | Paths and inline JSON objects share one reader. | Preserve the required M1 round trip. | python/jacquard/spec.py | D1 |
| 3 | 8.2 | Fixed input seed 42 and per-layer routing seeds. Start sizing with two layers and store the layer count per bucket. | Natural routing needs an untimed launch to size the working set. | bench/jqbench | D2 |
| 4 | 4.7, 5.2 | Migrated domain enumeration, event space, dimension handling and notification kinds together with the tile types. | Removing string fields requires updating their readers in the same buildable change. | compiler/lib | D3 |
| 5 | 4.6, 5.3 | Constructed the typed argument array from the domain in step 12. Descriptor binding and K range derivation follow in step 13. | Keep the new argument type valid without an intermediate name parser. | TileToWarp.cpp | D4 |
| 6 | 5.2 | Added the IDs buffer reference to the scheduled plan. | The emitter needs this reference after the tile route plan is erased. | Sched.td, WarpToSched.cpp | D5 |
| 7 | 11.1 | Earlier incremental checks passed, but the first step 16 link showed that Ninja had reused stale objects. Restarted with an empty build directory and requested clean rechecks of steps 11–15. | A private working copy had preserved source mtimes. Changed the transfer to refresh modified files. | Local build only | none |
| 8 | 6.4 | Added three target identity fields to the scheduled kernel. | Manifest creation needs this metadata after removing TargetSpec from emission. | Sched.td and WarpToSched.cpp | D5a |
| 9 | 7.2, 9.5 | Adjusted cp.async publication timing for two slots in the policy test commit. | The new small_f16 depth-two test hung. A debug reproduction reported an mbarrier timeout. The producer needed a third slot before releasing the second while WGMMA still held the first. | lib/jq/l1/aref.cuh, tests/e2e/test_policy_variants.py | D5b |
| 10 | 8.3 | Increased each trace shard header to one 40-byte record. | Keep record indexing uniform across producer and reader. | WarpToSched.cpp, trace.cuh, tools/trace.py | D6 |
| 11 | 7.1, 11.1 | Split store verifier counterexamples into a follow-up to item 24 after item 28. | Coverage review found missing invalid store row sets, column variables and split references. | tests/lit/tile/verify.mlir | none |
| 12 | 8.2, 9.3–9.4 | Defined SM busy time as the union of compute warp intervals and the tail over active compute SMs. | Simultaneous warps overlap and idle SMs have no finish time. | bench/jqbench/trace.py | D7 |
| 13 | 8.2, 9.7 | Allow repeated --routing arguments to latency. | Both vLLM distributions must share one stamped output file. | bench/jqbench/latency.py | D8 |
| 14 | 9.6 | Use the slowest of three group leaders for each SM and phase, with a second barrier to delimit the interval. | Separate compute skew from the time to complete a transition. | experiments/e5_setmaxnreg | D9 |
