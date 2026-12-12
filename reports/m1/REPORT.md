# M1 Report

## Summary

M1 delivered one persistent kernel for BF16 and F16 MoE layers. The clean rebuild of 40cfd71 passed every enabled test. E1 below records the first comparable cold-weight measurements, ranging from 90.629 to 891.568 µs per call across the nine buckets (results/e1_latency.json, rows[].latency_us.median). The audit found stream, typing, parameterization and test gaps. Real checkpoint coverage remains conditional on a local checkpoint.

## Implemented items

| Prompt section | Item | Status | Commits |
|---|---|---|---|
| 0 | End-to-end compilation | done | 40cfd71 |
| 1 | Agent rules | done | 8829cb5 |
| 2.1 | Build environment | done | e6bc3f4 |
| 2.2 | LLVM and CUTLASS submodules | done | 7416d6d |
| 2.3 | LLVM build | done | 3ef0d05 |
| 2.4 | Packaging and dependencies | partial | e6bc3f4, 334db26 |
| 2.5 | Target descriptions | done | d2edfd9 |
| 2.6 | Formatting and checks | done | e6bc3f4 |
| 2.7 | Smoke tests | done | e6bc3f4, 451e575 |
| 3 | Repository structure | done | 8829cb5, 4e072af |
| 4.1 | Layer schema | done | 451e575 |
| 4.2 | Target schema | done | d2edfd9 |
| 4.3 | Device query | done | 451e575 |
| 4.4 | Policy and overrides | done | d2edfd9, 451e575 |
| 4.5 | Derived limits | partial | d2edfd9 |
| 4.6 | Compile-time checks | done | cad8c97, 6a71aed, fb8ea19 |
| 5.1 | Graph types | done | d968783 |
| 5.2 | Graph operators | done | d968783, bf08659 |
| 5.3 | Import forms | done | 03f9a30 |
| 5.4 | Normalization and layout | done | 875cbe5 |
| 6.1 | Buffer and event declarations | partial | cad8c97 |
| 6.2 | Domains and micro-ops | partial | cad8c97 |
| 6.3 | Family construction | partial | cad8c97 |
| 6.4 | Event derivation | partial | df3e6e4, bf08659 |
| 7.1 | Roles and channels | partial | 6a71aed |
| 7.2 | Placement and layout | partial | fb8ea19 |
| 8.1 | Pass pipeline | done | b3199bf |
| 8.2 | Graph and tile lowering | partial | cad8c97, df3e6e4 |
| 8.3 | Registry and role selection | partial | 6a71aed |
| 8.4 | Schedule generation | partial | fb8ea19 |
| 9.1 | Kernel ABI | done | 637142c |
| 9.2 | Role initialization | done | 6ea11ee |
| 9.3 | Control loop | done | b3199bf |
| 9.4 | Task ring | done | 637142c |
| 9.5 | Operand channels | done | ef2660d, f793594 |
| 9.6 | Event waits and reset | partial | b3199bf |
| 9.7 | Debug and trace | done | 4e3e16a, 40cfd71 |
| 10.1 | PTX wrappers | done | 637142c |
| 10.2 | Runtime objects | done | 637142c |
| 10.3 | Warp library | done | ef2660d, f793594, 4e1b4ee |
| 10.4 | Registry manifest | done | 32f4b31 |
| 10.5 | Library tests | partial | f793594 |
| 11.1 | CSR planning | done | 4e1b4ee |
| 11.2 | Router selection | done | 4e1b4ee |
| 11.3 | Combination | done | 4e1b4ee |
| 11.4 | Task parameters | partial | 6a71aed |
| 11.5 | Weight layout | done | b4fe493 |
| 12.1 | CUDA emission | partial | b3199bf |
| 12.2 | Manifest | partial | b3199bf |
| 12.3 | Python driver | done | b4fe493, 24432f6 |
| 13.1 | CUDA runtime | partial | b4fe493 |
| 13.2 | Engine | done | b4fe493 |
| 13.3 | Packer | done | b4fe493 |
| 13.4 | Frontend | done | 3f36411, 03f9a30 |
| 13.5 | Reference | done | 3f36411 |
| 13.6 | Public API | done | b4fe493 |
| 14.1 | Compiler assertions | partial | cad8c97, df3e6e4 |
| 14.2 | Library coverage | partial | f793594 |
| 14.3 | Python coverage | done | 03f9a30, b4fe493 |
| 14.4 | End-to-end matrix | partial | 7d3c44f, cffe5bf |
| 14.5 | Shared numerical assertions | done | 7d3c44f |
| 14.6 | Acceptance on resident GPU | done | 40cfd71 |
| 15.1 | Per-commit verification | partial | 8829cb5–40cfd71 |
| 15.2 | Toolchain adjustments | done | 6ea11ee, 334db26 |
| 15.3 | Final checks | done | 40cfd71 |
| 15.4 | Delivery summary | done | 40cfd71 |

## Deviations

Decision labels below identify the corresponding Decisions paragraphs in docs/design.md at 40cfd71.

| # | Prompt section | What differs | Why | Where | Decision |
|---|---|---|---|---|---|
| 1 | 13.1 | Engine binds its first launch stream. | Enforces serialization too strictly. | runtime/csrc/launch.cpp, current == stream | none |
| 2 | 14.4 | Warmup and capture use one side stream. | This masks finding 1. | tests/e2e/test_cuda_graph.py | none |
| 3 | 2.4 | torch==2.8.0, numpy==2.2.6, pyyaml==6.0.3 | Pinned to build environment. | pyproject.toml | Build pins |
| 4 | 6–7 | String kinds and unchecked variable names print differently. | Generic ODS fields omit domain semantics. | compiler/include/jq/Dialect/{Tile,Warp,Sched} | MLIR symbols |
| 5 | 6–8, 11.4, 12 | Behavior depends on family, buffer, weight, event, role, channel and variable names. | Lowering relies on the original naming convention. | M1.5 §5.2 inventory, TileEvents through CudaEmitter | none |
| 6 | 8.3 | Selects eight implementations by name. | Registry lacks a micro-op key. | TileToWarp.cpp | none |
| 7 | 7.1, 8.3 | Hard-coded producer warps 0–3 and compute from 4. | Fixed stream set. | TileToWarp.cpp | none |
| 8 | 9.6 | Only the first ComputeThreads rows notify. | BM 128 and two compute groups hide this bound. | CudaEmitter.cpp | none |
| 9 | 4.5 | Derived checks MMA family and realloc, emitter checks realloc alone. | Duplicated decision. | Derived.cpp, CudaEmitter.cpp | none |
| 10 | 14.1 | Tile tests omit precise extents and count targets. | Presence checks only. | tests/lit/tile | none |
| 11 | 10.5 | MMA test uses a literal template list. | Coverage follows defaults. | tests/lib/test_mma_chain_ss.cu | none |
| 12 | 15.1 | 30 commits in about 83 minutes. The one-second gap between 334db26 and 4e072af precludes a fresh complete check between them. | Intermediate commits lack a reliable per-commit acceptance record. | git log | Initial repository |
| 13 | 3, 15 | No LICENSE. File and syntax checks for the first three changes. | Empty remote, owner choice, check script introduced in step 4. | repository root | Initial repository |
| 14 | 2.4 | Host manifest shares the test architecture option. | nvcc parses device headers. Restore CUDA flags after Torch discovery. | CMakeLists.txt, lib | Build pins |
| 15 | 6–7 | Separate family namespace, implicit role-local state and offset-length pairs. | Buffer and family symbols collide in one MLIR table. Role regions carry ordering. | compiler | MLIR symbols |
| 16 | 5.4, 8.1 | Whitespace-separated pass options and local debug flag handling. | LLVM pass parser and global debug option. | compiler/tools | MLIR pass options |
| 17 | 13.4 | Capture upper bound max(3, Bmax), explicit buckets for exported programs and arguments ordered by role. | PyTorch rejects equal Dim limits. Export loses discrete buckets. | python/jacquard/frontend, driver.py | PyTorch 2.8 |
| 18 | 4.6 | Minimum two operand stages and top-k task size divides Nmax. | Outstanding operations and one partials dependency per task. | compiler/lib | Pipeline |
| 19 | 9.2, 12.1 | Qualified warpSize and branch-local register changes. | CUDA name collision and ptxas discarding instructions on early convergence. | CudaEmitter.cpp | Emitter |
| 20 | 13.1 | Private extension takes capability, tensor-map box and trace range. | Python owns manifest parsing. | runtime/csrc | Runtime extension |
| 21 | 2.5 | Target attributes include multicast and register reallocation for the secondary ISA. | CUDA 12.8 assembler accepts them. Only asynchronous warpgroup execution tested. | targets | Secondary descriptor |

## Test results

Source [check.log](check.log) at 40cfd7178060b2d83e1dd452b4631c350a998587. Pytest reports the combined total. The split follows the collected M1 cases. The checkpoint path was unset.

| Suite | Passed | Failed | Skipped |
|---|---|---|---|
| lit | 18 | 0 | 0 |
| lib | 10 | 0 | 0 |
| pytest tests/python | 28 | 0 | 0 |
| pytest tests/e2e | 28 | 0 | 1 |

## Experiments

### E1 latency baseline

- Question. What latency does the delivered kernel achieve against compulsory traffic?
- Setup. Qwen3, internal natural routing, full buckets, default policy. Eager warmup on one engine stream, two passes over independent layers per graph, five warmup and 50 timed replays. Compiler, library and runtime match 40cfd71.
- Command. Run `reports/m1/experiments/e1_latency/run.sh` at d9b1f34 from the repository root with the driver from this report.
- Source. [results/e1_latency.json](results/e1_latency.json), rows keyed by bucket. Columns use active_experts, latency_us.median, p10, p90, sol_us and ratio.

| Bucket | Active experts | Median µs | p10 µs | p90 µs | SoL µs | Ratio |
|---|---|---|---|---|---|---|
| 1 | 8 | 90.629 | 87.374 | 91.265 | 25.015 | 3.623 |
| 2 | 15 | 119.104 | 118.575 | 124.617 | 46.753 | 2.547 |
| 4 | 29.5 | 187.692 | 186.938 | 188.393 | 91.782 | 2.045 |
| 8 | 51 | 287.404 | 286.837 | 288.317 | 158.551 | 1.813 |
| 16 | 83 | 451.272 | 450.677 | 452.174 | 257.934 | 1.750 |
| 32 | 112 | 579.748 | 579.084 | 580.554 | 348.023 | 1.666 |
| 64 | 126 | 643.636 | 642.980 | 644.435 | 391.581 | 1.644 |
| 128 | 128 | 664.216 | 662.727 | 665.074 | 397.965 | 1.669 |
| 256 | 128 | 891.568 | 887.744 | 894.917 | 398.312 | 2.238 |

- Measured. The highest median-to-bound ratio occurs at bucket 1.
- Interpretation. That bucket has the largest relative gap to this bandwidth bound. E1 alone cannot attribute the gap to a phase.

## Open issues

- Findings 1–3 affect deployment and graph capture. M1.5 §3 addresses the runtime, test and dependency constraints.
- Findings 4–9 affect typed lowering, task descriptors, ABI bindings, registry selection and notifications. M1.5 §§4–6 address these limitations.
- Findings 10–11 leave boundary and policy cases unchecked. M1.5 §7 expands coverage.
- Finding 12 makes intermediate M1 commits unsuitable for bisect. Use 40cfd71 as the verified baseline and enforce the M1.5 §1 check rule going forward.
