# Jacquard — Agent Guide

Jacquard compiles one Mixture-of-Experts (MoE) layer into a single persistent GPU megakernel.
The compiler lowers a layer through four MLIR dialects (dynamic_graph -> tileview -> warp -> execplan)
and emits CUDA C++ that instantiates the hand-written warp-level library jq-lib.
Read docs/design.md before changing any interface.

## Rules

1. Parameterize. Layer properties come from MoESpec, hardware features from TargetSpec
   (targets/*.yaml), device instance values from DeviceInfo (queried at compile time), and
   tuning constants from compiler/config/policy.yaml. Never hard-code dtypes, shapes, GPU model
   names or device constants (SM count, shared-memory size, register-file size) in code.
2. No fallbacks. An unsupported combination fails at the earliest stage (importer, verifier,
   registry check) with an error that names the missing op, format or feature. Never route work
   to PyTorch, cuBLAS or any other kernel, and never add degraded code paths.
3. No redundant implementation. One implementation per behavior. No duplicate code paths,
   compatibility shims, unused options, speculative abstractions, commented-out code or dead code.
4. No redundant verification. Test each behavior once, at the lowest level where it is
   observable. Compiler and runtime code paths contain no self-checks against reference results;
   benchmarks and experiments do not re-verify correctness.
5. No build bookkeeping in the source tree. Do not generate build hashes, provenance or timestamp
   files, build-info manifests or changelogs. Logs, environment descriptions and measurement
   results belong only in reports/ (see Milestone reports). LLVM and CUTLASS are pinned only by
   git submodule commits. Runtime Python dependencies declare minimum versions; development tools
   in the dev extra are pinned exactly.
6. Layering. The compiler never emits intra-warp compute code: it instantiates jq-lib templates,
   fills task descriptors and emits role loops and constant tables. jq-lib knows nothing about the
   IR; the compiler learns about the library only through the registry manifest (ops.json).
7. Never modify the third-party sources (third_party/llvm-project, third_party/cutlass). Their
   build outputs go to the git-ignored third_party/build and third_party/install.
8. No name-based logic. Passes and the emitter derive behavior from IR types and attributes, never
   from comparisons against names of families, buffers, events, roles, channels, weights,
   domain variables or registry ops. Only the pass that creates a name chooses it.
9. Measured performance. A change made for performance cites an experiment in the milestone
   report with numbers before and after the change.
10. Calibration. Measured hardware quantities live only in calibration files produced by
    jq-calibrate (calibration/*.json). Legality checks never read calibration; only the cost
    model does. Source code and TargetSpec contain no measured values.
11. WGMMA code never crosses a non-inlined call boundary. The compile driver fails when ptxas
    reports C7509 or C7510.
12. Decisions. Record every choice a prompt leaves open at the time it is made, in the
    milestone report under Decisions and in docs/design.md under Decisions, in the format
    defined by the active prompt.
13. Schedules. Every scheduling parameter (capability set, register modes, pool sizes,
    controller count, runtime tables, thresholds and ablation switches) lives in the
    schedule. Runtime decisions are made only by the device scheduling functions in
    jq-lib (bootstrap, controller loop, worker selection) from those parameters.
    Passes, the emitter and all other jq-lib code read decisions and never choose.
    Only the capability chooser reads policy thresholds.
14. Baselines. Performance comparisons follow docs/benchmarking.md: same device, same
    data, CUDA graphs, tuned baseline configurations, recorded versions and an output
    check before timing.
15. No warp roles. Code never selects a kind of work by comparing a warp or warpgroup
    index. Work items carry capability requirements; executors take items through the
    worker selection function and capability masks. Index comparisons are allowed only
    to elect a leader or a lane within one item.
    A register mode may assign per-warpgroup register caps by warpgroup index; the work
    a group executes is still determined only by its capabilities and the selection
    function.

## Milestone reports

Every milestone prompt (M1.5, M2, ...) has a directory reports/<milestone>/ (lower case, for
example reports/m1.5/) that is committed together with the code of that milestone:

- REPORT.md: Summary; Implemented items (prompt section, status, commits); Deviations (every
  place where the implementation differs from the prompt: what, why, where, and the
  docs/design.md decision it created, if any); Test results (passed, failed and skipped per
  suite); Experiments (question, setup, exact commands, result tables, observations); Open issues.
- check.log: the output of git rev-parse HEAD followed by the complete output of
  scripts/check.sh, from a clean build (build/ removed) of the milestone's last code commit,
  with ANSI escape codes removed.
- env.txt: the output of scripts/env_report.sh, taken when the experiments run.
- experiments/<name>/: the driver of each experiment, with a run.sh that reproduces its results.
  Reusable measurement code lives in bench/, not here.
- results/: raw experiment outputs (JSON, CSV or text), at most 5 MB per file and 20 MB per
  milestone. Every result file records its command line, the git commit and whether the working
  tree was dirty. Results quoted in REPORT.md come from a clean tree.

Record each deviation in REPORT.md when it happens. A milestone is complete only when its report
is committed. Reports of earlier milestones change only to correct factual errors.

## Commits

- Format: `[scope] summary`, for example `[compiler] add tileview dialect`.
- Scopes: build, compiler, lib, runtime, frontend, tests, bench, reports, docs, scripts.
- English, imperative mood, at most 72 characters, no trailing period. Add a body only when the
  reason is not obvious, at most 3 lines.
- One logical change per commit. Never rewrite pushed history.
- Every commit passes scripts/check.sh on its own, and the milestone report lists each
  commit's gate result. Push at the end of every work package of the active prompt.
- Use only the repository owner's Git identity for authorship. Omit co-author trailers.
- Continue the active milestone through completion. Pause only for an unresolved environment
  blocker or conflicting requirements. Keep the implementation within the milestone prompt.

## Code style

- C++20 for compiler, runtime and jq-lib; format with the repository .clang-format.
- Python >= 3.10; lint and format with ruff (configured in pyproject.toml); type hints on public APIs.
- Code, comments, docs and commit messages in English.
- Error messages name the component (pass, op, file) and the offending value.
- No print debugging left in code; verbose compiler logging only when JQ_DEBUG=1.

## Tests

- tests/lit: dialect parsing, printing and verification, and every pass (FileCheck).
- tests/lib: one CUDA test per jq-lib op against a host reference.
- tests/e2e and tests/python: pytest against python/jacquard/reference.py.
- bench/ and reports/*/experiments/ measure performance only.
- Run scripts/check.sh before every commit.

## Build

- scripts/build_llvm.sh: builds the pinned LLVM/MLIR once into third_party/install/llvm.
- pip install -e .[dev] --no-build-isolation: builds compiler tools, runtime extension and lib tests.
- scripts/check.sh: build, lit, lib tests, pytest.
- scripts/env_report.sh: prints the GPU, driver, toolkit, Python packages and git state.

## Precedence

When instructions conflict: the current milestone prompt > docs/plan (technical plan, TODO) > docs/design.md > existing code.
Record every decision in docs/design.md and in the milestone report under Decisions.
Record every deviation in the milestone report under Deviations.
