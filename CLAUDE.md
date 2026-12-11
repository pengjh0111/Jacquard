# Jacquard — Agent Guide

Jacquard compiles one Mixture-of-Experts (MoE) layer into a single persistent GPU megakernel.
The compiler lowers a layer through four MLIR dialects (jq_graph -> jq_tile -> jq_warp -> jq_sched)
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
   benchmarks do not re-verify correctness.
5. No build bookkeeping. Do not generate build hashes, provenance or timestamp files, build-info
   manifests or changelogs. LLVM and CUTLASS are pinned only by git submodule commits; Python dependencies are
   pinned in pyproject.toml.
6. Layering. The compiler never emits intra-warp compute code: it instantiates jq-lib templates,
   fills task descriptors and emits role loops and constant tables. jq-lib knows nothing about the
   IR; the compiler learns about the library only through the registry manifest (ops.json).
7. Never modify the third-party sources (third_party/llvm-project, third_party/cutlass). Their build
   outputs go to the git-ignored third_party/build and third_party/install.

## Commits

- Format: `[scope] summary`, for example `[compiler] add jq_tile dialect`.
- Scopes: build, compiler, lib, runtime, frontend, tests, docs, scripts.
- English, imperative mood, at most 72 characters, no trailing period. Add a body only when the
  reason is not obvious, at most 3 lines.
- One logical change per commit. The tree builds and all tests pass at every commit.
- Use only the repository owner’s Git identity for authorship. Omit co-author trailers.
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
- Run scripts/check.sh before every commit.

## Build

- scripts/build_llvm.sh: builds the pinned LLVM/MLIR once into third_party/install/llvm.
- pip install -e .[dev] --no-build-isolation: builds compiler tools, runtime extension and lib tests.
- scripts/check.sh: build, lit, lib tests, pytest.

## Precedence

When instructions conflict: the current milestone prompt > docs/design.md > existing code.
Record any decision a prompt leaves open in docs/design.md under "Decisions".
