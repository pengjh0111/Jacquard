# Jacquard: agent guide

Jacquard compiles one Mixture-of-Experts layer for expert-parallel inference into a single
persistent GPU kernel and schedules it at warp granularity.
Pipeline: dynamic_graph -> tileview -> warp -> execplan -> CUDA that calls jq-lib leaf ops.
Read docs/design.md before changing an interface.

## How to work

1. docs/plan.md holds the goal, the approach, the status and the tasks. Read it before anything else
   and update status and tasks in the commit that closes a step. Only the owner changes the goal and
   the approach. Stay inside the active prompt.
2. Each step has one deliverable and one check. Stop when the check passes.
3. A task is DONE or OPEN. The closing report is one page in the chat, not a file in the repo.
4. Do not create ledgers, audits, probes, witnesses, replay archives or extra benchmarks.
5. One test per behavior, at the lowest level where it is visible. Run the affected tests before
   a commit and scripts/check.sh once when the prompt closes.
6. Borrow base optimizations from the references named in the prompt and keep their license
   notices in the file header. Do not derive or benchmark them again.
7. Locate before you fix. Name the role, the source line and the value behind a failure first. A
   change made without that is no attempt. If three located fixes fail, park the case, finish
   everything that does not depend on it, then report what you saw and ruled out.

## Rules for the code

1. No fallbacks. An unsupported case fails at compile time and names what is missing.
2. No hardware constants. The compiler knows a GPU only through targets/gpu/*.yaml and a link only
   through targets/link/*.yaml. The rank count is a compile option. SM counts are queried.
   No GPU product name appears in compiler/, lib/, python/ or runtime/.
3. No name-based logic. Passes and the emitter act on types and attributes, never on the names of
   buffers, actions, roles or ops.
4. The IR decides the code. Views give addresses and dependencies, the warp schedule gives roles and
   order, execplan is the program. Every loop, wait, signal, fence and leaf call in a kernel is an
   execplan op. The emitter prints these ops one by one and includes neither Tile.h nor Warp.h.
   jq-lib knows nothing about the IR. The compiler learns about leaf ops only from ops.json.
5. Warp roles are fixed inside a phase. A warp changes role only at a phase boundary that
   jq-check-schedule accepted.
6. WGMMA code never crosses a non-inlined call. The driver fails on C7509, C7510, spills and
   stack use.
7. One implementation per behavior. No dead code, compatibility shims, unused options or
   placeholder branches.
8. Never modify third_party sources.
9. A new layer structure, encoding or GPU never needs a change in the emitter. If it does, fix the IR
   or the lowering.
10. Roles and phases exchange state only through shared or global memory. A role program builds its
    own state from the kernel arguments and passes no variable to another one.

## Style

- C++20 with the repository .clang-format. Python >= 3.10, ruff, type hints on public APIs.
- Code, comments, docs and commit messages in English.
- An error message names the pass or op and the offending value.

## Commits

- `[scope] summary`, imperative, at most 72 characters. Scopes: build, compiler, lib, runtime,
  frontend, tests, docs, scripts.
- One logical change per commit. Never rewrite pushed history.
- Use the repository owner's Git identity. No co-author trailers.

## Build

- scripts/check_env.py checks the machine and the container.
- scripts/build_llvm.sh builds the pinned LLVM and MLIR once.
- scripts/build.sh builds the compiler, the runtime and the library tests.
- scripts/check.sh runs the build, lit, library tests and pytest.

## Precedence

The active prompt, then this file, then docs/plan.md, then docs/design.md, then the code.
