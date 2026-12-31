# Plan

Read this first. Only the owner changes the goal and the approach. Whoever closes a step updates the
status and the tasks in the same commit.

## Goal

Jacquard compiles one Mixture-of-Experts layer for expert-parallel inference. The input is a layer
description and a hardware description. The output is one persistent GPU kernel that counts, pulls,
multiplies, returns and combines, scheduled warp by warp.

In the end four things have to hold:

1. The generated kernel is as fast as the best hand-written fused kernel for the same layer.
2. It follows the routing of each batch. The schedule is chosen after the counts arrive.
3. New hardware needs only descriptions and leaf ops.
4. It runs inside SGLang, vLLM and TensorRT-LLM and improves TPOT or TTFT there.

## Approach

- **One description for all data movement.** A tileview says where a page lives, how it is encoded,
  which link reaches it and when it is ready. Reading weights, pulling remote activations and returning
  results are the same kind of action. Addresses, waits and fences are derived from the views.
- **Static where possible.** Shapes, registers and shared memory are known at compile time, so legal
  schedules are enumerated and checked there.
- **Dynamic in two places.** One choice per layer once the counts are in, and role changes at phase
  boundaries. Nothing changes inside the steady phase.
- **Load balance across GPUs is decided together with the schedule.**
- **Base optimizations are borrowed** from hand-written kernels. The contribution is the scheduling.

## Signs of drift

Stop and fix the interface when one of these appears:

- A new layer structure, encoding or GPU needs a change in the emitter.
- Changing a view or a schedule does not change the generated code.
- A GPU model, a rank count or a model name shows up in compiler, library or runtime code.
- A case is served by a second kernel or a fallback.
- Time goes into measurements, reports or tools that no task asks for.

## Status

| Part | State |
| --- | --- |
| Front end, dynamic_graph | Qwen3-MoE and GLM-4.5 checkpoints import. The activation is traced. |
| tileview, events | Views carry column axes, rank scope, scale layout and weight packing. |
| warp schedule | Iteration groups follow the schedule. R1 to R8 check resources and dependencies. |
| execplan, emitter | The emitter prints execplan instructions for four BF16 layer structures. |
| jq-lib | BF16 and scaled FP8. Both FP8 tile shapes pass direct and staged reads on one GPU. |
| Runtime | Rank-local buffers and symmetric windows. FP8 passes on two and four ranks with uneven inputs, empty sources and skewed routes. |
| Serving | Not started. |

## Tasks

### 1. Pipeline
- [x] Environment check, clean repository
- [x] GPU and link descriptions
- [x] Checkpoint front end, five graph ops, tileview, inferred dependencies
- [x] Warp schedules as data, checks R1 to R8
- [x] BF16 layer on one GPU

### 2. IR-driven code, FP8, multiple GPUs
- [x] Views carry the column axis, source ranks, scales and weight packing
- [x] execplan is a program, the emitter prints it op by op
- [x] Four layer structures run through one emitter
- [x] FP8 leaf ops, two tile shapes, Qwen3 and GLM on one GPU
- [x] Symmetric windows, two flags per rank pair, pull and return
- [x] Correct results at two rank counts, timings next to the reference kernel

### 3. Scheduling
- [ ] Several legal schedules in one kernel, one chosen per layer after the counts arrive
- [ ] Role changes at the start and the end of a layer, driven by arrivals
- [ ] Hot experts with replicas on several ranks, split decided with the schedule
- [ ] Each mechanism switched on by itself, on real and skewed routing

### 4. Serving and paper runs
- [ ] SGLang, then vLLM and TensorRT-LLM
- [ ] A second Hopper card with a different compute-to-link ratio, then Blackwell leaf ops
- [ ] Per-layer and end-to-end experiments

## Open questions

- Is one schedule always the best? If it is, choosing at run time has no value. Task 3 answers this on
  hardware with different compute-to-link ratios.
