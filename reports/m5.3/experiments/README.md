# M5.3 reproduction

## Archived evidence

Run from a checkout containing this report with Python 3.10+ and NumPy.

```sh
bash reports/m5.3/experiments/rebuild.sh
```

This checks the complete key sets, clean revisions, oracle, machine resource observations, plan equality, mutations, serving hits and size limits. It prints mechanism statistics and rebuilds results/release.csv from release.jsonl.gz. Rebuilding requires no CUDA device or framework. Medians are per invocation in microseconds. Values marked ns are device global timer observations. Each ABBA array is in chronological order, including a retry where needed. Use the last attempt and compute the ratio of the two medians. In the mechanism archives A and B each contain p10, median and p90. A second pair using the same arm can have a different median. The release archive holds the native per-method configuration, round medians, pooled percentiles, clocks and exclusions. It does not retain 100 individual event samples per method.

## Native installations

Use the exact source revisions in the next table, one clean detached worktree and one editable Python environment per revision. Keep the driver directory at the published report revision. Run the drivers from the **root of the worktree under test**. Never copy the drivers into a historical tree. An example for one revision follows. The local toolchain must find nvcc and cuobjdump, the pinned MLIR installation and the devices described in env.txt. Use a Torch 2.8.0+cu128 environment and an empty writable scratch volume outside all source trees. The environment used here shared the pinned LLVM installation and CUTLASS headers read-only between worktrees.

```bash
export E="$PWD/reports/m5.3/experiments"
export LAB=/scratch/jacquard53
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
export JQ_CACHE="$LAB/inputs" CACHE_CHECK="$LAB/cache-check"
unset VLLM_PLUGINS JQ_VLLM PYTHONPATH JQ_LAYOUT
mkdir -p "$JQ_CACHE"
git worktree add --detach "$LAB/final" 20b3dfd
cd "$LAB/final"
git submodule update --init --recursive
export JQ_DIAG="$LAB/capture-final" XDG_CACHE_HOME="$LAB/cache-final"
mkdir -p "$JQ_DIAG"
python -m venv --system-site-packages "$LAB/env-final"
export PATH="$LAB/env-final/bin:$PATH"
scripts/build_llvm.sh
scripts/build.sh
git status --porcelain
```

Use a new shell for each installation and change final to the chosen checkout label throughout. Leave JQ_CACHE shared for deterministic canonical weights and inputs. It must contain no files from other benchmark versions. The Dataset class writes inputs on demand. Mechanism and oracle seed is 919. Release seed is 7301. The extended regression uses a separate deterministic cache to avoid simultaneous writers. Keep one idle GPU per running experiment and the same GPU for every comparison pair. Use independent invocations of the service, peer and release scripts so that the plugin cannot be active during a peer measurement.

The external interpreter inventory and tuned files are read through bench/compare/run.py and bench/compare/configs. Reproduce the paths and versions recorded in release-env.json. The separate peer trial uses the SGLang interpreter there. Reproducing a missing backend requires its own environment. An installation without that backend cannot establish its ranking.

## Command order

Each cell below gives the exact argument to `bash "$E/…"` as a path followed by any arguments. The native historical commands beginning with reports/ run directly with bash. Keep the scratch directory for the next row at the same revision. Set PREVIOUS to the absolute original capture directory for all after and audit invocations. Use a fresh OUT for each standalone profile or release. Prefix reuses the service output. Some recorded scratch file names begin with /tmp/jq53/work or /tmp/jq53. They identify the corresponding drivers here during development. Commands in the archives identify the measured clean code tree, independently of the directory holding the diagnostic scripts.

| Worktree | Commands in order | Material to retain |
|---|---|---|
| base, 7043f76 | heddle/run.sh before, oracle/run.sh before, arms/run.sh base | Native R, equality tensors, cache, normalized IR, reference oracle, peer and core |
| base | coverage/run.sh > "$JQ_DIAG/coverage.json" | CPU edge replay of historical logical.jsonl.xz |
| rename, a1d6096 | heddle/run.sh after | Rejection of the obsolete cache entry, ten normalized comparisons and oracle |
| fixed, c62a7e1 | arms/run.sh fixed, arms/diagnose.sh | Four-arm controls, frozen routes, timing, plan, trace and reduced gaps |
| fixed | sweep/run.sh variants, sweep/run.sh shape, pressure/run.sh, opening/run.sh, vector/run.sh, few/run.sh | Independent implementation contrasts using the same F1/F2 artifacts |
| view, c0ffa2d | sweep/run.sh slice | Whole and sliced scopes in each dispatch |
| mutation, 2bdeceb | mutations/run.sh | Native snapshot 07 and 08 mutations, generated diffs and executions |
| priced, f0ce49d | cooperation/run.sh, grid/run.sh, panels/run.sh | Capabilities, scheduling factors and physical sharing |
| final, 20b3dfd | oracle/run.sh after, audit/run.sh | New defaults, cross-revision equality, runtime and cubin audit, layer memcheck |
| final | reports/m5.2/experiments/opening/run.sh, storage/run.sh, units/run.sh, segments/run.sh, split/run.sh | Isolated prefix stages, shared storage, individual blocks, segment counters and actual split placement |
| final | regression/run.sh, handoff/run.sh, tail/run.sh, pages/run.sh | Fixed vs queue policies, frame history and follow-up on the release inputs |
| final | safety/run.sh | Four low-level memchecks |
| final | service/run.sh, service/prefix.sh | Installed wheel, graph trace, matched-prefix generation |
| final | release/run.sh | Full 300-key release. Set ORIGINAL_PYTHON to the native base interpreter |
| priced | regions/run.sh | SGLang 0.5.5 node profiles on already generated seed 919 data |
| fixed | arms/hot.sh | Separate hot layer-zero controls for F0, F1, F2 and SGLang |
| final | nodes/run.sh, watchdog/run.sh | Independent graph-node counts and mapped worker state |

The pages driver expects Q and L0 from regression and the oracle. The tail driver expects the Q and reserve artifacts made by regression. Run it in a subshell with a separate JQ_CACHE, leaving the original seed 919 directory available to subsequent drivers. The watchdog also reads JQ_CACHE and requires a runtime able to register a memory-mapped host file. The service overlay reads VLLM_SITE and the regions driver reads SGLANG_PYTHON if set. The low-level tests use the locally built CUDA test executables. Confirm counter access separately with

```sh
ncu --metrics lts__t_bytes.sum,dram__bytes_read.sum --launch-count 1 build/tests/lib/test_page_pool
```

The compiled phase, issue and supply experiments write overrides under JQ_DIAG, outside the production checkout. Start from an empty diagnostic directory on any source or option change. The setup for release, using native base and final Python installations, is

```sh
export ORIGINAL_PYTHON="$LAB/env-base/bin/python"
export OUT="$LAB/release"
bash "$E/release/run.sh"
```

For archival, keep release.jsonl.gz, release.csv and env.json as release-env.json. Other JSONL archives are the native compressed driver output or a concatenation of stamped cases. Example commands for named experiments follow.

```sh
python "$E/archive.py" "$LAB/capture-fixed/arms" '*.json' "$LAB/arms.jsonl.gz"
python "$E/archive.py" "$LAB/capture-final/regression" '*.json' "$LAB/regression.jsonl.gz"
python "$E/archive.py" "$LAB/capture-final" 'handoff-*.json' "$LAB/handoff.jsonl.gz"
python "$E/archive.py" "$LAB/capture-final" 'split-*.json' "$LAB/split.jsonl.gz"
python "$E/archive.py" "$LAB/capture-final/sweep" '*-segments.json' "$LAB/segments.jsonl.gz"
python "$E/arms/timeline.py" "$LAB/capture-base" "$LAB/R-gaps.jsonl.gz"
```

All snapshot, plan and device recording runs are separate from uninstrumented timing. Keep one root per revision and retain plans and sqlite traces locally for deeper inspection. The checked-in records contain aggregate statistics and representative samples. The repository excludes tensors, compiled images, complete per-page debug recordings and raw profiler databases.

## Diagnostic formats

* In gaps, sample columns are global warp leader, frame key, lease, first full, first math, terminal wait and epilogue. The first element of a distribution is the count. Remaining values are p10, p50 and p90 in ns.
* In handoff the frame key is monotone within a CTA for one invocation. Use the epoch field to separate invocations. Each sample has CTA, local warp leader, key, lease, unit, part, first K page, page count, projection, expert, variant, strategy, window base, then timestamps for allocation, claim, first full, first math, final step issued, drain, epilogue and physical return. The diagnostic adds IDs 130 through 136 for return, last issue observation, unit, page and part, variant with strategy and window, epoch, and the valid-prefix read. Each stream has capacity 65,536 and the host refuses an overflow.
* In handoff, masks_ns bins **disjoint** gaps in the union of all group math intervals within one CTA between its first and last math. Bits from low to high denote observed dependency failure, failed queue lock, empty queue, ineligible queue, full frames, successor window failure and first window failure. A sample may have several bits. A zero mask means no listed failure was observed. No bit apportions the interval among possible causes. Counts span all CTAs and do not add up to a layer duration.
* In split the sample columns are the two lease IDs, the two global warp leaders and their respective first math and drain timestamps in ns. Part pairs share a tile. For forced placement the verifier checks the cyclic mapping and per-lease executor directly. The standard verifier handles the original contiguous plan.
* Watchdog field order lives in watchdog/progress.py. An odd sequence means an unfinished publication. UINT_MAX marks absent fields or a busy queue. The wait base plus expert and K range identify the candidate producer range. The cursor may already have advanced at the next snapshot. No polling decision depends on this host view.
