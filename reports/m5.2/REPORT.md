# Jacquard M5.2 single-device experiments

## Summary

The independent reference is main at 76c16aa, with no local differences.
The historical E1 comparison used 2115e37 and a different H800.
No historical baseline time enters the new paired trials.

## WP0. Frozen regression sample

The [reference](results/reference.jsonl.gz) contains 48 W1/W5 points and
12 stress points (W4 and W2, natural and hot:8, B=1,64,1024). Each point
passed the original router checks where applicable and the expert oracle
on every rotated layer. The first layer also matched bitwise on repeat,
trace, plan and timing launches. All eight production entries had zero
stack and spills. GPU 3, UUID 5b5e235a-09a2-fe8b-7754-916b7eb85976,
CUDA 12.8, PyTorch 2.8.0+cu128, seed 919. See [environment](env.txt).

From the repository root in an isolated installation of the clean
revision under test, run the driver from this report checkout.

```bash
export CUDA_VISIBLE_DEVICES=3 JQ_CACHE=/tmp/jq45/cache25
export JQ_DIAG=$(mktemp -d)
bash "$REPORT/experiments/core/run.sh"
```

The scratch directory retains the full event arrays, plans and compiler
outputs. The archive retains per-point records and reduced event statistics.
Run `python reports/m5.2/rebuild.py` offline to regenerate [the table](results/core.csv).
Times are microseconds per invocation. ABBA here repeats identical arms
to detect drift. Each arm uses two traversals, five warmups and 50 samples.
The table uses the mean of the two pooled medians after one retry above
3% drift. No core point remained above 3%. W1 natural measured 345.664
at B=1 and 6916.816 at 1024. Across the core, median CTA bootstrap was
24.240 and last notification to exit was 43.824 in the timing build.
Median instrumentation changes relative to single-layer graph time were
−0.291% for timestamps, +9.194% for plan, +1.652% for trace and +4.813%
for timing. Different launches have independent time origins.

Timing records 75 through 78 identify a chain's first and last MMA, lease,
projection and change of owner. Same-lease and changed-lease groups are
exclusive. Cross-projection, migrated destination and first-pair flags
overlap those groups. A zero gap includes overlapping service.
Records 83 and 62 separate static and routed page submissions.
The finish mark denotes local completion. A notification is distinct
from a store. The default sample cannot identify transitions of a single
register mode. Trace intervals measure executor occupancy. Hardware
traffic, cache hit rates and instruction stalls remain unmeasured
(ERR_NVGPUCTRPERM, see env.txt).

## Interface and calibration audit

* The pinned Tawa compiler at ff67854 runs AssignGroups, PropagateGroups,
  canonicalization, TMEM insertion, insertion, splitting, Blackwell FA,
  async operations, optimization, indexing, depth and lowering under
  enable_warp_specialization in the NVIDIA backend. Section III's consumed
  operation follows the last asynchronous read. Jacquard's physical
  slot history survives a change of executor. Thread identities cannot
  be inferred from the upstream partitions.
* Production calibration has a cycle. The dispatch and prologue samplers
  in bench/calibrate/jqcalibrate/production.py compile entries. The driver
  probes registers separately but supplies the device-keyed profile to
  ChooseCapabilities before those samplers can produce a new profile.
  An empty profile therefore needs a separate measurement entry.
* Pinned vLLM 3badf95 has PluggableLayer, RoutedExperts.forward_modular
  and the modular quant method. Installed 0.11.0 has CustomOp.register_oot
  keyed by class name. Qwen3MoeSparseMoeBlock calls gate then FusedMoE,
  which calls quant_method.apply with logits. FusedMoE.select_experts
  returns weights, IDs and the zero-expert result. The unquantized loader
  owns [E,2I,H] gate then up and [E,H,I] down before postprocessing.
  The installed version has no RoutedExperts module.

## Test results

The reference gate passed 25 lit, 36 CUDA and 371 Python tests with one
optional skip. The report drivers passed ruff and offline regeneration.

## Deviations and open issues

This sample covers JQ only. It does not establish an external speedup or
isolate role lending. The empty-launch and fixed-address stage deletion
experiments, new full E1 and held-out selection results are outstanding.
