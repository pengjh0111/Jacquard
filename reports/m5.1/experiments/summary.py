"""Build the numerical summary and the evidence for the final decisions."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import geometric_mean, median


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def select(items, **criteria):
    return [r for r in items if all(r[k] == str(v) for k, v in criteria.items())]


def geom(items, name):
    return geometric_mean(float(x[name]) for x in items)


def summary(out):
    a = rows(out / "E2/ablation.csv")
    points = rows(out / "E1/latency.csv")
    gaps = rows(out / "E4/gap.csv")
    estimates = rows(out / "E5/prediction.csv")
    stamps = rows(out / "E3/opening.csv")
    resources = rows(out / "results/resources.csv")
    phase = rows(out / "E4/workers.csv")
    widths = json.loads((out / "coverage.json").read_text())
    assert len(points) == len(gaps) == len(estimates) == len(stamps) == 300
    slower = select([r for r in gaps if float(r["gap_us"]) > 0])
    eligible = len(points) - len(slower)
    tables = []
    for w in ("W1", "W2", "W3", "W4", "W5"):
        p = select(points, workload=w)
        e = select(estimates, w=w)
        under = select(slower, w=w)
        count = Counter(x["dominant_estimate"] for x in under)
        assert len(p) == len(e) == 60
        tables.append(
            f"| {w} | {geom(p, 'speedup'):.4f}× | {geom(p, 'm5_speedup'):.3f}× | {len(under)} | {median(float(x['abs_error']) for x in e):.1%} | {median(float(x['worker_median']) for x in e):.1%} | {count.most_common(1)[0][0] if count else '—'} |"
        )

    def effect(name):
        return " and ".join(
            f"{geom(select(a, workload=w, case=name), 'speedup'):.4f}×" for w in ("W1", "W5")
        )

    def opening(w, route, b, key):
        return float(select(stamps, w=w, route=route, b=b)[0][key]) / 1000

    workers = select(phase, w="W1", route="natural", b=1)
    both = sum(int(x["w13_experts"]) > 0 and int(x["w2_experts"]) > 0 for x in workers)
    static = opening("W5", "natural", 1, "page")
    default = select(resources, case="default")
    assert all(
        int(x["stack_bytes"]) == int(x["spill_store_bytes"]) == int(x["spill_load_bytes"]) == 0
        for x in default
    )
    print(f"""M5.1 issues dependency-ready leases on two price axes, then reuses
a complete window for each fragment. The executable menu includes
token-major MMA, shared operands, self supply and delegation. The
compiler probes handlers and prices layouts using isolated measurements.
The [remediation plan](../../docs/plan/m5.1_plan.md) and
[design](../../docs/design.md) describe the intended and implemented paths.

On H800, the default schedule matched or beat the fastest admitted
external graph at **{eligible} of {len(points)} points**. Its geometric mean
speedup was **{geom(points, "speedup"):.4f}×** against that pointwise baseline and
**{geom(points, "m5_speedup"):.3f}×** against the isolated M5 reference.
[Every comparison](experiments/E1/latency.csv) includes the winning
method and version. [Slower cases](experiments/E4/slower.csv) include
the estimated sources of the gap and the next test for each point.

For W1 natural at one token, {both} of {len(workers)} workers owned work in
both projections. The ready-to-logits interval was
{opening("W1", "natural", 1, "x_to_logits"):.3f} µs. Counts to first page still took
{opening("W1", "natural", 1, "counts_to_page"):.3f} µs. Across W1 and W5 the three-group
layout beat the automatic two-group choice by {effect("mixed_auto")}
respectively. The model ranks these two layouts incorrectly. The [ablation](experiments/E2/results.md) changes the
compiled menu too, so it cannot isolate concurrency on its own.

The [clean gate](check.log) passed at 2115e37. All {len(default)} default
entries had zero stack and spills. The [field audit](experiments/E6/results.md)
records {len(widths)} paths. [Exceptions](#final-exceptions) include bounded
search, explicit pairing, a fairness assumption for repeated migration
and unavailable hardware counters.
@@
| Workload | Best graph / M5.1 | M5 / M5.1 | Slower points | Layer error | Worker error | Largest estimate most often |
|---|---:|---:|---:|---:|---:|---|
{chr(10).join(tables)}

Speedups are geometric means. Layer error is median absolute relative
error across all 60 points. Worker error is the median of case medians
without a controller. The last column covers slower points only.

![Latency comparison](experiments/E1/summary.svg)

For W1 uniform at B=1, the bootstrap took
{opening("W1", "uniform", 1, "bootstrap_local"):.3f} µs within a CTA. The first page
followed the earliest bootstrap by {opening("W1", "uniform", 1, "prime"):.3f} µs.
There were {select(stamps, w="W1", route="uniform", b=1)[0]["leases"]} leases.
For W5 natural at B=1, the first static page was issued at
{static:.3f} µs, {opening("W5", "natural", 1, "counts") - static:.3f} µs before counts.
[Opening data](experiments/E3/opening.csv) include all input sizes.

The calibrated choice put a single active frame on the default layout
and used the same packed token-major strategy across counts. A mixed
layout allows two frames and multiple row strategies. Holding the
mixed layout fixed, forcing its compute mode gives {effect("mixed_compute")}
on W1 and W5. The layout comparison is much larger. This suggests
measuring concurrent fragment service and the cost of switching frames
before changing any individual controller threshold.

The [worker timelines](experiments/E4/results.md) and
[gap ledger](experiments/E4/gap.csv) distinguish the pricing error
from the baseline latency difference. The signed residual was the largest of the eight terms at
{sum(r["dominant_estimate"] == "residual" for r in slower)} of {len(slower)} slower points. It includes intervals that the trace cannot attribute. A residual-dominated row
has an unresolved cause. Counter access failed with
[ERR_NVGPUCTRPERM](experiments/E4/counters.log). No DRAM or L2
traffic ratio is inferred from timestamps.
@@""")
    print(f"""- M5.1-D42 Evaluate the phase grain and controller defaults
  - Where: Prompt 5 §§4.3, 4.4, 5.6 and 7.2. The estimates in D38 precede these sensitivity tests.
  - Options: Alter the phase minimum, readiness prefetch, idle poll, migration, horizon, speed average, hysteresis, spin, batch, threshold or initial pool.
  - Choice: Keep the calibrated schedules as the reported default. Halving the minimum or removing migration helps some inputs and hurts others. A shorter batch is worth testing with concurrent frames. The threshold experiment has little effect with an empty initial pool.
  - Evidence: E2 ablation.csv, W1 then W5, 18 points each. half_min gives {effect("half_min")}, double_min {effect("double_min")}, prefetch_off {effect("prefetch_off")}, double_poll {effect("double_poll")}, migration_off {effect("migration_off")} and move_limit_1 {effect("move_limit_1")}. See horizon_0, horizon_2, H_0, H_2, alpha_16384, spin_1210, move_limit_8, pool_threshold_double and pool_fraction for the other single-field trials.
  - Impact: M6 needs separate remote dependency delays. M7 needs fresh price tables.
  - Commit: [reports] compare M5.1 graphs and audit scheduling claims

- M5.1-D43 Assess supply, shape, activation and mode selection
  - Where: Prompt 5 §§5.3, 5.5 and 6.2–6.4. D08–D16 give the provisional E0 choices.
  - Options: Restrict the menu, supply, activation, caps or preissue. Compare each sharing direction with its own single-group geometry.
  - Choice: Keep both supply methods and parallel packing. Retain both pair handlers for explicit schedules given pointwise wins, with the selection and pruning exception in Deviations. Report the automatically selected schedule and identify its ranking error. The mixed layout is the highest priority for new concurrent service measurements.
  - Evidence: E2 ablation.csv, W1 then W5. self gives {effect("self")}, delegate {effect("delegate")}, stream {effect("stream")}, outer {effect("outer")}, row_only {effect("row_only")}, preissue_off {effect("preissue_off")}, share_activation {effect("share_activation")}, share_weight {effect("share_weight")} and mixed_auto {effect("mixed_auto")}. The single-layout compute and stream comparisons isolate register modes within the mixed layout. The default uses one mode.
  - Impact: M6 needs to price contention during communication. M7 must repeat family and supply measurements for the new panel sizes.
  - Commit: [reports] compare M5.1 graphs and audit scheduling claims""")


if __name__ == "__main__":
    summary(Path(sys.argv[1]))
