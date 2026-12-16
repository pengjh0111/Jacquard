"""Two passes over the manual candidates. Winners never update the rule chooser."""

import argparse
import json
import signal
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import monotonic

import jacquard as jq
import torch
from compare.workloads import SPECS, transfer
from jqbench import ablate, bandwidth, engines, env, latency

TRACE_OPTIONS = {"trace.records_per_warp": 12288}
ROUTES = ("natural", "uniform", "zipf:1.2", "hot:8")


def matrix(key: str) -> tuple:
    if key == "W1":
        return tuple(2**i for i in range(11)), ROUTES
    return (1, 8, 64, 256, 1024), ("natural", "hot:8")


def template(b: int) -> dict:
    # Retain the rule's legal ring geometry for each projection shape.
    claims = 8 <= b <= 32
    share = 0.1 if claims else 0
    return {
        "compile": {"claims": {"enabled": claims}},
        "runtime": {
            "partition": {"rule": "cost", "static_load": "derived"},
            "claims": {"phi": {"w13": share, "w2": share}, "lookahead": int(claims)},
            "blocks": "fit" if b >= 64 else "uniform",
            "expert_order": "count_desc" if b >= 64 else "id",
            "traversal": "temporal" if b >= 512 else "spatial",
        },
    }


def menu(b: int) -> dict:
    widths = [[8], [8, 16, 32]] if b <= 32 else [[8, 16, 32, 64], [16, 32, 64, 128], [64, 128, 256]]
    return {
        "compile.kernel.page_k": [64, 128, 256],
        "compile.kernel.depth": [2, 3, 4],
        "compile.kernel.widths": widths,
        "compile.kernel.pair": [1, 2],
        "compile.kernel.states": [1, 2],
        "compile.kernel.act.mode.w13": ["stream", "resident"],
        "compile.kernel.act.mode.w2": ["stream", "resident"],
        "compile.kernel.act.depth": [2, 3],
        "compile.kernel.act.warps": [1, 2],
        "compile.kernel.mma_inflight": [1, 2],
        "compile.prologue.router.splits": [1, 2, 4, 8],
        "compile.prologue.select.placement": ["replicated", "distributed"],
        "compile.prefix": [
            {"assignment": "modulo", "form": form, "pages": pages}
            for form, pages in (("none", 0), ("l2", 1), ("l2", 2), ("ring", 1), ("ring", 2))
        ],
        "compile.kernel.cluster": [1, 2],
        "compile.static.placement": ["round_robin", "packed", "lpt"],
        "runtime.partition.rule": ["equal_pages", "cost"],
        "runtime.expert_order": ["id", "count_desc"],
        "runtime.order": ["phase", "merged"],
        "runtime.traversal": ["spatial", "temporal"],
        "runtime.blocks": ["uniform", "fit"],
        **{f"runtime.snap.{c}": [0, 0.25, 0.5, 1] for c in ("cta", "cluster", "global")},
        "runtime.claims.phi": [{"w13": p, "w2": p} for p in (0, 0.05, 0.1, 0.2)],
        "runtime.claims.lookahead": [0, 1],
        **{
            f"runtime.cache.{line}.weight": ["normal", "first", "last", "reuse"]
            for line in ("w13", "w2")
        },
        **{f"runtime.cache.{line}.act": ["normal", "first", "last"] for line in ("w13", "w2")},
    }


class BudgetExpired(Exception):
    pass


def expire(*_) -> None:
    raise BudgetExpired


class Trial:
    """Keep only the current pair of normal and traced engines resident."""

    def __init__(self, key: str, b: int, dist: str, rate: float):
        self.b = b
        self.dist = dist
        self.rate = rate
        self.mode = "internal" if dist == "natural" else "external"
        self.spec = engines.routed(
            replace(jq.MoESpec.from_json(SPECS[key]), buckets=(b,)), self.mode
        )
        self.compiled = None
        self.instances = {}
        self.layers = 2

    def engine(self, cfg: dict, trace: bool):
        if self.compiled != cfg["compile"]:
            self.instances.clear()
            self.compiled = cfg["compile"]
        if trace not in self.instances:
            self.instances[trace] = engines.jacquard(
                self.spec,
                self.mode,
                TRACE_OPTIONS if trace else {},
                1 if trace else self.layers,
                trace,
                schedule={"compile": self.compiled},
            )
        engine, stream = self.instances[trace]
        with torch.cuda.stream(stream):
            engine.set_runtime_schedule(self.b, cfg["runtime"])
        return engine, stream

    def evaluate(self, cfg: dict, repeats: int = 2, detail: bool = False) -> dict:
        samples = []
        seen = set()
        while len(samples) < repeats:
            engine, stream = self.engine(cfg, False)
            with torch.cuda.stream(stream):
                count, row = latency._case(engine, self.spec, self.b, self.dist, self.rate, False)
            if row is None:
                if count in seen:
                    raise ValueError(f"unstable layer count at B={self.b}: {seen}")
                seen.add(self.layers)
                self.layers = count
                del self.instances[False], engine
                continue
            samples.append(row["latency_us"])
        usage = engine.artifact.manifest["kernels"][0]["resources"]
        traced, stream = self.engine(cfg, True)
        with torch.cuda.stream(stream):
            diagnostics = ablate.profile(traced, self.spec, self.b, self.dist, 1)
        mids = [r["median"] for r in samples]
        center = median(mids)
        result = {
            "latency_us": {k: median(s[k] for s in samples) for k in samples[0]},
            "noise": (max(mids) - min(mids)) / center,
            "layers": self.layers,
            "spills": [usage["spill_store_bytes"], usage["spill_load_bytes"]],
            "trace": {
                k: diagnostics[k]
                for k in ("operand_wait", "weight_wait", "act_wait", "fill", "planning_ns")
            },
            "prediction_ape": diagnostics["prediction"].get("makespan", {}).get("ape"),
        }

        if detail:
            result["prediction"] = diagnostics["prediction"]
            trace_engine, trace_stream = engines.jacquard(
                self.spec, self.mode, TRACE_OPTIONS, self.layers, True, schedule=cfg
            )
            with torch.cuda.stream(trace_stream):
                _, traced_row = latency._case(
                    trace_engine, self.spec, self.b, self.dist, self.rate, False
                )
            result["trace_us"] = traced_row["latency_us"]["median"]
            result["trace_overhead"] = result["trace_us"] / center - 1
        return result


def fields(obj: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in obj.items():
        path = prefix + key
        if isinstance(value, dict):
            flat.update(fields(value, path + "."))
        else:
            flat[path] = value
    return flat


def search(trial: Trial, out: Path, best: Path, stamp: dict, budget: int) -> None:
    begin = monotonic()
    signal.signal(signal.SIGALRM, expire)

    def save(cfg):
        temp = best.with_suffix(".tmp")
        jq.schedule.save(cfg, temp)
        temp.replace(best)

    with out.open("w") as file:

        def log(**data):
            file.write(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
            file.flush()

        start = template(trial.b)
        log(stamp=stamp, template=start, budget_s=budget)
        complete = 0
        timed_out = False
        current = None
        signal.alarm(budget)
        try:
            initial = trial.evaluate(start)
            engine = trial.instances[False][0]
            current = {
                "compile": engine.artifact.schedule["buckets"][str(trial.b)]["compile"],
                "runtime": engine.runtime_schedule(trial.b),
            }
            del engine
            baseline = fields(current)
            score = initial
            log(field="template", resolved=current, legal=True, **score)
            save(current)
            for iteration in (1, 2):
                for field, values in menu(trial.b).items():
                    mid = score["latency_us"]["median"]
                    winner = current
                    fastest = mid
                    selected = score
                    for v in values:
                        cfg = jq.schedule.override({"all": current}, {field: v})["all"]
                        if cfg == current:
                            continue
                        changes = {k: x for k, x in fields(cfg).items() if baseline[k] != x}
                        point = dict(iteration=iteration, field=field, value=v, diff=changes)
                        try:
                            result = trial.evaluate(cfg)
                        except (jq.CompileError, jq.SpecError) as exc:
                            log(**point, legal=False, error=str(exc)[:700])
                            continue
                        threshold = max(0.01, 2 * max(score["noise"], result["noise"]))
                        candidate = result["latency_us"]["median"]
                        gain = 1 - candidate / mid
                        log(**point, legal=True, **result, threshold=threshold, gain=gain)
                        if gain > threshold and candidate < fastest:
                            winner, fastest, selected = cfg, candidate, result
                    if winner != current:
                        current, score = winner, selected
                        log(
                            iteration=iteration,
                            accepted=field,
                            diff={k: x for k, x in fields(current).items() if baseline[k] != x},
                            gain=1 - fastest / mid,
                            median=fastest,
                        )
                        save(current)
                complete = iteration
        except BudgetExpired:
            timed_out = True
        finally:
            signal.alarm(0)
        if current is not None:
            save(current)
        log(
            rounds=complete,
            elapsed_s=monotonic() - begin,
            timed_out=timed_out,
            winner=current is not None,
        )


def replay(key: str, b: int, routes: tuple, rate: float, directory: Path) -> list:
    rows = []
    for dist in routes:
        trial = Trial(key, b, dist, rate)
        scores = {}
        for source in ("default", *routes):
            if source != "default" and not (directory / f"b{b}_{source}.json").is_file():
                scores[source] = "no winner within budget"
                continue
            cfg = (
                {"compile": {}, "runtime": {}}
                if source == "default"
                else transfer(jq.schedule.load(directory / f"b{b}_{source}.json"), dist)
            )
            try:
                scores[source] = trial.evaluate(cfg)["latency_us"]["median"]
            except (jq.CompileError, jq.SpecError) as exc:
                scores[source] = str(exc)[:700]
        for name, value in scores.items():
            row = dict(b=b, dist=dist, source=name, median_us=value)
            if all(isinstance(v, float) for v in (value, scores[dist], scores["default"])):
                row.update(
                    relative_best=value / scores[dist], relative_default=value / scores["default"]
                )
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--schedules", type=Path, required=True)
    parser.add_argument("--workloads", choices=SPECS, nargs="+", default=list(SPECS))
    parser.add_argument("--buckets", type=int, nargs="+")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--budget", type=int, default=1200)
    args = parser.parse_args()
    if not 1 <= args.budget <= 1200:
        parser.error("budget must be in 1..1200 seconds")
    env.require_idle(0)
    stamp = env.stamp()
    if stamp["dirty"]:
        parser.error("search requires a clean checkout")
    rate = bandwidth.measure(0)
    for key in args.workloads:
        buckets, routes = matrix(key)
        folder = args.out / key
        winners = args.schedules / key
        for path in (folder, winners):
            path.mkdir(parents=True, exist_ok=True)
        for b in buckets:
            if args.buckets and b not in args.buckets:
                continue
            if args.replay:
                rows = replay(key, b, routes, rate, winners)
                (folder / f"b{b}_transfer.json").write_text(
                    json.dumps(dict(stamp=stamp, rows=rows)) + "\n"
                )
            else:
                for dist in routes:
                    print(key, b, dist, flush=True)
                    stem = f"b{b}_{dist}"
                    search(
                        Trial(key, b, dist, rate),
                        folder / f"{stem}.jsonl",
                        winners / f"{stem}.json",
                        stamp,
                        args.budget,
                    )
            engines._compile.cache_clear()


if __name__ == "__main__":
    main()
