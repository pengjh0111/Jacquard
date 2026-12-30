"""Admit each backend against Jacquard reference and measure graph replays in ABBA order."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import geometric_mean, mean, median

import jacquard as jq
import numpy as np
import torch
from jacquard import reference
from jqbench import bandwidth, env, routing, sol
from jqbench.engines import routed

from .inventory import inventory
from .workloads import ROOT, SPECS

sys.path.insert(0, str(ROOT / "tests"))
from checks import assert_close_to_reference

HERE = Path(__file__).resolve().parent
LENGTHS = sorted([2**i for i in range(11)] + [3, 24, 200, 700])
METHODS = {
    "vllm-triton": "vllm",
    "sglang-triton-kernels": "sglang",
    "sglang-triton": "sglang",
    "trtllm-vanilla": "tensorrt_llm",
    "trtllm-cutlass": "tensorrt_llm",
    "flashinfer": "flashinfer",
    "torch-eager": "torch",
    "torch-grouped": "torch",
    "deepgemm": "deep_gemm",
    "jq-m1.5": "jacquard",
    "jq-m4": "jacquard",
    "jq-default": "jacquard",
    "jq-manual": "jacquard",
    "jq-manual-natural": "jacquard",
}


class Worker:
    def __init__(self, python, package, *, cache=None):
        r, w = os.pipe()
        self.pipe = os.fdopen(r)
        options = os.environ.copy()
        options["JQ_BASELINE_PACKAGE"] = package
        if cache is not None:
            options["XDG_CACHE_HOME"] = str(cache)
            options.pop("JQ_DIAG", None)
        self.proc = subprocess.Popen(
            [python, "-I", str(HERE / "worker.py"), str(w)],
            stdin=subprocess.PIPE,
            env=options,
            text=True,
            pass_fds=[w],
            stdout=sys.stderr,
        )
        os.close(w)

    def request(self, job):
        if self.proc.poll() is None:
            print(json.dumps(job), file=self.proc.stdin, flush=True)
            line = self.pipe.readline()
            if line:
                return json.loads(line)
        return {"error": f"worker exited with {self.proc.wait()}"}

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        self.pipe.close()


class WorkerPool:
    """Share native processes only across measurements with compatible lifetimes."""

    def __init__(self, directory: Path, interpreters: dict, *, separate_methods: bool):
        self.directory = directory
        self.interpreters = interpreters
        self.separate_methods = separate_methods
        self.pool = {}
        self.slots = {}

    def close(self) -> None:
        with ExitStack() as cleanup:
            for worker in self.pool.values():
                cleanup.callback(worker.close)
            self.pool.clear()

    @contextmanager
    def group(self, methods: tuple):
        """Keep admission, both directions and all drift attempts in one process."""
        with ExitStack() as scope:
            workers = {}
            for method in methods:
                python = self.interpreters.get(method, sys.executable)
                separate = self.separate_methods and not method.startswith("jq-")
                key = (python, method if separate else None)
                if key not in self.pool:
                    index = self.slots.setdefault(key, len(self.slots))
                    worker = Worker(python, "", cache=self.directory / f"cache-{index}")
                    self.pool[key] = worker
                    if separate and method.startswith("trtllm-"):
                        # The native layer can retain GPU weights across requests.
                        # Reclaim its context outside the timed pair, even on error.
                        scope.callback(worker.close)
                        scope.callback(self.pool.pop, key)
                workers[method] = self.pool[key]
            yield workers, sorted(w.proc.pid for w in self.pool.values())


def clocks():
    keys = "clocks.sm,clocks.mem,temperature.gpu,power.draw"
    return dict(zip(keys.split(","), env._query(0, keys)[0], strict=True))


class Dataset:
    def __init__(self, key, cache, seed):
        self.key = key
        self.spec = jq.MoESpec.from_json(SPECS[key])
        self.cache = cache / key / str(seed)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.seed = seed

    def state(self, i):
        path = self.cache / f"layer{i}.pt"
        if not path.exists():
            block = jq.JqMoEBlock.random(self.spec, "cuda", self.seed + i)
            torch.save(block.state_dict(), path)
        return str(path)

    def job(self, b, dist, check=False):
        spec = self.spec
        internal = dist == "natural"
        path = self.cache / f"{b}_{dist}.pt"
        if not path.exists():
            gen = torch.Generator(device="cuda").manual_seed(self.seed + b)
            data = dict(
                x=torch.randn((b, spec.hidden), dtype=torch.bfloat16, device="cuda", generator=gen)
            )
            if not internal:
                k = spec.routing.top_k
                data["ids"] = routing.make_ids(dist, b, spec.num_experts, k, self.seed).cuda()
                data["weights"] = torch.full((b, k), 1 / k, device="cuda")
            torch.save(data, path)
        data = torch.load(path, map_location="cuda", weights_only=True)

        def layer_traffic(i):
            if not internal:
                return sol.traffic(routed(spec, "external"), data["ids"], 0)
            router = torch.load(self.state(i), map_location="cpu", weights_only=True, mmap=True)[
                "jq_w_router"
            ].cuda()
            ids = reference.select_topk(
                reference.router_logits(data["x"], router, spec.routing.logits_dtype),
                spec.routing.top_k,
                spec.routing.renorm,
            )[0]
            return sol.traffic(spec, ids, 0)

        traffic = layer_traffic(0)
        layers = (
            1
            if check
            else sol.layer_count(
                torch.cuda.get_device_properties(0).L2_cache_size, traffic["weight_bytes"]
            )
        )
        if internal and layers > 1:
            points = [traffic] + [layer_traffic(i) for i in range(1, layers)]
            traffic = {k: mean(row[k] for row in points) for k in traffic}
        traffic["partial_bytes_per_split"] = 2 * b * spec.num_experts * 4 if internal else 0
        job = dict(
            data=str(path),
            spec=str(SPECS[self.key]),
            layers=layers,
            states=[self.state(i) for i in range(layers)],
            routing=json.loads(spec.to_json())["routing"],
        )
        if check:
            job["check"] = str(self.cache / "admission.pt")
        torch.cuda.synchronize()
        return job, traffic


def admit(worker, method, ds, b, dist, schedule=None):
    job, _ = ds.job(b, dist, True)
    response = worker.request(dict(job, method=method, schedule=schedule))
    report = dict(response, tokens=b, dist=dist)
    if "error" in report:
        return report
    x = torch.load(job["data"], weights_only=True)["x"]
    state = torch.load(job["states"][0], mmap=True, weights_only=True)
    out, ids, weights = torch.load(job["check"], weights_only=True, map_location="cuda")
    if dist == "natural":
        routing = ds.spec.routing
        valid, scores = reference.router_validity(
            ids,
            weights,
            x,
            state["jq_w_router"],
            routing.logits_dtype,
            routing.renorm,
            splits=report.get("splits", 1),
        )
        report["legal"] = int(valid.sum())
        if report["legal"] < 0.999 * b or not scores[valid].all():
            return dict(report, error="router sets or softmax weights outside oracle bounds")
        x, ids, weights, out = (t[valid] for t in (x, ids, weights, out))
    ref = reference.moe_experts(
        x, ids, weights, state["jq_w13"], state["jq_w2"], state.get("jq_ws13"), state.get("jq_ws2")
    )
    diff = (out.float() - ref.float()).abs()
    report["max_error"] = float(diff.max()) if diff.isfinite().all() else None
    try:
        assert_close_to_reference(out, ref, ds.spec.dtype)
    except AssertionError as exc:
        report["error"] = str(exc)[:500]
    return report


def rounds(workers, job, schedules, traffic, bw):
    def boundary():
        record = clocks()
        if "worker_pids" in job:
            other = env.gpu_state(0)["other_processes"]
            record["processes"] = [row["pid"] for row in other]
            unexpected = set(record["processes"]) - set(job["worker_pids"])
            if unexpected:
                raise RuntimeError(f"foreign GPU processes at round boundary: {sorted(unexpected)}")
        return record

    attempts = []
    for _ in range(2):
        samples = {}
        states = []
        sequence = []
        for order in (list(schedules), list(reversed(schedules))):
            before = boundary()
            for name in order:
                r = workers[name].request(dict(job, method=name, schedule=schedules[name]))
                sequence.append([name, r.get("capture")])
                samples.setdefault(name, []).append(r)
            states.append([before, boundary()])
        table = {}
        drift = []
        for name, (first, last) in samples.items():
            if "error" in first or "error" in last:
                table[name] = first if "error" in first else last
                continue
            if first["graph"] != last["graph"]:
                table[name] = {"error": "graph capture changed between rounds"}
                continue
            a, b = first["samples_us"], last["samples_us"]
            metrics = {k: v for k, v in first.items() if k not in ("events_ms", "samples_us")}
            if "splits" in first:
                metrics["jq_extra_bytes"] = (
                    traffic["jq_extra_bytes"] + first["splits"] * traffic["partial_bytes_per_split"]
                )
            if abs(median(b) / median(a) - 1) > 0.03:
                drift.append(name)
            mid, p10, p90 = np.percentile(a + b, [50, 10, 90])
            table[name] = dict(
                metrics,
                observations=[first, last],
                median=mid,
                p10=p10,
                p90=p90,
                rounds=[median(a), median(b)],
                sol_ratio=mid * bw / 1e6 / traffic["sol_bytes"],
            )
        ranked = {
            k: v["median"]
            for k, v in table.items()
            if v.get("graph") and v["source"] != "untuned" and v.get("autotune") is not False
        }
        baselines = {
            k: t
            for k, t in ranked.items()
            if k not in ("jq-default", "jq-manual", "jq-manual-natural")
            and not (job.get("record") and k.startswith("jq-"))
        }
        for method in ("jq-default", "jq-manual", "jq-manual-natural"):
            if method in ranked and baselines:
                table[method]["speedups"] = {k: t / ranked[method] for k, t in baselines.items()}
                table[method]["fastest_ratio"] = min(baselines.values()) / ranked[method]
        attempts.append(
            dict(
                results=table, clocks=states, drift=drift, order=list(schedules), sequence=sequence
            )
        )
        if not drift:
            break
    return attempts


def benchmark(args, key, workers, stamp):
    ds = Dataset(key, args.cache, args.seed)
    checks = {}
    for method, worker in workers.items():
        if method in ("jq-m1.5", "jq-m4") and key != "W1":
            continue
        checks[method] = []
        for b in (8, 64):
            cfg = None
            if method.startswith("jq-manual"):
                source = (
                    "natural"
                    if method.endswith("-natural")
                    else ("uniform" if key == "W1" else "hot:8")
                )
                path = (
                    ROOT
                    / "bench"
                    / "schedules"
                    / key
                    / ("internal.json" if source == "natural" else "external.json")
                )
                if not path.exists():
                    checks[method].append(dict(tokens=b, error=f"missing {path.name}"))
                    continue
                cfg = json.loads(path.read_text())
            row = admit(worker, method, ds, b, "uniform", cfg)
            if cfg:
                row["schedule_source"] = source
            checks[method].append(row)
    good = {m for m, rows in checks.items() if all("error" not in row for row in rows)}
    for mode, dists in [("experts", ["uniform", "zipf:1.2", "hot:8"]), ("full", ["natural"])]:
        if mode not in args.modes:
            continue
        rows = []
        path = args.out / f"{key}_{mode}.json"
        for dist in dists:
            for b in args.lengths:
                job, traffic = ds.job(b, dist)
                schedules = {}
                validations = {}
                for m, worker in workers.items():
                    if m == "torch-eager" and b > 64:
                        continue
                    schedule = None
                    if m not in good:
                        continue
                    if m.startswith("jq-manual"):
                        route = "natural" if m.endswith("-natural") else dist
                        file = (
                            ROOT
                            / "bench"
                            / "schedules"
                            / key
                            / ("internal.json" if route == "natural" else "external.json")
                        )
                        if not file.exists():
                            continue
                        schedule = json.loads(file.read_text())
                    if dist == "natural" or schedule:
                        validations[m] = admit(worker, m, ds, b, dist, schedule)
                        if "error" in validations[m]:
                            continue
                    schedules[m] = schedule
                result = rounds(workers, job, schedules, traffic, stamp["bandwidth_Bps"])
                rows.append(
                    dict(
                        b=b,
                        dist=dist,
                        layers=job["layers"],
                        traffic=traffic,
                        checks=validations,
                        attempts=result,
                    )
                )
                means = {}
                for method in workers:
                    values = [
                        row["attempts"][-1]["results"].get(method, {})
                        for row in rows
                        if row["dist"] == dist
                    ]
                    ranked = [
                        r
                        for r in values
                        if r.get("graph")
                        and r["source"] != "untuned"
                        and r.get("autotune") is not False
                    ]
                    if ranked:
                        means[method] = dict(
                            median_us=geometric_mean(r["median"] for r in ranked),
                            buckets=len(ranked),
                        )
                        ratios = [r["fastest_ratio"] for r in ranked if "fastest_ratio" in r]
                        if ratios:
                            means[method]["fastest_ratio"] = geometric_mean(ratios)
                rows[-1]["running_geomean"] = means
                path.write_text(
                    json.dumps(
                        dict(
                            stamp=stamp,
                            workload=key,
                            mode=mode,
                            seed=args.seed,
                            admission=checks,
                            rows=rows,
                        ),
                        allow_nan=False,
                    )
                    + "\n"
                )
                print(key, dist, b, list(schedules), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=919)
    modes = ("experts", "full")
    parser.add_argument("--modes", choices=modes, nargs="+", default=modes)
    parser.add_argument("--lengths", nargs="+", type=int, default=LENGTHS)
    parser.add_argument("--workloads", nargs="+", choices=SPECS, default=list(SPECS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--m15", type=Path)
    parser.add_argument("--m4", type=Path)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    if env.git_state()["dirty"]:
        parser.error("comparison requires a clean worktree")
    env.require_idle(0)
    stamp = env.stamp()
    stamp["uuid"] = str(torch.cuda.get_device_properties(0).uuid)
    args.out.mkdir(parents=True, exist_ok=True)
    envs = inventory()
    selected = {}
    packages = {"jq-m1.5": args.m15, "jq-m4": args.m4}
    for m in args.methods:
        pkg = METHODS[m]
        if pkg == "jacquard":
            if m in packages and not packages[m]:
                parser.error(f"pass the isolated installation for {m}")
            selected[m] = sys.executable
        else:
            choices = [
                p for p, v in envs.items() if "version" in v.get("packages", {}).get(pkg, {})
            ]
            if m == "torch-grouped":
                choices = [
                    p
                    for p in choices
                    if any(
                        isinstance(envs[p]["operators"].get(op), str)
                        for op in ("torch._grouped_mm", "torch.nn.functional.grouped_mm")
                    )
                ]
            if choices:
                selected[m] = min(
                    choices,
                    key=lambda p: (
                        not p.startswith("/workspace/llm-stack/"),
                        pkg in ("torch", "flashinfer", "deep_gemm") and "/envs/sglang/" not in p,
                        Path(p).name != "python",
                    ),
                )
    (args.out / "env.json").write_text(
        json.dumps(dict(stamp=stamp, environments=envs, selected=selected), indent=2) + "\n"
    )
    stamp["versions"] = {
        m: envs[p]["packages"][METHODS[m]] for m, p in selected.items() if METHODS[m] != "jacquard"
    }
    if args.inventory_only:
        return
    stamp["bandwidth_Bps"] = bandwidth.measure(0)
    pool = {}
    workers = {}
    try:
        for m, path in selected.items():
            key = (path, str(packages.get(m, "")))
            if key not in pool:
                pool[key] = Worker(*key)
            workers[m] = pool[key]
        for key in args.workloads:
            benchmark(args, key, workers, stamp)
    finally:
        for w in pool.values():
            w.close()


if __name__ == "__main__":
    main()
