"""One isolated process per framework environment. JSON lines on a private pipe."""

import gc
import json
import os
import re
import sys
from functools import lru_cache, partial
from pathlib import Path
from uuid import uuid4

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if os.environ.get("JQ_BASELINE_PACKAGE"):
    import importlib.util

    directory = Path(os.environ["JQ_BASELINE_PACKAGE"]).resolve()
    sys.path.insert(0, str(directory))
    # The editable install's meta finder precedes PathFinder, even with -I.
    sys.meta_path = [
        finder for finder in sys.meta_path if type(finder).__module__ != "_jacquard_editable"
    ]
    assert Path(importlib.util.find_spec("jacquard").origin).parent == directory / "jacquard"

from compare import observations
from compare.baselines.frameworks import prepare
from jqbench.timing import time_calls


@lru_cache(maxsize=32)
def compile_artifact(path, external, schedule, prepared=False):
    import jacquard as jq
    from jqbench.engines import routed

    spec = jq.MoESpec.from_json(Path(path))
    entry = routed(spec, "external" if external else "internal")
    if prepared:
        return jq.prepare(entry)
    return jq.compile(
        entry,
        schedule=json.loads(schedule) if schedule else None,
    )


def jacquard(job, data, meta):
    import jacquard as jq

    external = "ids" in data
    b = len(data["x"])
    if job["method"] in ("jq-m1.5", "jq-m4"):
        b = jq.bucket_for(b, jq.MoESpec.from_json(Path(job["spec"])).buckets)
    schedule = job.get("schedule")
    base = job.get("queue_control")
    same_template = base is not None and schedule and schedule["compile"] == base["compile"]
    key = json.dumps(base if same_template else schedule, sort_keys=True) if schedule else None
    artifact = compile_artifact(
        job["spec"],
        external,
        key,
        job.get("record") and job["method"] in {"jq-default", "jq-r53", "jq-r52"},
    )

    if same_template and schedule != base:
        from compare.diagnostics.intervention import resolve

        artifact = resolve(artifact.dir, json.dumps(schedule["runtime"], sort_keys=True))
    if job["method"] in {"jq-protect-direct", "jq-protect-queue"}:
        from compare.descriptors import specialize

        artifact = specialize(artifact.dir, None, protect=True)
    if job.get("register_cap"):
        schedule_doc = artifact.schedule
        limits = schedule_doc["limits"]
        threads = schedule_doc["compile"]["kernel"]["threads"]
        quantum = limits["reg_step"]
        limit = min(job["register_cap"], limits["reg_max"], limits["registers"] // threads)
        cap = limit // quantum * quantum
        if cap < limits["reg_min"]:
            raise ValueError(f"diagnostic register budget {cap} below minimum")
        job = dict(job, register_cap=cap)

    def bind(engine, record):
        for i in range(job["layers"]):
            state = load_state(job if record else dict(job, record=False), i, meta)
            engine.set_layer(
                i, {w["name"]: state[w["param"]] for w in artifact.manifest["weights"]}
            )
            del state

    refresh = None
    if job["method"] == "jq-f0":
        from compare.descriptors import freeze

        artifact, engine, refresh = freeze(artifact, job, data, bind, meta)
    else:
        if job.get("register_cap"):
            from compare.descriptors import specialize

            artifact = specialize(artifact.dir, None, job["register_cap"])
        engine = jq.Engine(artifact, num_layers=job["layers"])
        bind(engine, True)
    if job.get("record"):
        meta["artifact"] = observations.artifact_record(artifact, engine, meta.get("descriptor"))
        meta["patch"] = schedule
        if job.get("observe_actions") or job["method"] in {
            "jq-f0",
            "jq-f1",
            "jq-f2",
            "jq-migrate",
            "jq-default",
            "jq-r53",
        }:
            from compare.diagnostics.resources import inspect

            meta["ceiling"] = job.get("register_cap", 0)
            meta["physical"] = [
                inspect(artifact.dir, k["name"], k["threads"], k["smem_bytes"])
                for k in artifact.manifest["kernels"]
            ]
    meta["source"] = "manual" if schedule else "default"
    if hasattr(artifact, "schedule"):
        cfg = artifact.schedule
        meta["splits"] = next(r["splits"] for r in cfg["compile"]["route"] if b <= r["end"])
    elif not external and job["method"] == "jq-m1.5":
        # M1.5 exports one kernel. Its FP32 partials span [splits, Bmax, E].
        manifest = artifact.manifest
        size = manifest["workspace"]["buffers"]["partials"][1]
        stride = max(manifest["buckets"]) * manifest["layer"]["experts"] * 4
        splits, remainder = divmod(size, stride)
        if remainder or not splits:
            raise ValueError(f"M1.5 partials size {size} is incompatible with stride {stride}")
        meta["splits"] = splits
    elif not external:
        # M4 exposes the split count in each generated bucket namespace.
        source = (artifact.dir / "kernel.cu").read_text()
        section = source.split(f"namespace b{b} {{", 1)
        if len(section) != 2:
            raise ValueError(f"M4 kernel lacks bucket {b}")
        code = section[1].split("namespace b", 1)[0]
        match = re.search(r"inline constexpr int Splits = (\d+);", code)
        if not match:
            raise ValueError(f"M4 kernel lacks Splits for bucket {b}")
        meta["splits"] = int(match[1])
    valid = torch.tensor(len(data["x"]), device="cuda", dtype=torch.int32)

    def pad(t, fill):
        if len(t) == b:
            return t
        return torch.nn.functional.pad(t, (0, 0, 0, b - len(t)), value=fill)

    x = pad(data["x"], 0)
    args = (x, pad(data["ids"], -1), pad(data["weights"], 0), valid) if external else (x, valid)
    calls = []
    for i in range(job["layers"]):
        calls.append(partial(engine.forward_routed if external else engine.forward, i, *args))
    if (
        job.get("observe_actions") or job["method"] in {"jq-f0", "jq-f1", "jq-f2", "jq-migrate"}
    ) and "graph_outputs" in job:
        meta["plans"] = observations.plans(
            engine, data, valid, len(calls), actions=job.get("observe_actions", False)
        )

    if job.get("observe_loans") and "graph_outputs" in job:
        from compare.descriptors import specialize
        from compare.diagnostics.loans import observe

        diagnostic = specialize(artifact.dir, None, timeline=True, loans=True)
        observed = jq.Engine(diagnostic, num_layers=len(calls))
        bind(observed, False)
        meta["loans"] = observe(observed, diagnostic, data, valid, len(calls))

    def inspect_output():
        result = calls[0]()
        return (result, data["ids"], data["weights"]) if external else result

    return calls, inspect_output, refresh


@lru_cache(maxsize=1)
def mapped_layers(directory: Path) -> dict:
    """Keep only the current workload mapped in this interpreter."""
    return {}


def load_state(job, i, meta):
    path = Path(job["states"][i])
    layers = mapped_layers(path.parent)
    if path not in layers:
        layers[path] = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if job.get("record"):
        meta["identity"]["weights"].append(observations.inputs(layers[path]))
    return {name: t.cuda() for name, t in layers[path].items()}


def events(calls):
    pairs = []
    for i in range(55):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for call in calls:
            call()
        end.record()
        if i >= 5:
            pairs.append((start, end))
    pairs[-1][1].synchronize()
    return [a.elapsed_time(b) * 1000 / len(calls) for a, b in pairs]


def execute(job):
    data = torch.load(job["data"], map_location="cuda:0", weights_only=True)
    method = job["method"]
    meta = {"source": "native"}
    if job.get("record"):
        meta.update(
            identity=observations.identity(method, data), capture=uuid4().hex, method=method
        )
    if method == "torch-grouped":
        # The same fullgraph closure specializes for both modes, all
        # workloads and every static token count in this long-lived worker.
        import torch._dynamo.config as dynamo

        dynamo.recompile_limit = dynamo.accumulated_recompile_limit
    refresh = None
    if method.startswith("jq-"):
        calls, inspect_output, refresh = jacquard(job, data, meta)
    else:
        calls = []
        for i in range(job["layers"]):
            call, inspect = prepare(
                method,
                data["x"],
                data.get("ids"),
                data.get("weights"),
                load_state(job, i, meta),
                job["routing"],
                meta,
            )
            if not i:
                inspect_output = inspect
            calls.append(call)
    if "graph_outputs" in job:
        nodes = [] if job.get("capture_nodes") else None
        observations.graph_outputs(calls, data, job["graph_outputs"], refresh, node_log=nodes)
        if nodes is not None:
            meta["nodes"] = nodes
        meta.update(graph=True, calls=2 * len(calls))
    elif "check" in job:
        n = len(data["x"])
        torch.save(tuple(t[:n].cpu() for t in inspect_output()), job["check"])
    else:
        calls = calls * 2
        if job.get("record"):
            meta.update(time_calls(calls, raw=True), graph=True)
        elif method in ("trtllm-vanilla", "torch-eager"):
            # torch.where(mask) has a data-dependent output size. Failed
            # capture leaves Torch 2.7's CUDA allocator unusable.
            meta.update(samples_us=events(calls), graph=False, capture_error="dynamic torch.where")
        else:
            try:
                meta.update(time_calls(calls, raw=True), graph=True)
            except RuntimeError as exc:
                if "captur" not in str(exc).lower():
                    raise
                meta.update(samples_us=events(calls), graph=False, capture_error=str(exc)[:300])
    return meta


def main() -> None:
    with os.fdopen(int(sys.argv[1]), "w", buffering=1) as pipe, torch.no_grad():
        for line in sys.stdin:
            try:
                with torch.cuda.stream(torch.cuda.Stream()):
                    result = execute(json.loads(line))
                    torch.cuda.synchronize()
                gc.collect()
                torch.cuda.empty_cache()
            except Exception as exc:
                # A rejected graph capture can leave the allocator unusable.
                # Report the original exception before any cleanup attempt.
                result = {"error": f"{type(exc).__name__} {str(exc)[:1200]}"}
            print(json.dumps(result, allow_nan=False), file=pipe)


if __name__ == "__main__":
    main()
