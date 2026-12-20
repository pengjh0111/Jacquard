import faulthandler
import json
import os
import sys
import threading
import time
import weakref
from collections import defaultdict
from functools import wraps
from pathlib import Path

import jacquard as jq
import pytest
import torch
from jacquard.frontend import export
from jacquard.runtime import weights_from_block

SPEC_DIR = Path(__file__).resolve().parents[2] / "specs"
SPECS = {
    name: jq.MoESpec.from_json(SPEC_DIR / f"{filename}.json")
    for name, filename in (
        ("qwen3", "qwen3_30b_a3b"),
        ("synthetic", "synthetic"),
        ("shared_ext", "shared_ext"),
    )
}


@pytest.fixture(scope="session")
def device():
    selected = os.getenv("JQ_TEST_DEVICE", "cuda:0")
    return torch.device(f"cuda:{selected}" if selected.isdecimal() else selected)


@pytest.fixture(scope="session")
def build_engine(device):
    artifacts = {}
    last = {}

    def build(
        name, skew=False, *, buckets=None, overrides=None, debug=False, trace=False, schedule=None
    ):
        key = (
            name,
            skew,
            buckets,
            (tuple(sorted((overrides or {}).items())), json.dumps(schedule, sort_keys=True)),
            debug,
            trace,
        )
        if key in last:
            return last[key]
        # Keep compiled artifacts, but release the previous layer before packing a new one.
        last.clear()
        spec = SPECS[name]
        if buckets is not None:
            from dataclasses import replace

            spec = replace(spec, buckets=buckets)
        block = jq.JqMoEBlock.random(spec, device, seed=13)
        if skew:
            block.jq_w_router[: spec.routing.top_k, 0] = 3
        artifact_key = (name, buckets, key[3], debug, trace)
        if artifact_key not in artifacts:
            source, options = spec, {}
            if name == "shared_ext":
                source = export(jq.JqMoEBlock.meta(spec))
                options["buckets"] = spec.buckets
            artifacts[artifact_key] = jq.compile(
                source,
                device=device.index,
                policy_overrides=overrides,
                schedule=schedule,
                debug=debug,
                trace=trace,
                **options,
            )
            if not (overrides or debug or trace or buckets):
                for kernel in artifacts[artifact_key].manifest["kernels"]:
                    usage = kernel["resources"]
                    assert usage["spill_store_bytes"] == usage["spill_load_bytes"] == 0, (
                        name,
                        kernel["interval"],
                        usage,
                    )
        engine = jq.Engine(artifacts[artifact_key], device=device.index)
        engine.set_layer(0, weights_from_block(block, engine.artifact.manifest))
        last[key] = engine, block
        return engine, block

    yield build
    last.clear()
    artifacts.clear()


@pytest.fixture(scope="session", autouse=True)
def observed_schedules():
    """Keep distinct field values from actual launches in the ignored build directory."""
    observations = defaultdict(dict)
    fields = jq.schedule.schema()["fields"]
    active = None
    seen = set()

    def record(engine):
        nonlocal active
        current = engine._schedule
        if current is active:
            return
        active = current
        key = json.dumps(current, sort_keys=True)
        if key in seen:
            return
        seen.add(key)
        for field in fields:
            value = current
            for part in field.split("."):
                value = value[part]
            observations[field][json.dumps(value, sort_keys=True)] = value

    # Keep the process watchdog independent of the CUDA context. A debug
    # build publishes worker state into mapped host memory, so reading it
    # does not require the stalled stream to synchronize.
    stop = threading.Event()
    watch = None
    deadline = float("inf")

    def arm():
        nonlocal deadline
        deadline = time.monotonic() + 100
        faulthandler.dump_traceback_later(120, exit=True)

    def snapshot():
        while not stop.wait(1):
            current = watch
            if current is None or time.monotonic() < deadline:
                continue
            engine = current()
            if engine is not None:
                dump = jq._C.read_debug(engine._handle, snapshot_only=True)
                print("Last debug worker state", dump, file=sys.__stderr__, flush=True)
                del engine
            return

    def instrument(method):
        @wraps(method)
        def run(engine, *args, **kwargs):
            nonlocal watch
            watch = weakref.ref(engine) if engine.artifact.manifest["debug"] else None
            arm()
            result = method(engine, *args, **kwargs)
            record(engine)
            return result

        return run

    replay = torch.cuda.CUDAGraph.replay

    @wraps(replay)
    def watched(graph):
        arm()
        return replay(graph)

    dump = jq._C.dump_plan

    def watched_plan(*args):
        arm()
        return dump(*args)

    with pytest.MonkeyPatch.context() as patch:
        for name in ("forward", "forward_routed", "dump_plan", "observe"):
            patch.setattr(jq.Engine, name, instrument(getattr(jq.Engine, name)))
        patch.setattr(torch.cuda.CUDAGraph, "replay", watched)
        patch.setattr(jq._C, "dump_plan", watched_plan)
        monitor = threading.Thread(target=snapshot, daemon=True)
        monitor.start()
        try:
            yield
        finally:
            stop.set()
            monitor.join()
            faulthandler.cancel_dump_traceback_later()
            path = SPEC_DIR.parent / "build" / "schedule-coverage.json"
            path.parent.mkdir(exist_ok=True)
            path.write_text(
                json.dumps({f: list(v.values()) for f, v in observations.items()}, sort_keys=True)
                + "\n"
            )


@pytest.fixture(autouse=True)
def watchdog():
    # PyTorch graph replay bypasses the Python Engine. The instrumented
    # replay also rearms this independent timer before each invocation.
    faulthandler.dump_traceback_later(300, exit=True)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


@pytest.fixture(scope="module")
def compare_controllers():
    # Workloads with large weights cannot keep two packed layers resident.
    # Keep the first output on the CPU until the opposite controller count runs.
    pending = {}

    def compare(workload, dist, b, engine, expected):
        key = workload, dist, b
        controllers = engine.artifact.schedule["compile"]["controllers"]
        current = expected.view(torch.uint8).cpu()
        if key not in pending:
            pending[key] = controllers, current
        else:
            other, previous = pending.pop(key)
            assert controllers != other
            assert torch.equal(previous, current)

    return compare
