"""Use the real runtime operators on one loaded W1 layer in both call modes."""

import json
from time import perf_counter

import jacquard as jq
import torch
from collect import env
from compare.workloads import SPECS
from jacquard.runtime import weights_from_block
from jqbench import engines

from build import ROOT, load, path


def equal(x, y):
    if isinstance(x, tuple):
        return all(torch.equal(a, b) for a, b in zip(x, y, strict=True))
    return torch.equal(x, y)


def run(mode):
    art = load(path("W1", mode, "L0"))
    spec = engines.routed(jq.MoESpec.from_json(SPECS["W1"]), mode)
    block = jq.JqMoEBlock.random(spec, "cuda", seed=stamp["seed"])
    engine = jq.Engine(art)
    weights = weights_from_block(block, art.manifest)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    start = perf_counter()
    engine.set_layer(0, weights)
    torch.cuda.synchronize()
    bind = dict(
        seconds=perf_counter() - start,
        retained=torch.cuda.memory_allocated() - before,
        peak=torch.cuda.max_memory_allocated() - before,
    )
    k = spec.routing.top_k
    hidden = torch.randn((64, spec.hidden), dtype=torch.bfloat16, device="cuda")
    count = torch.tensor([17], device="cuda", dtype=torch.int32)
    ids = torch.arange(k, dtype=torch.int32, device="cuda").repeat(64, 1)
    scores = torch.full(ids.shape, 1 / k, device="cuda")
    internal = mode == "internal"
    op = (
        torch.ops.jacquard.moe_forward.default
        if internal
        else torch.ops.jacquard.moe_forward_routed.default
    )

    def args(b):
        return (
            (engine._handle, 0, hidden[:b], count, k)
            if internal
            else (engine._handle, 0, hidden[:b], ids[:b], scores[:b], count)
        )

    checks = torch.library.opcheck(op, args(17), raise_exception=False)
    print(mode, checks)
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm.code)
        return gm.forward

    def forward(*inputs):
        return op(*inputs)

    compiled = torch.compile(forward, dynamic=True, backend=backend, fullgraph=True)
    points = []
    for b, v in ((17, 17), (3, 3), (1, 1), (0, 0), (64, 33), (64, 0), (17, 1)):
        count.fill_(v)
        inputs = args(b)
        eager = op(*inputs)
        assert equal(compiled(*inputs), eager)
        points.append(dict(b=b, valid=v, graphs=len(graphs)))
    count.fill_(64)
    inputs = args(64)
    a, b = op(*inputs), op(*inputs)
    assert equal(a, b)

    def held(output):
        return list(output) if internal else [output]

    assert all(x.data_ptr() != y.data_ptr() for x, y in zip(held(a), held(b), strict=True))
    memory = sum(x.numel() * x.element_size() for x in held(a))
    graph = torch.cuda.CUDAGraph()
    start = perf_counter()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        answer = compiled(*inputs)
    capture = perf_counter() - start
    for v in (1, 15, 64, 0, 3):
        count.fill_(v)
        graph.replay()
        assert equal(answer, op(*inputs))
    count.fill_(64)
    torch.cuda.synchronize()
    stats = torch.cuda.memory_stats()
    for _ in range(100):
        graph.replay()
    torch.cuda.synchronize()
    after = torch.cuda.memory_stats()
    return dict(
        mode=mode,
        checks={k: str(v) for k, v in checks.items()},
        bind=bind,
        points=points,
        capture_s=capture,
        output_bytes=memory,
        graphs=len(graphs),
        replays=100,
        allocator_calls=after["allocation.all.allocated"] - stats["allocation.all.allocated"],
        replay_allocated=after["allocated_bytes.all.allocated"]
        - stats["allocated_bytes.all.allocated"],
    )


env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=2339, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
torch.manual_seed(stamp["seed"])
with torch.cuda.stream(torch.cuda.Stream()):
    rows = [run(mode) for mode in ("external", "internal")]
(ROOT / "opcheck.json").write_text(json.dumps(dict(stamp=stamp, results=rows), indent=2) + "\n")
