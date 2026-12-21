import torch
from test_moe_layer import check_internal, inputs


def test_cuda_graph(build_engine, device):
    with torch.cuda.device(device):
        engine, block = build_engine("qwen3", buckets=(64,))
        x, count = inputs(block, 64, device)
        check_internal(engine.forward(0, x, count), x, block, 64)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = engine.forward(0, x, count)
        for valid in (1, 33, 64):
            replacement, replacement_count = inputs(block, valid, device, seed=valid)
            x.fill_(float("nan"))
            x[:valid].copy_(replacement)
            count.copy_(replacement_count)
            graph.replay()
            check_internal(result, x, block, valid)
        check_internal(engine.forward(0, x, count), x, block, 64)


def test_prepare_and_replay(tmp_path, device, build_engine):
    from dataclasses import replace
    from inspect import unwrap

    import jacquard as jq
    import pytest
    from jacquard.runtime import weights_from_block

    _, block = build_engine("synthetic")
    artifact = jq.prepare(block.spec, device.index, cache=tmp_path)
    loaded = jq.prepare(block.spec, device.index, cache=tmp_path, read_only=True)
    assert artifact.dir == loaded.dir
    with pytest.raises(jq.CompileError, match="no exact match"):
        jq.prepare(replace(block.spec, buckets=(1,)), device.index, cache=tmp_path, read_only=True)
    engine = jq.Engine(loaded, device.index)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    x, n = inputs(block, 16, device)
    compiled = torch.compile(
        unwrap(jq.Engine.forward), backend="eager", fullgraph=True, dynamic=True
    )
    for size in (16, 3, 0):
        n.fill_(size)
        y = compiled(engine, 0, x[:size], n)
        assert y[0].shape == x[:size].shape
        if size:
            check_internal(y, x[:size], block, size)
    (loaded.dir / "runtime.bin").write_bytes(b"")
    with pytest.raises(jq.CompileError, match="corrupt artifact"):
        jq.prepare(block.spec, device.index, cache=tmp_path)


def test_independent_graph_domains(build_engine, device):
    """Alternate valid prefixes and routes across two streams and workspaces."""
    import jacquard as jq
    from jacquard.runtime import weights_from_block
    from test_moe_layer import check_experts

    base, block = build_engine("shared_ext")
    engines = [jq.Engine(base.artifact, device.index, 2) for _ in range(2)]
    other = jq.JqMoEBlock.random(block.spec, device, seed=82)
    streams = [torch.cuda.Stream(device=device) for _ in engines]
    graphs = []
    cases = []
    sizes = (17, 0, 1, 16, 3)
    for index, engine in enumerate(engines):
        for layer, model in enumerate((block, other)):
            engine.set_layer(layer, weights_from_block(model, base.artifact.manifest))
        x, valid = inputs(block, max(sizes), device, seed=821 + index)
        k = block.spec.routing.top_k
        ids = torch.arange(k, device=device, dtype=torch.int32).repeat(len(x), 1)
        weights = torch.full(ids.shape, 1 / k, device=device)
        rows = []
        for j, size in enumerate(sizes):
            valid.fill_(size)
            route = ids.roll(j, dims=1)
            if j == 3:
                route[::2] = -1
            y = engine.forward_routed(index, x, route, weights, valid)
            if size:
                check_experts(y, x, route, weights, (block, other)[index], size)
            else:
                assert not y.count_nonzero()
            rows.append((size, route, y))
        cases.append((x, ids, weights, valid, rows))
        stream = streams[index]
        stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = engine.forward_routed(index, x, ids, weights, valid)
        graphs.append((graph, captured))

    for replay in (False, True):
        for i in range(1000):
            for index, stream in enumerate(streams):
                with torch.cuda.stream(stream):
                    x, ids, weights, valid, rows = cases[index]
                    size, route, ref = rows[(i + index) % len(rows)]
                    valid.fill_(size)
                    ids.copy_(route)
                    if replay:
                        graph, result = graphs[index]
                        graph.replay()
                    else:
                        result = engines[index].forward_routed(index, x, ids, weights, valid)
                    torch._assert_async((result.view(torch.uint8) == ref.view(torch.uint8)).all())
        for stream in streams:
            stream.synchronize()
