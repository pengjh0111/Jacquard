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
