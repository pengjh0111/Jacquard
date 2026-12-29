import jacquard as jq
from jacquard.runtime import weights_from_block
from test_moe_layer import check_internal, inputs


def test_layer_descriptors(build_engine, device):
    cached, first = build_engine("synthetic")
    engine = jq.Engine(cached.artifact, device=device.index, num_layers=2)
    blocks = [first, jq.JqMoEBlock.random(first.spec, device, seed=14)]
    for layer, block in enumerate(blocks):
        engine.set_layer(layer, weights_from_block(block, cached.artifact.manifest))
    x, count = inputs(first, 64, device)
    for layer in (1, 0):
        check_internal(engine.forward(layer, x, count), x, blocks[layer], 64)


def test_native_descriptor_reuse(build_engine, device, monkeypatch):
    """A recycled descriptor block must respect the preceding stream-local read."""
    import torch
    from jacquard import _C

    cached, block = build_engine("synthetic")
    artifact = cached.artifact
    manifest = artifact.manifest
    maps = sum(item[-1] for item in manifest["activation_maps"])
    size = (maps + len(manifest["weights"])) * 128
    original = _C.create_engine
    stream = torch.cuda.Stream(device=device)
    pool = torch.cuda.MemPool()

    def create(*args):
        # Enter after the public schedule upload. Warm the large allocation
        # so that allocating the workspace does not serialize the test.
        workspace = torch.empty(manifest["workspace"]["bytes"], device=device, dtype=torch.uint8)
        previous = torch.full((size,), 0x5A, device=device, dtype=torch.uint8)
        ptr = previous.data_ptr()
        snapshot = torch.empty_like(previous)
        stream.synchronize()
        torch.cuda._sleep(100_000_000)
        snapshot.copy_(previous)
        del previous, workspace
        handle = original(*args)
        try:
            blocks = [
                b
                for segment in torch.cuda.memory_snapshot()
                if segment["device"] == device.index
                for b in segment["blocks"]
                if b["address"] == ptr and b["state"] == "active_allocated"
            ]
            assert len(blocks) == 1 and blocks[0]["requested_size"] == size
            assert torch.all(snapshot == 0x5A), f"{int((snapshot != 0x5A).sum())} bytes overwritten"
        except BaseException:
            _C.destroy_engine(handle)
            raise
        return handle

    monkeypatch.setattr(_C, "create_engine", create)
    with torch.cuda.stream(stream), torch.cuda.use_mem_pool(pool, device=device):
        engine = jq.Engine(artifact, device=device.index)
    with torch.cuda.stream(stream):
        engine.set_layer(0, weights_from_block(block, manifest))
    x, count = inputs(block, 4, device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = engine.forward(0, x, count)
    for seed in (13, 27):
        replacement = jq.JqMoEBlock.random(block.spec, device, seed=seed)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            engine.set_layer(0, weights_from_block(replacement, manifest))
        graph.replay()
        check_internal(result, x, replacement, 4)
