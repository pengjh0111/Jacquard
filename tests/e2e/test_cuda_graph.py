import torch
from test_moe_layer import check_internal, inputs


def test_cuda_graph(build_engine, device):
    engine, block = build_engine("qwen3", buckets=(64,))
    x, count = inputs(block, 64, device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        engine.forward(0, x, count)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = engine.forward(0, x, count)
    for valid in (1, 33, 64):
        replacement, replacement_count = inputs(block, valid, device, seed=valid)
        x.copy_(replacement)
        count.copy_(replacement_count)
        graph.replay()
        check_internal(result, x, block, valid)
