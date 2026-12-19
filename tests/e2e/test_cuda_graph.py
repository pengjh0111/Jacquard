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
