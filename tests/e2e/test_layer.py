"""Check both warp schedules against the same restored checkpoint and routes."""

from dataclasses import replace
from pathlib import Path

import jacquard as jq
import torch
from checks import assert_close_to_reference
from jacquard import reference
from torch import Tensor


def restore(tensors: dict[str, Tensor], block: tuple[int, int]) -> dict[str, Tensor]:
    rows, cols = block
    result = {}
    for key in ("gate", "up", "down"):
        value = tensors[key].cuda()
        experts, m, n = value.shape
        scale = tensors[key + "_scale"].cuda()
        tiles = value.view(experts, m // rows, rows, n // cols, cols)
        result[key] = (tiles.float() * scale[:, :, None, :, None]).reshape(value.shape).bfloat16()
    return result


def test_layer(checkpoint: Path) -> None:
    torch.manual_seed(17)
    source, load = jq.from_checkpoint(checkpoint, layer=0, ranks=1)
    bf16 = jq.Encoding(jq.DType.bf16)
    spec = replace(source, act=bf16, weight=bf16)
    weights = restore(load(rank=0), source.weight.scale)
    engines = []
    for schedule in (None, Path(__file__).with_name("split.mlir")):
        artifact = jq.compile(spec, gpu="sm90", schedule=schedule)
        engine = jq.Engine(artifact, device=0)
        engine.set_layer(0, weights)
        engines.append(engine)
    for tokens in (1, 64, 1024):
        x = torch.randn(tokens, spec.hidden, dtype=torch.bfloat16, device="cuda")
        scores = torch.randn(tokens, spec.num_experts, device="cuda")
        logits, ids = scores.topk(spec.top_k)
        args = x, ids.int(), logits.softmax(1)
        expected = reference.moe_experts(spec, *args, weights)
        for engine in engines:
            assert_close_to_reference(engine.forward(0, *args), expected, jq.DType.bf16)
        if tokens in (64, 1024):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            engines[0].forward(0, *args)
            end.record()
            end.synchronize()
            print(f"Default schedule, {tokens} tokens, {start.elapsed_time(end) * 1000:.1f} us")
