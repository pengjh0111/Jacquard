"""Collective FP8 inference with rank-local experts and varying token counts."""

import os
from pathlib import Path

import jacquard as jq
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from checks import E4M3_TOLERANCE, assert_close_to_reference
from jacquard import reference


def _run(rank: int, ranks: int, url: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=ranks, init_method=url)
    try:
        torch.manual_seed(17 + rank)
        path = os.environ["JQ_QWEN3_30B_A3B_PATH"]
        spec, load = jq.from_checkpoint(path, layer=0, ranks=ranks)
        _, full = jq.from_checkpoint(path, layer=0, ranks=1)
        weights = {k: w.cuda() for k, w in full(rank=0).items()}
        artifact = jq.compile(spec, gpu="sm90", link="nvlink", tile="64x256")
        engine = jq.Engine(artifact, group=dist.group.WORLD)
        engine.set_layer(0, load(rank=rank))
        for tokens in (64, 64 if rank else 0):
            x = torch.randn(tokens, spec.hidden, dtype=torch.bfloat16, device="cuda")
            logits, ids = torch.randn(tokens, spec.num_experts, device="cuda").topk(spec.top_k)
            args = x, ids.int(), logits.softmax(1)
            expected = reference.moe_experts(spec, *args, weights)
            out = engine.forward(0, *args)
            torch.cuda.synchronize()
            assert_close_to_reference(out, expected, E4M3_TOLERANCE)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_ep(tmp_path: Path) -> None:
    ranks = 2
    mp.spawn(_run, args=(ranks, (tmp_path / "store").as_uri()), nprocs=ranks)
