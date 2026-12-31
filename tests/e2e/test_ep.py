"""Collective FP8 inference with rank-local experts and varying token counts."""

import os
from collections.abc import Iterator
from pathlib import Path

import jacquard as jq
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from checks import E4M3_TOLERANCE, assert_close_to_reference
from jacquard import reference


def _batches(rank: int, ranks: int, initial: list[int]) -> Iterator[tuple[int, int | None, bool]]:
    for tokens in initial:
        yield tokens, None, True
    for skew in (False, True):
        for step in range(200):
            # Rotate the empty source and give the others distinct, changing lengths.
            slot = (rank + step + int(skew)) % ranks
            tokens = slot * (1 + step * 37 % 127) if ranks > 1 else step % 127
            owner = (step // 20) % ranks if skew else None
            yield tokens, owner, (step + 1) % 20 == 0


def _exercise(rank: int, ranks: int, path: str, layer: int) -> None:
    spec, load = jq.from_checkpoint(path, layer=layer, ranks=ranks)
    _, full = jq.from_checkpoint(path, layer=layer, ranks=1)
    weights = {k: w.cuda() for k, w in full(rank=0).items()}
    local = load(rank=rank)
    for tile in ("64x256", "128x256"):
        artifact = jq.compile(spec, gpu="sm90", link="nvlink", tile=tile)
        engine = jq.Engine(artifact, group=dist.group.WORLD)
        engine.set_layer(layer, local)
        owners = torch.tensor(artifact.layout["owners"], device="cuda")

        if ranks == 2 and layer == 0 and tile == "64x256":
            initial = [64, 64 if rank else 0]
        else:
            initial = []
        for tokens, owner, check in _batches(rank, ranks, initial):
            x = torch.randn(tokens, spec.hidden, dtype=torch.bfloat16, device="cuda")
            scores = torch.randn(tokens, spec.num_experts, device="cuda")
            if owner is not None:
                scores[:, owners != owner] = -torch.inf
            logits, ids = scores.topk(spec.top_k)
            args = x, ids.int(), logits.softmax(1)
            out = engine.forward(layer, *args)
            if check:
                expected = reference.moe_experts(spec, *args, weights)
                assert_close_to_reference(out, expected, E4M3_TOLERANCE)

        torch.cuda.synchronize()
        dist.barrier()


def _run(rank: int, ranks: int, url: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=ranks, init_method=url)
    try:
        torch.manual_seed(17 + rank)
        _exercise(rank, ranks, os.environ["JQ_QWEN3_30B_A3B_PATH"], 0)
        _exercise(rank, ranks, os.environ["JQ_GLM_4_5_AIR_PATH"], 1)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("fraction", [1, 2])
def test_ep(tmp_path: Path, fraction: int) -> None:
    ranks = torch.cuda.device_count() // fraction
    if torch.cuda.device_count() < 2:
        pytest.skip("EP inference needs at least two visible GPUs")
    mp.spawn(_run, args=(ranks, (tmp_path / "store").as_uri()), nprocs=ranks)
