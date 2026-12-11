"""Capture a Transformers Qwen3 MoE block as a Jacquard layer."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from ..reference import TORCH_DTYPES
from ..spec import MoESpec, Routing, RoutingMode, SpecError
from .module import JqMoEBlock

if TYPE_CHECKING:
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock


def from_qwen3_moe(
    block: "Qwen3MoeSparseMoeBlock", buckets: Sequence[int] | None = None
) -> JqMoEBlock:
    w_router = block.gate.weight.detach()
    dtype = next((d for d in TORCH_DTYPES if TORCH_DTYPES[d] == w_router.dtype), None)
    if dtype is None:
        raise SpecError(f"from_qwen3_moe unsupported router dtype {w_router.dtype}")
    args = {} if buckets is None else {"buckets": tuple(buckets)}
    first = block.experts[0]
    spec = MoESpec(
        w_router.shape[1],
        first.gate_proj.out_features,
        block.num_experts,
        Routing(RoutingMode.internal, block.top_k, renorm=block.norm_topk_prob, logits_dtype=dtype),
        dtype,
        **args,
    )
    w13 = torch.stack(
        [
            torch.cat((expert.gate_proj.weight.detach(), expert.up_proj.weight.detach()))
            for expert in block.experts
        ]
    )
    w2 = torch.stack([expert.down_proj.weight.detach() for expert in block.experts])
    return JqMoEBlock(spec, w13, w2, w_router=w_router)
