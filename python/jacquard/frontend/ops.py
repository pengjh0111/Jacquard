"""Capture operators with eager reference semantics and fake shape functions."""

import torch
from torch import Tensor

from .. import reference
from ..spec import Activation, DType, ScoreFn


@torch.library.custom_op("jq::router_topk", mutates_args=())
def router_topk(
    x: Tensor, w_router: Tensor, top_k: int, score: str, renorm: bool, logits_dtype: str
) -> tuple[Tensor, Tensor]:
    ScoreFn(score)
    logits = reference.router_logits(x, w_router, DType(logits_dtype))
    return reference.select_topk(logits, top_k, renorm)


@router_topk.register_fake
def _router_fake(x, w_router, top_k, score, renorm, logits_dtype):
    del w_router, score, renorm, logits_dtype
    shape = (x.shape[0], top_k)
    return x.new_empty(shape, dtype=torch.int32), x.new_empty(shape, dtype=torch.float32)


@torch.library.custom_op("jq::moe_experts", mutates_args=())
def moe_experts(
    x: Tensor,
    topk_ids: Tensor,
    topk_weights: Tensor,
    w13: Tensor,
    w2: Tensor,
    ws13: Tensor | None,
    ws2: Tensor | None,
    activation: str,
) -> Tensor:
    Activation(activation)
    return reference.moe_experts(x, topk_ids, topk_weights, w13, w2, ws13, ws2)


@moe_experts.register_fake
def _experts_fake(x, topk_ids, topk_weights, w13, w2, ws13, ws2, activation):
    del topk_ids, topk_weights, w13, w2, ws13, ws2, activation
    return x.new_empty(x.shape)
