"""Reference semantics shared by capture operators and tests."""

import torch
from torch import Tensor
from torch.nn import functional as F

from .spec import DType

TORCH_DTYPES = {DType.bf16: torch.bfloat16, DType.f16: torch.float16, DType.f32: torch.float32}


def router_logits(x: Tensor, w_router: Tensor, logits_dtype: DType) -> Tensor:
    return (x.double() @ w_router.double().T).to(TORCH_DTYPES[logits_dtype])


def select_topk(logits: Tensor, top_k: int, renorm: bool) -> tuple[Tensor, Tensor]:
    ids = logits.argsort(dim=-1, descending=True, stable=True)[..., :top_k]
    weights = logits.double().softmax(dim=-1).gather(-1, ids)
    if renorm:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return ids.to(torch.int32), weights.float()


def _expert(x: Tensor, w13: Tensor, w2: Tensor) -> Tensor:
    gate, up = (x.double() @ w13.double().T).chunk(2, dim=-1)
    h = (F.silu(gate) * up).to(x.dtype)
    return h.double() @ w2.double().T


def moe_experts(
    x: Tensor,
    topk_ids: Tensor,
    topk_weights: Tensor,
    w13: Tensor,
    w2: Tensor,
    ws13: Tensor | None = None,
    ws2: Tensor | None = None,
) -> Tensor:
    tokens, hidden = x.shape
    top_k = topk_ids.shape[1]
    staging = torch.zeros((tokens, top_k, hidden), device=x.device, dtype=torch.float64)
    for e in range(w13.shape[0]):
        token, choice = torch.where(topk_ids == e)
        if token.numel():
            staging[token, choice] = _expert(x[token], w13[e], w2[e])
    out = torch.zeros((tokens, hidden), device=x.device, dtype=torch.float64)
    for k in range(top_k):
        weight = torch.where(topk_ids[:, k] < 0, 0.0, topk_weights[:, k])
        out = out + weight[:, None].double() * staging[:, k, :]
    if ws13 is not None and ws2 is not None:
        out = out + _expert(x, ws13, ws2)
    return out.to(x.dtype)
