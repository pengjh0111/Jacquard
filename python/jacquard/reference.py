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


def router_bounds(
    x: Tensor, w_router: Tensor, dtype: DType, splits: int = 1
) -> tuple[Tensor, Tensor]:
    """Return extremal rounded logits. One split bounds all legal reduction trees."""
    h = x.shape[-1]
    if splits < 1 or h % splits:
        raise ValueError(f"router_bounds: invalid split count {splits} for depth {h}")
    n = h // splits + splits - 1
    u = torch.finfo(torch.float32).eps / 2
    gamma = n * u / (1 - n * u)
    a, b = x.double(), w_router.double().T
    exact = a @ b
    radius = gamma * (a.abs() @ b.abs())
    kind = TORCH_DTYPES[dtype]
    return (exact - radius).to(kind).double(), (exact + radius).to(kind).double()


def router_validity(
    ids: Tensor,
    weights: Tensor,
    x: Tensor,
    w_router: Tensor,
    dtype: DType,
    renorm: bool,
    *,
    splits: int = 1,
) -> tuple[Tensor, Tensor]:
    """Check expert membership and weight bounds independently for each valid token."""
    low, high = router_bounds(x, w_router, dtype, splits)
    experts = low.shape[-1]
    k = ids.shape[-1]
    legal = ((ids >= 0) & (ids < experts)).all(1)
    selected = ids.long().clamp(0, experts - 1)
    mask = torch.zeros_like(low, dtype=torch.bool).scatter_(1, selected, True)
    extreme = torch.where(mask, high, low)
    winners = extreme.argsort(dim=1, descending=True, stable=True)[:, :k]
    legal &= (mask.sum(1) == k) & mask.gather(1, winners).all(1)
    # Increase only this logit to maximize its probability. Renormalization
    # cancels excluded terms before accounting for FP32 rounding.
    if renorm:
        low = low.masked_fill(~mask, -torch.inf)
        high = high.masked_fill(~mask, -torch.inf)
    shift = high.amax(1, keepdim=True)
    a, b = (low - shift).exp(), (high - shift).exp()
    lo = a.gather(1, selected)
    hi = b.gather(1, selected)
    lower = lo / (lo + (b.sum(1, keepdim=True) - hi))
    upper = hi / (hi + (a.sum(1, keepdim=True) - lo))
    u = torch.finfo(torch.float32).eps / 2
    operations = experts + (k + 2 if renorm else 0) + 8
    error = (operations * u) / (1 - operations * u)
    error += (
        u
        * (high.max(1).values - low.masked_fill(~torch.isfinite(low), torch.inf).min(1).values)[
            :, None
        ]
    )
    slack = torch.finfo(torch.float32).tiny
    weight_ok = (
        (weights >= lower * (1 - error) - slack) & (weights <= upper * (1 + error) + slack)
    ).all(1)
    return legal, weight_ok
