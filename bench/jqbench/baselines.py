"""Optional external-routing benchmark for an existing vLLM installation."""

from collections.abc import Callable

import torch
from jacquard import JqMoEBlock, MoESpec


def vllm_fused_experts() -> tuple[Callable, str] | None:
    try:
        import vllm
        from vllm.model_executor.layers.fused_moe import fused_experts
    except ImportError:
        return None
    return fused_experts, vllm.__version__


class FusedExperts:
    def __init__(self, op: Callable, spec: MoESpec, layers: int) -> None:
        self.op = op
        self.num_layers = layers
        self.blocks = [JqMoEBlock.random(spec, "cuda", seed=i) for i in range(layers)]

    def forward_routed(
        self,
        layer: int,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        block = self.blocks[layer]
        return self.op(x, block.jq_w13, block.jq_w2, weights, ids)
