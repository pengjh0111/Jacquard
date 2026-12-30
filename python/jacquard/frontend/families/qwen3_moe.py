import torch.nn.functional as F
from torch import Tensor

from ...spec import DType, Encoding

experts_key = "num_experts"
scale_suffix = "weight_scale_inv"
projections = ("gate_proj", "up_proj", "down_proj")


def encodings(config: dict) -> tuple[Encoding, Encoding]:
    q = config["quantization_config"]
    if (
        q.get("fmt") != "e4m3"
        or q.get("weight_block_size") != [128, 128]
        or q.get("activation_scheme") != "dynamic"
    ):
        raise ValueError(f"qwen3_moe: unsupported quantization {q}")
    return Encoding(DType.e4m3, tuple(q["weight_block_size"])), Encoding(
        DType.e4m3, (1, q["weight_block_size"][1])
    )


def activation(gate: Tensor, up: Tensor) -> Tensor:
    return F.silu(gate) * up
