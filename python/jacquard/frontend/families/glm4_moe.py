import torch.nn.functional as F
from torch import Tensor

from ...spec import DType, Encoding

experts_key = "n_routed_experts"
scale_suffix = "weight_scale"
projections = ("gate_proj", "up_proj", "down_proj")


def encodings(config: dict) -> tuple[Encoding, Encoding]:
    group = config["quantization_config"]["config_groups"]["group_0"]
    for key, strategy in (("weights", "channel"), ("input_activations", "token")):
        q = group[key]
        if (q["type"], q["num_bits"], q["strategy"]) != ("float", 8, strategy):
            raise ValueError(f"glm4_moe: unsupported {key} {q}")
    # A weight scale spans the hidden width, so it covers the whole row of any matrix here.
    # Activations are quantized at run time. One scale per page lets a tile finish on its own, where
    # a scale per token would wait for every page of the row.
    return Encoding(DType.e4m3, (1, config["hidden_size"])), Encoding(DType.e4m3, (1, 128))


def activation(gate: Tensor, up: Tensor) -> Tensor:
    return F.silu(gate) * up
