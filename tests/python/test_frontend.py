import os

import torch
from jacquard import from_checkpoint


def test_rank_weights():
    spec, load = from_checkpoint(os.environ["JQ_QWEN3_30B_A3B_PATH"], layer=0, ranks=8)
    tensors = load(rank=3)
    assert tensors["gate"].shape == (spec.num_experts // 8, 768, 2048)
    assert tensors["down_scale"].shape == (spec.num_experts // 8, 16, 6)
    assert tensors["up"].dtype == torch.float8_e4m3fn
