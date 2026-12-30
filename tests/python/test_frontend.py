import os

import torch
from jacquard import from_checkpoint


def test_rank_weights():
    spec, load = from_checkpoint(os.environ["JQ_QWEN3_30B_A3B_PATH"], layer=0, ranks=8)
    tensors = load(rank=3)
    assert tensors["w13"].shape == (spec.num_experts // 8, 1536, 2048)
    assert tensors["w2_scale"].shape == (spec.num_experts // 8, 16, 6)
    assert tensors["w2"].dtype == torch.float8_e4m3fn
