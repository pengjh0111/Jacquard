import torch
from jacquard import DType, Encoding, MoESpec, ScalarExpr, reference


def test_shared_output():
    enc = Encoding(DType.bf16)
    expr = ScalarExpr.trace(lambda a, b: a + b)
    spec = MoESpec(128, 128, 1, 1, expr, enc, enc, 128, 1, ((0,),), 1)
    weights = {}
    for prefix in ("", "s"):
        weights[prefix + "w13"] = torch.eye(128).repeat(1, 2, 1)
        weights[prefix + "w2"] = torch.eye(128)[None]
    x = torch.ones(1, 128, dtype=torch.bfloat16)
    y = reference.moe_experts(spec, x, torch.tensor([[0]]), torch.tensor([[0.5]]), weights)
    torch.testing.assert_close(y, 3 * x)
