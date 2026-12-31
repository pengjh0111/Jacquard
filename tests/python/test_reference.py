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


def test_scaled_operands():
    # One code times its scale per page. The weight scale covers whole rows, as in GLM.
    act, weight = Encoding(DType.e4m3, (1, 128)), Encoding(DType.e4m3, (1, 256))
    expr = ScalarExpr.trace(lambda a, b: a + b)
    spec = MoESpec(256, 128, 1, 1, expr, weight, act, None, 1, ((0,),), 2)
    eye = torch.eye(128, 256)
    weights = {
        "w13": torch.cat([eye, eye])[None].to(torch.float8_e4m3fn),
        "w13_scale": torch.full((1, 256, 1), 0.5),
        "w2": torch.eye(256, 128)[None].to(torch.float8_e4m3fn),
        "w2_scale": torch.full((1, 256, 1), 2.0),
    }
    x = torch.full((2, 256), 3.0, dtype=torch.bfloat16)
    y = reference.moe_experts(spec, x, torch.zeros(2, 1).int(), torch.ones(2, 1), weights)
    torch.testing.assert_close(y[:, :128], torch.full((2, 128), 6.0, dtype=torch.bfloat16))
    assert not y[:, 128:].any()
