import jacquard  # noqa: F401
import torch
from torch._subclasses.fake_tensor import FakeTensorMode


def test_runtime_shapes_without_handle():
    with FakeTensorMode():
        x = torch.empty((13, 256), dtype=torch.bfloat16)
        valid = torch.empty((), dtype=torch.int32)
        out, ids, weights = torch.ops.jacquard.moe_forward(-1, 0, x, valid, 3)
        assert ids.shape == weights.shape == (13, 3)
        assert (ids.dtype, weights.dtype) == (torch.int32, torch.float32)
        routed = torch.ops.jacquard.moe_forward_routed(-1, 0, x, ids, weights, valid)
        for y in (out, routed):
            assert y.shape == x.shape and y.dtype == x.dtype and y.device == x.device
