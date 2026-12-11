import pytest
import torch
from jacquard.packer import pack
from jacquard.spec import SpecError

ENTRY = {
    "name": "w13",
    "dtype": "f16",
    "shape": [2, 24, 3],
    "layout": "gate_up_interleave",
    "group": 4,
    "tma": {"rows": 48, "cols": 3},
}


def test_interleave():
    tensor = torch.arange(2 * 24 * 3, dtype=torch.float16).reshape(2, 24, 3)
    result = pack(ENTRY, tensor, "cpu").reshape_as(tensor)
    for row in range(24):
        j, remainder = divmod(row, 8)
        gate_or_up, within_group = divmod(remainder, 4)
        torch.testing.assert_close(
            result[:, row], tensor[:, gate_or_up * 12 + j * 4 + within_group]
        )


@pytest.mark.parametrize("bad", [torch.zeros((2, 12, 3)), torch.zeros((2, 24, 3))])
def test_requires_manifest_shape_and_dtype(bad):
    with pytest.raises(SpecError, match="w13 expected shape"):
        pack(ENTRY, bad, "cpu")
