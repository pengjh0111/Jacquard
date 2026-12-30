import torch
from jacquard.packer import pack


def test_interleave():
    gate = torch.arange(8).reshape(2, 4, 1)
    expected = [[0, 1, 8, 9, 2, 3, 10, 11], [4, 5, 12, 13, 6, 7, 14, 15]]
    assert pack(gate, gate + 8, 2).squeeze(-1).tolist() == expected
