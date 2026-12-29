"""A device allocation may still have a reader ahead of us on the current stream."""

from pathlib import Path
from unittest.mock import patch

import torch
from compare.diagnostics.projections import Projection, build


def test_projection_descriptor_order(tmp_path: Path):
    with torch.cuda.stream(torch.cuda.Stream()):
        build(tmp_path)
        lib = tmp_path / "project.so"

        def matrix(m, n):
            return torch.zeros((m, n), device="cuda", dtype=torch.bfloat16)

        data = dict(
            x=matrix(2, 128),
            w13=matrix(128, 128),
            w2=matrix(128, 64),
            scores=torch.ones(2, device="cuda"),
            hidden=matrix(2, 64),
            slots=matrix(2, 128),
        )
        # Warm the library and reserve identical storage for the next allocation.
        warm = Projection(lib, data, 128)
        previous = torch.full_like(warm.maps, 0x5A)
        snapshot = torch.empty_like(previous)
        allocate = torch.empty

        def reuse(shape, **kwargs):
            if torch.device(kwargs["device"]).type == "cuda":
                assert tuple(shape) == previous.shape and kwargs["dtype"] == previous.dtype
                return previous
            return allocate(shape, **kwargs)

        torch.cuda.current_stream().synchronize()
        with patch.object(torch, "empty", reuse):
            torch.cuda._sleep(80_000_000)
            snapshot.copy_(previous)
            op = Projection(lib, data, 128)
        assert op.maps.data_ptr() == previous.data_ptr()
        assert torch.all(snapshot == 0x5A), f"{int((snapshot != 0x5A).sum())} bytes overwritten"
        assert torch.equal(op.maps, warm.maps)
        for _, _, operation, grid in op.menu():
            op.run(operation, grid)
        assert not data["hidden"].count_nonzero() and not data["slots"].count_nonzero()
