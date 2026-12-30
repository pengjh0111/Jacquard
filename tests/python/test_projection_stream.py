"""A device allocation may still have a reader ahead of us on the current stream."""

from pathlib import Path
from unittest.mock import patch

import pytest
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


def test_projection_single_frame(tmp_path: Path):
    with torch.cuda.stream(torch.cuda.Stream()):
        info = build(tmp_path)
        gen = torch.Generator(device="cuda").manual_seed(616)

        def values(*shape):
            return (torch.randn(*shape, device="cuda", generator=gen) / 16).bfloat16()

        # Both K reductions wrap a page or reach the last partial window.
        # The last token block is short for both contraction directions.
        x, gate, up, down = values(33, 256), values(320, 256), values(320, 256), values(256, 320)
        scores = torch.linspace(0.13, 0.97, len(x), device="cuda")
        w13 = torch.stack((gate.reshape(-1, 8, 256), up.reshape(-1, 8, 256)), 1).reshape(-1, 256)
        hidden = torch.nn.functional.silu(x.double() @ gate.double().T) * (
            x.double() @ up.double().T
        )
        expected = {
            "up": hidden.bfloat16(),
            "down": ((hidden.bfloat16().double() @ down.double().T) * scores[:, None]).bfloat16(),
        }
        for width in (1, 8, 16, 32, 128):
            data = dict(
                x=x,
                w13=w13,
                w2=down,
                scores=scores,
                hidden=torch.empty_like(expected["up"]),
                slots=torch.empty_like(x),
            )
            op = Projection(tmp_path / "project.so", data, width)
            assert 2 * op.single["dynamic"] == op.reserved["dynamic"] == op.resources["dynamic"]
            assert info["standalone"][str(width)]["kernel"] != info["code"][str(width)]["kernel"]
            with pytest.raises(RuntimeError, match="op=5: -5"):
                op.run(5, op.tasks(True) - 1)
            reference = {}
            for level, phase, operation, grid in op.menu(isolate=True):
                if level not in {"L0-single", "L0-budget", "L0"}:
                    continue
                dest = data["hidden" if phase == "up" else "slots"]
                dest.fill_(float("nan"))
                op.run(operation, grid)
                target = expected[phase]
                torch.testing.assert_close(
                    dest, target, atol=1e-2 * target.abs().max().item(), rtol=1e-2
                )
                if phase in reference:
                    assert torch.equal(dest, reference[phase])
                else:
                    reference[phase] = dest.clone()
