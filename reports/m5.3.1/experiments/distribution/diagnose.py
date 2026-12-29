"""Localize failed admission to physical operands without retrying the measurement."""

import torch
from evidence import require


def discrepancies(parts: list, phase: str, actual: torch.Tensor, expected: torch.Tensor) -> dict:
    """Keep all bad coordinates and an independent CPU dot for each affected row."""
    x, y = actual.cpu().double(), expected.cpu().double()
    delta = (x - y).abs()
    limit = 0.01 * y.abs().max() + 0.01 * y.abs()
    invalid = ((delta > limit) | ~torch.isfinite(delta)).nonzero().flatten().tolist()
    records = []
    start = 0
    for op, ref, row in parts:
        data = op.data
        out = data["hidden" if phase == "up" else "slots"]
        end = start + out.numel()
        positions = [v for v in invalid if start <= v < end]
        if positions:
            local = out.cpu()
            for r in sorted({(p - start) // out.shape[1] for p in positions}):
                cols = [
                    (p - start) % out.shape[1]
                    for p in positions
                    if (p - start) // out.shape[1] == r
                ]
                loc = [start + r * out.shape[1] + c for c in cols]
                if phase == "up":
                    channels = torch.tensor(cols)
                    g = channels // 8 * 16 + channels % 8
                    inp = data["x"][r].cpu().double()
                    weight = data["w13"].cpu().double()
                    independent = (
                        torch.nn.functional.silu(weight[g] @ inp) * (weight[g + 8] @ inp)
                    ).bfloat16()
                    grouped = ref[r, cols].cpu().double().tolist()
                else:
                    independent = (data["w2"].cpu().double()[cols] @ ref[r].cpu().double()) * float(
                        data["scores"][r]
                    )
                    grouped = None
                records.append(
                    dict(
                        expert=row["expert"],
                        row=r,
                        rows=len(out),
                        columns=cols,
                        flat=loc,
                        actual=x[loc].tolist(),
                        target=y[loc].tolist(),
                        separate=local[r, cols].double().tolist(),
                        grouped=grouped,
                        cpu=independent.double().tolist(),
                    )
                )
        start = end
    require(
        start == len(x) == len(y) and sum(len(r["flat"]) for r in records) == len(invalid),
        "projection failure geometry",
    )
    return dict(elements=len(y), outside=len(invalid), rows=records)
