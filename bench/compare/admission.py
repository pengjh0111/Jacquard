"""Independent BF16 admission for identified graph outputs. Never called during timing."""

from pathlib import Path

import torch
from jacquard import reference

from .observations import inputs, tensor


def error_record(y: torch.Tensor, ref: torch.Tensor) -> dict:
    if y.shape != ref.shape:
        raise ValueError(f"output shape {y.shape} differs from reference {ref.shape}")
    actual, target = y.flatten().double(), ref.flatten().double()
    finite = torch.isfinite(actual) & torch.isfinite(target)
    if not finite.all():
        raise ValueError(f"nonfinite result elements {int((~finite).sum())}")
    delta = (actual - target).abs()
    amplitude = target.abs()
    scale = float(amplitude.max()) if len(actual) else 0.0
    tolerance = 0.01 * scale + 0.01 * amplitude
    ratio = delta / tolerance.clamp_min(torch.finfo(torch.float64).tiny)
    relative = delta / amplitude.clamp_min(torch.finfo(torch.float32).tiny)
    maxima, witness = {}, []
    for name, score in (
        ("reference_max", amplitude),
        ("max_abs", delta),
        ("normalized", ratio),
        ("relative", relative),
    ):
        if len(score):
            i = int(score.argmax())
            witness.append([i, float(actual[i]), float(target[i])])
            maxima[name] = float(score[i])
        else:
            maxima[name] = 0.0
    torch.testing.assert_close(y.float(), ref.float(), rtol=0.01, atol=0.01 * scale)
    outside = int((delta > tolerance).sum())
    if outside:
        raise ValueError(f"{outside} elements outside BF16 tolerance")
    return dict(
        witness=witness,
        metrics=dict(
            **maxima,
            elements=len(actual),
            outside=outside,
            nonfinite=0,
            rtol=0.01,
            atol=0.01 * scale,
            passed=True,
        ),
    )


def evaluate(job: dict, spec, response: dict, path: Path) -> list:
    """Compare against the exact routed output of each replay, including changed X."""
    data = torch.load(job["data"], weights_only=True, map_location="cuda")
    observed = response["identity"]
    if inputs(data) != observed["inputs"]:
        raise ValueError("admission input differs from worker")
    rows = torch.load(path, map_location="cpu", weights_only=True)
    layers = job["layers"]
    expected = [(r, t, i) for r in range(2) for t in range(2) for i in range(layers)]
    expected += [(2, 1, layers - 1), (3, 1, layers - 1)]
    if [tuple(row[:3]) for row in rows] != expected:
        raise ValueError("missing or reordered graph outputs")
    results = []
    for i, state_path in enumerate(job["states"]):
        state = torch.load(state_path, map_location="cpu", mmap=True, weights_only=True)
        if inputs(state) != observed["weights"][i]:
            raise ValueError(f"admission weight mismatch at layer {i}")
        state = {k: v.cuda() for k, v in state.items()}
        for replay, turn, layer, values in rows:
            if layer != i:
                continue
            y, ids, weights = (t.cuda() for t in values)
            x = -data["x"] if replay == 3 else data["x"]
            if "ids" in data:
                if not torch.equal(ids, data["ids"]) or not torch.equal(weights, data["weights"]):
                    raise ValueError("external route changed")
                legal = score = torch.ones(len(x), device=x.device, dtype=torch.bool)
            else:
                legal, score = reference.router_validity(
                    ids,
                    weights,
                    x,
                    state["jq_w_router"],
                    spec.routing.logits_dtype,
                    spec.routing.renorm,
                    splits=response.get("splits", 1),
                )
            if int(legal.sum()) < 0.999 * len(x) or not score[legal].all():
                raise ValueError(f"router admission failed for {replay, turn, i}")
            ref = reference.moe_experts(
                x[legal],
                ids[legal],
                weights[legal],
                state["jq_w13"],
                state["jq_w2"],
                state.get("jq_ws13"),
                state.get("jq_ws2"),
            )
            results.append(
                dict(
                    index=[replay, turn, i],
                    valid=len(x),
                    legal=int(legal.sum()),
                    illegal=torch.where(~legal)[0].tolist(),
                    invalid_score=torch.where(legal & ~score)[0].tolist(),
                    x=tensor(x)["sha256"],
                    ids=tensor(ids)["sha256"],
                    weights=tensor(weights)["sha256"],
                    output=tensor(y)["sha256"],
                    reference=tensor(ref)["sha256"],
                    **error_record(y[legal], ref),
                )
            )
        del state
    return results
