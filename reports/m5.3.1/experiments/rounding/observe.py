"""Check Layer 2 of a three-layer W1 Graph against both candidate logit precisions."""

import argparse
import lzma
import sys
from contextlib import closing
from pathlib import Path

import torch
from archive import serial, write_once
from compare import admission, run
from evidence import require
from jacquard import reference


def observe(root: Path) -> None:
    stamp = run.env.stamp() | dict(seed=7301, uuid=str(torch.cuda.get_device_properties(0).uuid))
    require(
        not stamp["dirty"] and root.is_absolute() and not root.resolve().is_relative_to(run.ROOT),
        "expected clean native checkout and external output",
    )
    root.mkdir()
    dataset = run.Dataset("W1", root / "inputs", stamp["seed"])
    job, _ = dataset.job(1, "natural")
    require(job["layers"] == 3, "expected three rotated layers for this regression")
    path = root / "captures.pt"
    with closing(run.Worker(sys.executable, "", cache=root / "cache")) as worker:
        response = worker.request(
            dict(
                job,
                method="torch-grouped",
                record=True,
                capture_nodes=True,
                graph_outputs=str(path),
            )
        )
        if "error" in response:
            raise ValueError(response["error"])
    captures = torch.load(path, map_location="cpu", weights_only=True)
    x = torch.load(job["data"], map_location="cuda", weights_only=True)["x"]
    comparisons = []
    for i, file in enumerate(job["states"]):
        state = torch.load(file, map_location="cpu", mmap=True, weights_only=True)
        router = state["jq_w_router"].cuda()
        for replay, turn, layer, values in captures:
            if layer != i:
                continue
            _, ids, weights = values
            actual = -x if replay == 3 else x
            routing = dataset.spec.routing
            valid, score = reference.router_validity(
                ids.cuda(), weights.cuda(), actual, router, routing.logits_dtype, routing.renorm
            )
            logits = actual.double() @ router.double().T
            item = dict(
                index=[replay, turn, layer],
                valid=bool(valid.all()),
                score=bool(score.all()),
                ids=ids.tolist(),
                weights=weights.tolist(),
                logits=logits.tolist(),
            )
            comparisons.append(item)
    result = dict(stamp=stamp, run=response, comparisons=comparisons)
    try:
        result["errors"] = admission.evaluate(job, dataset.spec, response, path)
    except ValueError as exc:
        if "router admission failed for" not in str(exc):
            raise
        result["failure"] = str(exc)
    write_once(root / "observation.json.xz", lzma.compress(serial(result)))
    print(stamp["commit"], result.get("failure", "admitted"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    run.env.require_idle(0)
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        observe(parser.parse_args().out)
