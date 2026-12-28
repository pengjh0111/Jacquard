"""Out-of-band observations of the actual inputs and graph replay outputs."""

import base64
import hashlib
import json
import subprocess
import sys
import zlib
from importlib.metadata import version
from pathlib import Path

import torch


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tensor(value: torch.Tensor) -> dict:
    array = value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    return dict(shape=list(value.shape), dtype=str(value.dtype), sha256=sha(array))


def inputs(values: dict) -> dict:
    return {name: tensor(t) for name, t in values.items()}


def identity(method: str, data: dict) -> dict:
    info = dict(
        interpreter=sys.executable,
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=str(torch.__version__),
        inputs=inputs(data),
        weights=[],
        valid=len(data["x"]),
    )
    if method.startswith("jq-"):
        import jacquard as jq

        directory = Path(jq.__file__).resolve().parent
        info.update(package=str(directory), extension=sha(Path(jq._C.__file__).read_bytes()))
        for root in directory.parents:
            if (root / ".git").exists():

                def git(*args, root=root):
                    return subprocess.check_output(
                        ["git", "-C", str(root), *args], text=True
                    ).strip()

                info.update(
                    commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain"))
                )
                break
    else:
        info.update(version=version(method.split("-")[0]))
    return info


def artifact_record(artifact, engine) -> dict:
    raw = (artifact.dir / "runtime.bin").read_bytes()
    device = engine._table.cpu().numpy().tobytes()
    if raw != device:
        raise ValueError("device runtime table differs from compiled bytes")
    doc = json.loads((artifact.dir / "schedule.json").read_text())
    if doc != artifact.schedule or doc["runtime"] != engine.runtime_schedule():
        raise ValueError("engine schedule differs from resolved artifact")
    return dict(
        files={
            name: sha((artifact.dir / name).read_bytes())
            for name in (
                "kernel.cubin",
                "kernel.cu",
                "manifest.json",
                "runtime.bin",
                "schedule.json",
                "input.mlir",
                "probes.json",
                "policy.yaml",
                "device.json",
            )
        },
        runtime=base64.b64encode(zlib.compress(device)).decode(),
        resolved=doc,
        resources=artifact.manifest["kernels"],
    )


def graph_outputs(calls: list, data: dict, destination: str) -> None:
    """Two passes per graph. Clones are confined to the diagnostic graph."""

    def values(result):
        if isinstance(result, torch.Tensor):
            if "ids" not in data:
                raise ValueError("internal graph did not expose its selected route")
            return result, data["ids"], data["weights"]
        return result

    stream = torch.cuda.current_stream()
    for call in calls:
        call()
    diagnostic = torch.cuda.CUDAGraph()
    held = []
    with torch.cuda.graph(diagnostic, stream=stream):
        for call in calls * 2:
            held.append(tuple(t.clone() for t in values(call())))
    rows = []
    for replay in range(2):
        diagnostic.replay()
        for i, triple in enumerate(held):
            rows.append((replay, i // len(calls), i % len(calls), [t.cpu() for t in triple]))
    ordinary = torch.cuda.CUDAGraph()
    with torch.cuda.graph(ordinary, stream=stream):
        for call in calls * 2:
            last = values(call())
    ordinary.replay()
    ordinary.replay()
    rows.append((2, 1, len(calls) - 1, [t.cpu() for t in last]))
    data["x"].neg_()
    ordinary.replay()
    rows.append((3, 1, len(calls) - 1, [t.cpu() for t in last]))
    data["x"].neg_()
    with open(destination, "xb") as output:
        torch.save(rows, output)
