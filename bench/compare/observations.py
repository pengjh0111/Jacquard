"""Out-of-band observations of the actual inputs and graph replay outputs."""

import base64
import hashlib
import json
import subprocess
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from importlib.metadata import distributions, version
from pathlib import Path

import torch


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tensor(value: torch.Tensor) -> dict:
    array = value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    block = 8 * 1024**2
    if array.size <= block:
        return dict(shape=list(value.shape), dtype=str(value.dtype), sha256=sha(array))
    # The ordered tuple of chunk digests covers every byte on every consumption.
    with ThreadPoolExecutor(max_workers=16) as pool:
        hashes = pool.map(sha, (array[i : i + block] for i in range(0, array.size, block)))
        tree = sha(b"".join(bytes.fromhex(digest) for digest in hashes))
    return dict(shape=list(value.shape), dtype=str(value.dtype), sha256=tree, chunk_bytes=block)


def inputs(values: dict) -> dict:
    return {name: tensor(t) for name, t in values.items()}


@cache
def deepgemm_owner() -> dict:
    """Identify the actual shared object even when bundled in a larger wheel."""
    from deep_gemm import deep_gemm_cpp

    path = Path(deep_gemm_cpp.__file__).resolve()
    owners = [
        dist
        for dist in distributions()
        if any(
            f.name == path.name and dist.locate_file(f).resolve() == path for f in dist.files or ()
        )
    ]
    if len(owners) != 1:
        raise ValueError(f"DeepGEMM extension {path} has {len(owners)} recorded owners")
    dist = owners[0]
    return dict(
        distribution=dist.name,
        version=dist.version,
        extension=sha(path.read_bytes()),
        library=str(path),
    )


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
    elif method == "deepgemm":
        info.update(deepgemm_owner())
    else:
        package = {
            "flashinfer": "flashinfer-python",
            "trtllm": "tensorrt-llm",
        }.get(method.split("-")[0], method.split("-")[0])
        info.update(version=version(package))
    return info


def artifact_record(artifact, engine, descriptor=None) -> dict:
    raw = (artifact.dir / "runtime.bin").read_bytes()
    device = engine._table.cpu().numpy().tobytes()
    if descriptor:
        if sha(device[len(raw) : len(raw) + descriptor["bytes"]]) != descriptor["blob"]:
            raise ValueError("stale plan suffix")
        device = device[: len(raw)]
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


def graph_outputs(
    calls: list, data: dict, destination: str, refresh=None, *, node_log: list | None = None
) -> None:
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
    if node_log is not None:
        from .diagnostics.nodes import Capture

        capture = Capture(stream.cuda_stream)
    with torch.cuda.graph(ordinary, stream=stream):
        for call in calls * 2:
            last = values(call())
            if node_log is not None:
                node_log.append(capture.delta())
    ordinary.replay()
    ordinary.replay()
    rows.append((2, 1, len(calls) - 1, [t.cpu() for t in last]))
    data["x"].neg_()
    if refresh is not None:
        refresh(True)
    ordinary.replay()
    rows.append((3, 1, len(calls) - 1, [t.cpu() for t in last]))
    data["x"].neg_()
    if refresh is not None:
        refresh(False)
    with open(destination, "xb") as output:
        torch.save(rows, output)


def plans(engine, data: dict, valid: torch.Tensor, layers: int, *, actions: bool = False) -> list:
    from jacquard.tools.plancheck import check

    result = []
    for layer in range(layers):
        args = dict(hidden=data["x"], valid_tokens=valid, layer=layer)
        if "ids" in data:
            args.update(topk_ids=data["ids"], topk_weights=data["weights"])
        plan = engine.dump_plan(len(data["x"]), args)
        check(plan)

        def group(fields, plan=plan):
            return sha(
                json.dumps(
                    sorted([[r[k] for k in fields.split()] for r in plan["leases"]]),
                    separators=(",", ":"),
                ).encode()
            )

        domain = (
            "projection expert block begin end count offset rows blocks pages "
            "page stop part first_parts last_parts states width token_rows strategy"
        )
        result.append(
            dict(
                layer=layer,
                epoch=plan["generation"],
                ids=tensor(torch.tensor(plan["ids"], dtype=torch.int32))["sha256"],
                output=tensor(plan["output"])["sha256"],
                decomposition=group(domain),
                owner=group(domain + " owner"),
                executor=group(domain + " executor"),
                leases=len(plan["leases"]),
                migrations=len(plan["migrations"]),
                transfers=sum(r["owner"] != r["executor"] for r in plan["leases"]),
                phases=plan["page_k"],
                supply=engine.runtime_schedule()["tables"]["feed"],
            )
        )
        if actions:
            leases = plan["leases"]
            final = max(leases, key=lambda entry: entry["end_ns"])
            result[-1].update(
                split_parts=sum(r["part"] > 0 for r in leases),
                switches=len(plan["mode_changes"]),
                delayed=sum(bool(r["blocked_ns"]) for r in leases),
                cost=group(domain + " cost"),
                last={
                    k: final[k]
                    for k in (
                        "projection",
                        "expert",
                        "block",
                        "owner",
                        "executor",
                        "part",
                        "end_ns",
                        "start_ns",
                        "issue_ns",
                        "id",
                    )
                },
                first_issue=min(r["issue_ns"] for r in leases),
                transfer_kinds=[x["transfer_kind"] for x in plan["migrations"]],
            )
    return result
