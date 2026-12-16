"""Discover interpreters, then ask each environment about its own operator APIs."""

import importlib
import importlib.metadata
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path

PACKAGES = "vllm sglang tensorrt_llm flashinfer deep_gemm torch triton mirage".split()
APIS = {
    "vllm.model_executor.layers.fused_moe": ["fused_experts", "override_config"],
    "sglang.srt.layers.moe.fused_moe_triton.fused_moe": ["fused_experts"],
    "sglang.srt.layers.moe.utils": ["MoeRunnerBackend"],
    "sglang.srt.layers.moe.fused_moe_triton.triton_kernels_moe": ["triton_kernel_fused_experts"],
    "tensorrt_llm._torch.modules.fused_moe": [
        "CutlassFusedMoE",
        "VanillaMoE",
        "TRTLLMGenFusedMoE",
        "create_moe",
    ],
    "flashinfer.fused_moe": [
        "cutlass_fused_moe",
        "cute_dsl_fused_moe_bf16",
        "MoELayer",
        "FrostLowLatencyConfig",
    ],
    "torch.nn.functional": ["grouped_mm"],
    "torch": ["_grouped_mm"],
    "mirage": ["PersistentKernel"],
}


def probe() -> dict:
    data = {"python": sys.version, "packages": {}, "operators": {}}
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            version = getattr(mod, "__version__", None)
            if not version:
                version = {
                    d: importlib.metadata.version(d)
                    for d in importlib.metadata.packages_distributions().get(name, [])
                }
            entry = dict(path=mod.__file__, version=str(version))
            if name == "torch":
                entry["cuda"] = mod.version.cuda
            if name in ("deep_gemm", "mirage"):
                entry["symbols"] = sorted(
                    f for f in dir(mod) if "bf16" in f.lower() or "persistent" in f.lower()
                )
        except Exception as exc:
            entry = dict(error=repr(exc))
        data["packages"][name] = entry
    for path, names in APIS.items():
        if "error" in data["packages"][path.split(".")[0]]:
            continue
        for attr in names:
            try:
                obj = getattr(importlib.import_module(path), attr)
                if hasattr(obj, "__members__"):
                    info = list(obj.__members__)
                else:
                    info = str(inspect.signature(obj)) if inspect.isfunction(obj) else obj.__name__
            except Exception as exc:
                info = dict(error=repr(exc))
            data["operators"][path + "." + attr] = info
    return data


def interpreters() -> list[str]:
    paths = {Path(p) for p in os.get_exec_path()}
    for root in ("/opt", "/root", "/workspace", "/home", "/usr/local", "/data"):
        if Path(root).is_dir():
            result = subprocess.run(
                [
                    "rg",
                    "--files",
                    "--hidden",
                    "--no-ignore",
                    "-g",
                    "pyvenv.cfg",
                    "-g",
                    "**/conda-meta/history",
                    root,
                ],
                capture_output=True,
                text=True,
            )
            for name in result.stdout.splitlines():
                p = Path(name)
                paths.add((p.parent if p.name == "pyvenv.cfg" else p.parent.parent) / "bin")
    found = {}
    for folder in sorted(paths):
        for path in sorted(folder.glob("python*")):
            if re.fullmatch(r"python(3(\.\d+)?)?", path.name) and os.access(path, os.X_OK):
                found.setdefault((folder.resolve(), path.resolve()), str(path))
    return list(found.values())


def inventory() -> dict:
    data = {}
    for path in interpreters():
        try:
            proc = subprocess.run(
                [path, "-I", __file__], text=True, capture_output=True, timeout=180
            )
            results = [s for s in proc.stdout.splitlines() if s.startswith("INVENTORY ")]
            data[path] = (
                json.loads(results[-1][10:])
                if results
                else dict(error=proc.stderr[-1500:], code=proc.returncode)
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            data[path] = dict(error=str(exc))
    return data


if __name__ == "__main__":
    print("INVENTORY " + json.dumps(probe()))
