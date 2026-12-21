"""Construct the installed PyTorch Qwen3 expert module and identify its factory."""

import inspect
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import torch
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_qwen3_moe import Qwen3MoE, create_moe
from transformers import Qwen3MoeConfig

cfg = Qwen3MoeConfig(
    hidden_size=2048,
    intermediate_size=768,
    moe_intermediate_size=768,
    num_experts=8,
    num_experts_per_tok=2,
    torch_dtype=torch.bfloat16,
)
config = ModelConfig(pretrained_config=cfg, moe_backend="CUTLASS")
with torch.device("cuda"):
    layer = Qwen3MoE(config, torch.cuda.Stream(), layer_idx=0)
    gate = layer.gate.routing_method
    inputs = torch.arange(8, device="cuda", dtype=torch.float32).unsqueeze(0)
    selected = gate.apply(inputs)
metadata = dict(
    command="bash reports/m5.2/experiments/trtllm/run.sh",
    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])),
    version=version("tensorrt_llm"),
    torch=str(torch.__version__),
    gpu=str(torch.cuda.get_device_properties(0).uuid),
    factory=inspect.getmodule(create_moe).__name__,
    source=Path(inspect.getfile(create_moe)).name,
    parameters=list(inspect.signature(create_moe).parameters),
    gate=type(gate).__name__,
    selected=[dict(dtype=str(t.dtype), values=t.tolist()) for t in selected],
    experts=type(layer.experts).__name__,
    weights={k: list(v.shape) for k, v in layer.experts.named_parameters()},
)
print(json.dumps(metadata))
