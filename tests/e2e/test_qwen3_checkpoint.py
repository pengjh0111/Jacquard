import json
import os
from pathlib import Path

import jacquard as jq
import pytest
import torch
from jacquard.runtime import weights_from_block
from safetensors import safe_open
from test_moe_layer import check_internal, inputs
from transformers import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock


def test_qwen3_checkpoint(device):
    root = os.environ.get("JQ_QWEN3_30B_A3B_PATH")
    if not root:
        pytest.skip("JQ_QWEN3_30B_A3B_PATH is unset")
    path = Path(root)
    config = Qwen3MoeConfig.from_pretrained(path, local_files_only=True)
    with torch.device("meta"):
        hf = Qwen3MoeSparseMoeBlock(config)
    weight_map = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.layers.0.mlp."
    shards = {}
    for key in hf.state_dict():
        shards.setdefault(weight_map[prefix + key], []).append(key)
    weights = {}
    for file, keys in shards.items():
        with safe_open(path / file, framework="pt", device=device.index) as shard:
            for key in keys:
                weights[key] = shard.get_tensor(prefix + key)
    hf.load_state_dict(weights, assign=True)
    block = jq.from_qwen3_moe(hf)
    artifact = jq.compile(block, device=device.index)
    engine = jq.Engine(artifact, device=device.index)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    for valid in (1, 64):
        x, count = inputs(block, valid, device)
        check_internal(engine.forward(0, x, count), x, block, valid)
