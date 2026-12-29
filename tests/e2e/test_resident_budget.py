"""A compile-time zero reservation closes every runtime route to resident input."""

import jacquard as jq
import pytest
import torch
from conftest import SPECS
from jacquard.runtime import weights_from_block
from test_moe_layer import check_internal, inputs


def test_no_resident_update(build_engine, device):
    engine, block = build_engine("qwen3")
    before = engine.artifact
    smaller = before.schedule
    budget = smaller["compile"]["modes"][0]["resident_bytes"]
    assert budget > 0
    for mode in smaller["compile"]["modes"]:
        mode["resident_bytes"] = 0
    for row in smaller["runtime"]["tables"]["strategy"]:
        assert row["kind"] != "resident"
        row["resident_width"] = 0
    trimmed = jq.compile(SPECS["qwen3"], device=device.index, schedule=smaller)
    assert trimmed.schedule == smaller
    for a, b in zip(before.manifest["kernels"], trimmed.manifest["kernels"], strict=True):
        assert a["smem_bytes"] - b["smem_bytes"] == budget
    assert (before.dir / "runtime.bin").read_bytes() == (trimmed.dir / "runtime.bin").read_bytes()
    restricted = jq.Engine(trimmed, device.index)
    restricted.set_layer(0, weights_from_block(block, trimmed.manifest))
    x, valid = inputs(block, 9, device)
    ref = engine.forward(0, x, valid)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = restricted.forward(0, x, valid)
    saved = restricted._table.clone()
    with pytest.raises(jq.CompileError, match="forced strategy unavailable"):
        restricted.set_runtime_schedule({"ablation": {"strategy": "resident"}})
    bad = before.schedule["runtime"]["tables"]["strategy"]
    with pytest.raises(jq.CompileError, match="resident_width: not compiled"):
        restricted.set_runtime_schedule({"tables": {"strategy": bad}})
    bad[0].update(width=8, S=1, kind="resident", resident_width=0)
    bad[0].pop("token_rows", None)
    with pytest.raises(jq.CompileError, match="resident tile exceeds resident_bytes"):
        restricted.set_runtime_schedule({"tables": {"strategy": bad}})
    assert restricted.runtime_schedule() == smaller["runtime"] and torch.equal(
        saved, restricted._table
    )
    graph.replay()
    check_internal(out, x, block, 9)
    assert all(torch.equal(a, b) for a, b in zip(out, ref, strict=True))
