from dataclasses import replace

import jacquard as jq
import pytest
import torch
from conftest import SPECS
from jacquard.runtime import weights_from_block
from jqbench.engines import routed
from jqbench.routing import make_ids
from test_moe_layer import check_experts, check_internal, inputs

CASES = {
    "local": {"cluster.size": 1, "fixup.sigma_cta": 0},
    "remote": {"fixup.sigma_cluster": 0, "fixup.push_max_bytes": 65536},
    "global": {"cluster.size": 1, "fixup.sigma_global": 0},
    "prefetch": {"prefix.pages": 1},
    "drop": {
        "prefix.pages": 1,
        "prefix.ring": True,
        "sharing.order": "temporal",
        "fixup.sigma_cta": 0,
        "fixup.sigma_cluster": 0,
        "fixup.sigma_global": 0,
    },
}


@pytest.fixture(scope="module", params=CASES)
def mechanism(request, device):
    case = request.param
    spec = replace(routed(SPECS["qwen3"], "external"), buckets=(1, 512, 1024))
    block = jq.JqMoEBlock.random(spec, device, seed=38)
    artifact = jq.compile(spec, device=device.index, policy_overrides=CASES[case], trace=True)
    engine = jq.Engine(artifact, device=device.index)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    return case, engine, block


@pytest.mark.parametrize("routing", ["uniform", "zipf:1.2", "hot:8", "all-same", "missing"])
@pytest.mark.parametrize("valid", [1, 500, 1000])
def test_forced_external(mechanism, device, valid, routing):
    name, engine, block = mechanism
    x, count = inputs(block, valid, device)
    k = block.spec.routing.top_k
    ids = torch.full((len(x), k), -1, device=device, dtype=torch.int32)
    if routing == "all-same":
        ids[:valid] = torch.arange(k, device=device)
    else:
        ids[:valid] = make_ids(
            "uniform" if routing == "missing" else routing, valid, block.spec.num_experts, k, 7
        ).to(device)
    if routing == "missing":
        ids[:16] = -1
        ids[::2, 0] = -1
    weights = torch.full_like(ids, 1 / k, dtype=torch.float32)
    first = engine.forward_routed(0, x, ids, weights, count)
    check_experts(first, x, ids, weights, block, valid)
    second = engine.forward_routed(0, x, ids, weights, count)
    assert torch.equal(first.view(torch.uint8), second.view(torch.uint8))
    if valid == 1 and routing == "all-same" and name != "prefetch":
        records = engine.read_trace()
        codes = engine.artifact.manifest["kernels"][0]["opcodes"]
        code = next(o["id"] for o in codes if o["name"] == name)
        assert (records["kind"] == code).any()


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("skew", [False, True])
def test_forced_internal(build_engine, device, case, skew):
    engine, block = build_engine("synthetic", skew, buckets=(17,), overrides=CASES[case])
    x, count = inputs(block, 7, device, skew)
    first = engine.forward(0, x, count)
    check_internal(first, x, block, 7)
    for a, b in zip(first, engine.forward(0, x, count), strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
