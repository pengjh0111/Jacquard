import jacquard as jq
import pytest
import torch
from compare.workloads import SPECS
from jacquard.runtime import weights_from_block
from jqbench.engines import routed
from jqbench.routing import make_ids
from test_moe_layer import check_experts, check_internal, inputs


@pytest.mark.parametrize("name", list(SPECS)[1:])
@pytest.mark.parametrize("mode", ("internal", "external"))
def test_workload(name, mode, device):
    spec = routed(jq.MoESpec.from_json(SPECS[name]), mode)
    artifact = jq.compile(spec, device=device.index)
    for kernel in artifact.manifest["kernels"]:
        usage = kernel["resources"]
        assert usage["spill_store_bytes"] == usage["spill_load_bytes"] == 0, (
            name,
            kernel["interval"],
            usage,
        )
    block = jq.JqMoEBlock.random(spec, device, seed=13)
    engine = jq.Engine(artifact, device.index)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    b = 64
    x, valid = inputs(block, b, device)
    if mode == "internal":
        check_internal(engine.forward(0, x, valid), x, block, b)
    else:
        k = spec.routing.top_k
        ids = make_ids("hot:8", b, spec.num_experts, k, 7).to(device)
        weights = torch.full_like(ids, 1 / k, dtype=torch.float32)
        check_experts(engine.forward_routed(0, x, ids, weights, valid), x, ids, weights, block, b)
