"""Switch between single and coupled executors at identical cuts."""

import jacquard as jq
import torch
from conftest import SPECS
from jacquard.runtime import weights_from_block
from jacquard.tools.plancheck import check
from jqbench.engines import routed
from test_moe_layer import check_experts
from test_plan_matrix import prepare


def test_pairs(device):
    spec = routed(SPECS["qwen3"], "external")
    options = {
        "compile": {
            "dispatch": "queue",
            "kernel": {"warpgroups": 2},
            "fragments": {"capacity": 1},
            "variants": [dict(family="row", N=n, S=i) for n in (8, 16) for i in (1, 2)],
            "pool": {"window": 2, "page_k": [64, 64]},
        }
    }
    schedule = jq.compile(spec, device=device.index, schedule=options).schedule
    built = schedule["compile"]
    tables = schedule["runtime"]["tables"]
    built["modes"].append(dict(built["modes"][0], executors=["pair", "pair"]))
    for sharing in ("weight", "activation"):
        built["variants"].append({"family": "share_" + sharing, "N": 8, "S": 1})
    # Let the compiler price the added pair families from calibration.
    for key in ("page_cost", "merge_cost", "chain_fixed", "up_source_cost", "mode", "feed"):
        del tables[key]
    artifact = jq.compile(spec, device=device.index, schedule=schedule)
    use = artifact.manifest["kernels"][0]["resources"]
    assert use["stack_bytes"] == use["spill_store_bytes"] == use["spill_load_bytes"] == 0, use
    block = jq.JqMoEBlock.random(spec, device, seed=13)
    engine = jq.Engine(artifact, device.index)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    end = schedule["limits"]["max_tokens"]
    for share, width, states, kind in [("weight", 16, 1, "stream"), ("activation", 8, 2, "outer")]:
        row = dict(end=end, S=states, kind=kind, width=width, resident_width=8, outer_width=8)
        for b, dist in [(7, "uniform"), (17, "all-same"), (65, "hot:8"), (200, "zipf:1.2")]:
            target = [dict(end=end, cost=1)]
            engine.set_runtime_schedule(
                {"tables": {"strategy": [row], "sigma": 1 << 16, "lease_target": target}}
            )
            _, args, call, expected = prepare(({"external": engine}, block), device, b, dist)
            for sigma in (1 << 16, 0):
                engine.set_runtime_schedule(
                    {
                        "tables": {
                            "strategy": [dict(row, sharing=share)],
                            "sigma": sigma,
                            "lease_target": target,
                        }
                    }
                )
                assert engine.runtime_schedule()["tables"]["lease_target"] == target
                plan = engine.dump_plan(b, args)
                check(plan)
                out = plan["output"]
                assert {r["mode"] for r in plan["leases"]} == ({1} if share == "weight" else {0, 1})
                if sigma:
                    assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
                else:
                    assert any(r["first_parts"] > 1 for r in plan["leases"])
                    check_experts(
                        out, args["hidden"], args["topk_ids"], args["topk_weights"], block, b
                    )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    replay = call()
                for _ in range(20):
                    graph.replay()
                    assert torch.equal(replay.view(torch.uint8), out.view(torch.uint8))
                    assert torch.equal(call().view(torch.uint8), out.view(torch.uint8))
