"""Use the same two-group entry for both operand orders and identical page cuts."""

import jacquard as jq
import torch
from conftest import SPECS
from jacquard.runtime import weights_from_block
from jacquard.tools.plancheck import check
from jqbench.engines import routed
from test_moe_layer import check_experts
from test_plan_matrix import prepare


def test_token_m(device):
    spec = routed(SPECS["qwen3"], "external")
    options = {
        "compile": {
            "kernel": {"warpgroups": 2},
            "fragments": {"capacity": 1},
            "pool": {"window": 2, "page_k": [64, 64]},
        }
    }
    row = jq.compile(spec, device=device.index, schedule=options)
    schedule = row.schedule
    built = schedule["compile"]
    tables = schedule["runtime"]["tables"]
    built["variants"].append({"family": "token", "N": 128, "S": 1})
    for m in built["modes"]:
        m["activation_bytes"] = m["slots"] * 64 * max(built["pool"]["page_k"]) * 2
    for key in ("page_cost", "merge_cost", "chain_fixed"):
        tables[key].extend(tables[key][-2:])
    tables["mode"].append(0)
    tables["feed"].append("delegate")
    artifact = jq.compile(spec, device=device.index, schedule=schedule)
    use = artifact.manifest["kernels"][0]["resources"]
    assert use["stack_bytes"] == use["spill_store_bytes"] == use["spill_load_bytes"] == 0, use
    block = jq.JqMoEBlock.random(spec, device, seed=13)
    engine = jq.Engine(artifact, device.index)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    end = schedule["limits"]["max_tokens"]
    config = dict(end=end, S=1, kind="stream", resident_width=8, outer_width=8)
    for b, dist in [(7, "uniform"), (65, "all-same"), (200, "zipf:1.2"), (1024, "hot:8")]:
        engine.set_runtime_schedule(
            {"tables": {"strategy": [dict(config, width=32)], "sigma": 1 << 16}}
        )
        _, args, call, expected = prepare(({"external": engine}, block), device, b, dist)
        for kind, feed, sigma in [
            ("stream", "self", 1 << 16),
            ("packed", "delegate", 1 << 16),
            ("stream", "delegate", 0),
        ]:
            table = [dict(config, width=64, token_rows=128, kind=kind)]
            engine.set_runtime_schedule(
                {
                    "tables": {
                        "strategy": table,
                        "feed": [feed] * len(tables["feed"]),
                        "sigma": sigma,
                        "lease_target": [dict(end=end, cost=1)],
                    }
                }
            )
            plan = engine.dump_plan(b, args)
            check(plan)
            assert all(r["token_rows"] == 128 for r in plan["leases"])
            out = plan["output"]
            if sigma:
                assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
            else:
                assert any(r["first_parts"] > 1 for r in plan["leases"])
                check_experts(out, args["hidden"], args["topk_ids"], args["topk_weights"], block, b)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                replay = call()
            for _ in range(20):
                graph.replay()
                assert torch.equal(replay.view(torch.uint8), out.view(torch.uint8))
                assert torch.equal(call().view(torch.uint8), out.view(torch.uint8))
        if dist == "zipf:1.2":
            engine.set_runtime_schedule(
                {
                    "tables": {
                        "strategy": [
                            dict(config, width=8, end=8),
                            dict(config, width=64, token_rows=128),
                        ]
                    }
                }
            )
            plan = engine.dump_plan(b, args)
            check(plan)
            assert {r["token_rows"] for r in plan["leases"]} == {0, 128}
            check_experts(
                plan["output"], args["hidden"], args["topk_ids"], args["topk_weights"], block, b
            )
