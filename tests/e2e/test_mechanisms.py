from dataclasses import replace

import jacquard as jq
import pytest
import torch
from conftest import SPECS
from jacquard.runtime import weights_from_block
from jacquard.tools.plancheck import check
from jacquard.tools.schedule_report import compare
from jqbench.engines import routed
from jqbench.routing import make_ids
from test_moe_layer import check_experts, check_internal, inputs

# Local receivers use an explicitly fixed geometry. The default maximum
# accumulator can be larger than the remaining shared-memory budget.
RECEIVER = {
    "kernel.widths": (8, 16, 32, 64),
    "kernel.pair": 1,
    "ring.page_k": (64,),
    "kernel.depth": 2,
    "cuts.receive_slots": 1,
}
CASES = {
    "local": {**RECEIVER, "cluster.size": 1, "fixup.sigma_cta": 0},
    "remote": {**RECEIVER, "fixup.sigma_cluster": 0, "fixup.push_max_bytes": 65536},
    "global": {"cluster.size": 1, "fixup.sigma_global": 0},
    "paired": {
        "kernel.pair": 2,
        "fixup.sigma_global": 0,
        "prefix.pages": 1,
        "prefix.ring": True,
        "ring.page_k": (64,),
        "kernel.depth": 2,
        "kernel.widths": (8, 24, 64),
    },
    "prefetch": {"prefix.pages": 1},
    "drop": {
        **RECEIVER,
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
    if valid == 500 and routing == "missing":
        engine.set_runtime_schedule(
            len(x),
            {
                "expert_order": "count_desc",
                "order": "merged",
                "partition": {"rule": "cost" if name != "prefetch" else "equal_pages"},
            },
        )
        plan = engine.dump_plan(
            len(x), dict(hidden=x, valid_tokens=count, topk_ids=ids, topk_weights=weights)
        )
        check(plan)
        if name == "prefetch":
            assert torch.equal(first.view(torch.uint8), plan["output"].view(torch.uint8))
        else:
            check_experts(plan["output"], x, ids, weights, block, valid)
        engine.set_runtime_schedule(
            len(x), {"expert_order": "id", "order": "phase", "partition": {"rule": "equal_pages"}}
        )
    if valid == 1 and routing == "all-same" and name != "prefetch":
        records = engine.read_trace()
        codes = engine.artifact.manifest["kernels"][0]["opcodes"]
        code = next(o["id"] for o in codes if o["name"] == ("drop" if name == "paired" else name))
        assert (records["kind"] == code).any()


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("skew", [False, True])
def test_forced_internal(build_engine, device, case, skew):
    engine, block = build_engine(
        "synthetic", skew, buckets=(17,), overrides=CASES[case], debug=True
    )
    x, count = inputs(block, 7, device, skew)
    first = engine.forward(0, x, count)
    check_internal(first, x, block, 7)
    if not skew:
        plan = engine.dump_plan(len(x), dict(hidden=x, valid_tokens=count))
        check(plan)
        assert torch.equal(first[0].view(torch.uint8), plan["output"].view(torch.uint8))
    for a, b in zip(first, engine.forward(0, x, count), strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("placement", ["packed", "lpt", "explicit"])
def test_static_workers(device, placement):
    spec = replace(SPECS["synthetic"], buckets=(17,))
    block = jq.JqMoEBlock.random(spec, device, seed=38)
    static = {"placement": placement, "workers": 2}
    if placement == "explicit":
        template = jq.compile(spec, device=device.index, policy_overrides=CASES["paired"])
        owners = template.schedule["buckets"]["17"]["derived"]["static_owners"]
        static["explicit"] = [i % 2 for i in range(len(owners))]
    schedule = {
        "all": {
            "compile": {
                "static": static,
                "prefix": {"assignment": list(reversed(range(spec.num_experts)))},
            }
        }
    }
    artifact = jq.compile(
        spec, device=device.index, policy_overrides=CASES["paired"], schedule=schedule, debug=True
    )
    engine = jq.Engine(artifact, device=device.index)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    x, valid = inputs(block, 17, device, False)
    check_internal(engine.forward(0, x, valid), x, block, 17)
    plan = engine.dump_plan(17, dict(hidden=x, valid_tokens=valid))
    check(plan)
    for rank, cta in enumerate(plan["ctas"]):
        for queue in cta["commands"]:
            for cmd in queue:
                if cmd["flags"] & 4:
                    assert rank == spec.num_experts - 1 - cmd["expert"]


def test_claims(device):
    spec = replace(routed(SPECS["qwen3"], "external"), buckets=(64,))
    block = jq.JqMoEBlock.random(spec, device, seed=38)
    x, valid = inputs(block, 57, device)
    k = spec.routing.top_k
    ids = make_ids("uniform", 64, spec.num_experts, k, 7).to(device)
    weights = torch.full_like(ids, 1 / k, dtype=torch.float32)
    artifact = jq.compile(
        spec,
        device=device.index,
        debug=True,
        schedule={"all": {"compile": {"claims": {"enabled": True}}}},
    )
    engine = jq.Engine(artifact, device=device.index)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    args = (0, x, ids, weights, valid)
    reference = engine.forward_routed(*args)
    check_experts(reference, x, ids, weights, block, 57)
    for order in ("phase", "merged"):
        for rule in ("equal_pages", "cost"):
            for ahead in (0, 1):
                engine.set_runtime_schedule(
                    64,
                    {
                        "order": order,
                        "partition": {"rule": rule},
                        "claims": {"phi": {"w13": 0.25, "w2": 0.5}, "lookahead": ahead},
                    },
                )
                out = engine.forward_routed(*args)
                assert torch.equal(reference.view(torch.uint8), out.view(torch.uint8))
                plan = engine.dump_plan(
                    64, dict(hidden=x, valid_tokens=valid, topk_ids=ids, topk_weights=weights)
                )
                assert torch.equal(reference.view(torch.uint8), plan["output"].view(torch.uint8))
                assert plan["pool"]
                check(plan)


def test_tail_width(device):
    spec = replace(routed(SPECS["qwen3"], "external"), buckets=(64,))
    block = jq.JqMoEBlock.random(spec, device, seed=38)
    x, valid = inputs(block, 47, device)
    k = spec.routing.top_k
    ids = torch.arange(k, dtype=torch.int32, device=device).repeat(64, 1)
    weights = torch.full_like(ids, 1 / k, dtype=torch.float32)

    artifact = jq.compile(
        spec,
        device=device.index,
        schedule={"all": {"compile": {"kernel": {"widths": [8, 24, 40]}}}},
        policy_overrides={"trace.records_per_warp": 16384},
        trace=True,
    )
    engine = jq.Engine(artifact, device=device.index)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        engine.forward_routed(0, x, ids, weights, valid)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = engine.forward_routed(0, x, ids, weights, valid)

        def replay(rule):
            engine.set_runtime_schedule(
                64,
                {
                    "blocks": rule,
                    "cache": {
                        "w13": {"weight": "normal", "act": "last"},
                        "w2": {"weight": "last", "act": "first"},
                    },
                },
            )
            assert engine.runtime_schedule(64)["blocks"] == rule
            graph.replay()
            rows = engine.read_trace()
            step = next(
                o["id"] for o in artifact.manifest["kernels"][0]["opcodes"] if o["action"] == "step"
            )
            assert set(rows["variant"][rows["kind"] == step]) == (
                {5} if rule == "uniform" else {1, 5}
            )
            plan = engine.dump_plan(
                len(x), dict(hidden=x, valid_tokens=valid, topk_ids=ids, topk_weights=weights)
            )
            check(plan)
            assert {
                cmd["variant"]
                for cta in plan["ctas"]
                for queue in cta["commands"]
                for cmd in queue
                if cmd["opcode"] == step
            } == ({5} if rule == "uniform" else {1, 5})
            lines = {item["id"]: item["finish"] for item in plan["kernel"]["lines"]}
            for cta in plan["ctas"]:
                for operand in ("weight_fills", "act_fills"):
                    for wg, queue in enumerate(cta[operand]):
                        for fill in queue[:-1]:
                            c = cta["commands"][wg][fill["command"]]
                            up = lines[c["line"]] == "swiglu"
                            expected = (
                                (0 if up else 2) if operand == "weight_fills" else (2 if up else 1)
                            )
                            assert fill["policy"] == expected
            return out.clone()

        reference = replay("uniform")
        assert torch.equal(reference.view(torch.uint8), replay("fit").view(torch.uint8))
        config = artifact.schedule["buckets"]["64"]["derived"]
        n = len(config["static_load"])
        engine.set_runtime_schedule(
            64,
            {
                "order": "merged",
                "partition": {
                    "rule": "cost",
                    "costs": [1, 2, 3, 4, 5] + [2, 3, 1] * 6,
                    "static_load": [0] + [1000000] * (n - 1),
                },
            },
        )
        graph.replay()
        assert torch.equal(reference.view(torch.uint8), out.view(torch.uint8))
        records = engine.read_trace()
        step = next(
            o["id"] for o in artifact.manifest["kernels"][0]["opcodes"] if o["action"] == "step"
        )
        assert len(set(records["sm"][records["kind"] == step])) == 1
        plan = engine.dump_plan(
            64, dict(hidden=x, valid_tokens=valid, topk_ids=ids, topk_weights=weights)
        )
        check(plan)
        assert all(b[1] == b[-1] > 0 for b in plan["ctas"][0]["boundaries"])
        report = compare(records, artifact.manifest, artifact.schedule)
        assert report["summary"]["commands"]["count"] > 0
        assert all(row["predicted_ns"] > 0 for row in report["commands"])
        assert [row["finish"] for row in sorted(report["bounds"], key=lambda r: r["worker"])] == (
            plan["ctas"][0]["prediction"][0]["finish"]
        )
