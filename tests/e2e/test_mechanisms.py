import jacquard as jq
import pytest
import torch
from conftest import SPECS
from jacquard.tools.plancheck import check
from test_moe_layer import check_experts, check_internal, inputs


def test_static_leases(build_engine, device):
    engine, block = build_engine("shared_ext")
    x, valid = inputs(block, 97, device)
    k = block.spec.routing.top_k
    ids = torch.arange(k, dtype=torch.int32, device=device).repeat(len(x), 1)
    ids[1::2] = -1
    weights = torch.full_like(ids, 1 / k, dtype=torch.float32)
    plan = engine.dump_plan(
        len(x), dict(hidden=x, valid_tokens=valid, topk_ids=ids, topk_weights=weights)
    )
    check(plan)
    check_experts(plan["output"], x, ids, weights, block, len(x))
    assert plan["leases"][0]["expert"] == block.spec.num_experts
    times = torch.empty(
        (torch.cuda.get_device_properties(device).multi_processor_count, 9),
        device=device,
        dtype=torch.int64,
    )
    actual = engine.observe(0, x, valid, times, ids, weights)[0]
    assert torch.equal(actual, plan["output"])
    static = [
        r["owner"]
        for r in plan["leases"]
        if not r["projection"] and r["expert"] == block.spec.num_experts
    ]
    opened = times[static]
    assert (opened[:, 5] >= opened[:, 1]).all()
    assert (opened[:, 5] <= opened[:, 2]).all()
    assert (opened[:, 5] <= opened[:, 6]).all()
    original = engine.runtime_schedule()
    try:
        for depth in (0, 1):
            engine.set_runtime_schedule({"pool": {"preissue": {"depth": depth, "fragments": 1}}})
            observed = engine.observe(0, x, valid, times, ids, weights)[0]
            assert torch.equal(observed, actual)
            if depth == 0:
                assert (times[static, 5] >= times[static, 6]).all()
    finally:
        engine.set_runtime_schedule(original)


def test_live_table(build_engine, device):
    engine, block = build_engine("synthetic", schedule={"compile": {"kernel": {"warpgroups": 3}}})
    x, valid = inputs(block, 41, device)
    ref = engine.forward(0, x, valid)
    check_internal(ref, x, block, len(x))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = engine.forward(0, x, valid)
    base = engine.runtime_schedule()
    mask = [208] * 4 + [32] * 8
    updated = jq.schedule.override(
        base,
        {
            "worker.spin": 0,
            "worker.poll": base["worker"]["poll"] + 1,
            "prefetch.w2_pages": 0,
            "fragments.scan_limit": 1,
            "ablation.capability_masks": mask,
            "control.alpha": 16384,
            "control.initial_rate": 32768,
            "control.spin": base["control"]["spin"] + 1,
            "control.min_time": 2,
            "mode_lookahead": 2,
            "tables.reconf": base["tables"]["reconf"] + 1,
        },
    )
    try:
        engine.set_runtime_schedule(updated)
        assert engine.runtime_schedule() == updated
        with pytest.raises(jq.CompileError, match="capability_masks"):
            engine.set_runtime_schedule({"ablation": {"capability_masks": [0] * len(mask)}})
        assert engine.runtime_schedule() == updated
        graph.replay()
        for a, b in zip(ref, result, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        plan = engine.dump_plan(len(x), dict(hidden=x, valid_tokens=valid))
        check(plan)
        assert torch.equal(plan["output"], ref[0])
        # Change the assignment without moving the graph's runtime table.
        workers = len(base["tables"]["static_load"])
        engine.set_runtime_schedule(
            {
                "tables": {"static_load": [0, 0] + [2147483647] * (workers - 2)},
                "ablation": {"migrate": False},
            }
        )
        graph.replay()
        assert torch.equal(result[0], ref[0])
        plan = engine.dump_plan(len(x), dict(hidden=x, valid_tokens=valid))
        check(plan)
        assert {lease["executor"] for lease in plan["leases"]} == {0}
    finally:
        engine.set_runtime_schedule(base)


@pytest.mark.parametrize("field", ["issues", "begin", "first_parts", "start_ns"])
def test_reject_corrupt_log(build_engine, device, field):
    engine, block = build_engine("synthetic")
    x, valid = inputs(block, 7, device)
    plan = engine.dump_plan(len(x), dict(hidden=x, valid_tokens=valid))
    plan["leases"][-1][field] += 1 if field != "start_ns" else 1 << 60
    with pytest.raises(ValueError, match="plancheck"):
        check(plan)


def test_item_trace(build_engine, device, tmp_path):
    from jacquard.tools.trace import to_chrome
    from jqbench.trace import summarize

    engine, block = build_engine(
        "synthetic",
        trace=True,
        overrides={"capabilities.trace_records": 1024},
        schedule={"compile": {"kernel": {"warpgroups": 3}}},
    )
    modes = engine.artifact.schedule["compile"]["modes"]
    assert set(modes[0]["executors"]) == {"mma"}
    assert set(modes[1]["executors"]) == {"mma", "warp"}
    # Force pickup even on a device where self-supply is cheaper.
    count = len(engine.runtime_schedule()["tables"]["feed"])
    engine.set_runtime_schedule(
        {"ablation": {"mode": "compute"}, "tables": {"feed": ["delegate"] * count}}
    )
    x, valid = inputs(block, 17, device)
    plan = engine.dump_plan(len(x), dict(hidden=x, valid_tokens=valid))
    check(plan)
    records = engine.read_trace()
    manifest = engine.artifact.manifest
    summary = summarize(records, manifest)
    assert 0 <= summary["tail_fraction"] <= 1
    chains = records[records["kind"] == 5]
    assert set(chains["phase"]) == {0, 1}
    for kind in [4, 5, 6, 7]:
        selected = records[records["kind"] == kind]
        assert len(selected) and (selected["executors"] == (4 if kind == 5 else 1)).all()
    feeds = records[records["kind"] == 4]
    assert len(feeds) == int(chains["delegated"].sum()) > 0
    assert (feeds["feed_pickup_ns"] > 0).all()
    assert (chains["page_wait"] >= chains["first_wait"]).all()
    for p, name in enumerate(("w13", "w2")):
        assert sum(row["phases"][name]["pages"] for row in summary["by_sm"]) == int(
            chains["pages"][chains["phase"] == p].sum()
        )
    assert {
        "entry",
        "x_ready",
        "logits_done",
        "counts_visible",
        "bootstrap_done",
        "chain",
        "combine",
        "exit",
    } <= summary["first_ns"].keys()
    assert {int(i) for i in records["lease"][records["kind"] == 5]} == set(
        range(len(plan["leases"]))
    )
    to_chrome(records, manifest, tmp_path / "items.json")
    engine.set_runtime_schedule({"ablation": {"borrow": False}})
    solo = engine.dump_plan(len(x), dict(hidden=x, valid_tokens=valid))
    check(solo)
    assert torch.equal(solo["output"], plan["output"])
    records = engine.read_trace()
    # A short task can be owned by any member of its claim group.
    # Without loans, every combine must have a collective election.
    stages = [records[records["kind"] == kind] for kind in (18, 6, 19)]
    assert len(stages[0]) == len(stages[1]) == len(stages[2]) > 0
    claim, done, joined = stages
    for name in ("sm", "warp", "lease", "block", "row"):
        assert (claim[name] == done[name]).all() and (done[name] == joined[name]).all()
    assert (claim["executors"] == 4).all() and (claim["variant"] & (1 << 6)).all()
    assert (claim["t_end"] <= done["t_end"]).all()
    assert (done["t_end"] <= joined["t_begin"]).all()


@pytest.mark.parametrize("preissue", [0, 1])
def test_supply_invariance(build_engine, device, preissue):
    engine, block = build_engine("synthetic", schedule={"compile": {"fragments": {"capacity": 1}}})
    x, valid = inputs(block, 75, device)
    base = engine.runtime_schedule()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = engine.forward(0, x, valid)[0]
    expected = engine.forward(0, x, valid)[0].clone()
    variants = len(base["tables"]["feed"])
    try:
        for supply in [
            ["self"] * variants,
            ["delegate"] * variants,
            ["self" if v % 2 else "delegate" for v in range(variants)],
        ]:
            engine.set_runtime_schedule(
                {"tables": {"feed": supply}, "pool": {"preissue": {"depth": preissue}}}
            )
            for _ in range(20):
                graph.replay()
                assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
            plan = engine.dump_plan(len(x), dict(hidden=x, valid_tokens=valid))
            check(plan)
            assert torch.equal(plan["output"].view(torch.uint8), expected.view(torch.uint8))
    finally:
        engine.set_runtime_schedule(base)


def test_force_resident(build_engine, device):
    # Every possible expert count in this entry fits a single token block.
    engine, block = build_engine(
        "synthetic",
        buckets=(8,),
        schedule={"compile": {"variants": [dict(family="row", N=8, S=s) for s in (1, 2)]}},
    )
    x, valid = inputs(block, 8, device)
    original = engine.runtime_schedule()
    try:
        engine.set_runtime_schedule({"ablation": {"strategy": "resident"}})
        plan = engine.dump_plan(len(x), dict(hidden=x, valid_tokens=valid))
        check(plan)
        assert {r["strategy"] for r in plan["leases"] if r["projection"] == 0} == {2}
        result = engine.forward(0, x, valid)
        assert torch.equal(result[0], plan["output"])
        check_internal(result, x, block, 8)
    finally:
        engine.set_runtime_schedule(original)


def test_service_transaction(build_engine, device):
    engine, block = build_engine(
        "qwen3",
        schedule={
            "compile": {"pool": {"window": 3, "page_k": [64, 64]}, "kernel": {"warpgroups": 2}}
        },
    )
    x, valid = inputs(block, 3, device)
    initial = engine.runtime_schedule()
    table = engine._table
    before = table.clone()
    graph = torch.cuda.CUDAGraph()
    expected = engine.forward(0, x, valid)
    with torch.cuda.graph(graph):
        output = engine.forward(0, x, valid)
    # In the pinned SM90 calibration the middle of this window has no grid.
    with pytest.raises(jq.CompileError, match="missing fragment service 64_3_2_"):
        engine.set_runtime_schedule({"pool": {"preissue": {"depth": 2}}})
    stale = initial["tables"]["page_cost"].copy()
    stale[0] += 1
    with pytest.raises(jq.CompileError, match="page_cost: stale derived prices"):
        engine.set_runtime_schedule({"tables": {"page_cost": stale}})
    assert engine.runtime_schedule() == initial
    assert torch.equal(before, engine._table)
    graph.replay()
    assert torch.equal(expected[0], output[0])
    other = 3 if initial["pool"]["preissue"]["depth"] != 3 else 1
    reprice = {"pool": {"preissue": {"depth": other}}}
    limit = engine.artifact.schedule["limits"]["max_tokens"]
    controls = {
        "tables": {"lease_target": [{"end": limit, "cost": 1}]},
        "lease": {"min_per_worker": 7},
        "control": {"pool_threshold": 99, "hysteresis": [{"end": limit, "ns": 98}]},
        "prefetch": {"w2_pages": 0},
    }
    # Explicitly repeat all five values while changing the price grid.
    engine.set_runtime_schedule(controls)
    engine.set_runtime_schedule(controls | reprice)
    resolved = engine.runtime_schedule()
    for section, fields in controls.items():
        for key, value in fields.items():
            assert resolved[section][key] == value, (section, key)
    words = engine._table.view(torch.int32).tolist()
    cfg = engine.artifact.schedule
    workers = cfg["limits"]["workers"] - cfg["compile"]["controllers"]
    start = 12 + len(initial["ablation"]["capability_masks"]) + 2 * workers
    assert words[start : start + limit + 1] == [1] * (limit + 1)
    assert (words[6], words[8], words[-limit - 5]) == (7, 0, 99)
    assert words[-limit - 1 :] == [98] * (limit + 1)
    full = jq.compile(
        SPECS["qwen3"],
        device=device.index,
        schedule={"compile": engine.artifact.schedule["compile"], "runtime": controls | reprice},
    )
    assert full.schedule["runtime"] == resolved
    assert (full.dir / "runtime.bin").read_bytes() == engine._table.cpu().numpy().tobytes()
    graph.replay()
    check_internal(output, x, block, len(x))
    # A value equal to the old price is still a declaration on a new grid.
    saved = engine._table.clone()
    with pytest.raises(jq.CompileError, match="up_source_cost: stale derived prices"):
        engine.set_runtime_schedule(
            {
                "pool": initial["pool"],
                "tables": {"up_source_cost": resolved["tables"]["up_source_cost"]},
            }
        )
    assert engine.runtime_schedule() == resolved and torch.equal(saved, engine._table)
    graph.replay()
    check_internal(output, x, block, len(x))
    # Omission on a service change requests new defaults, including the target.
    engine.set_runtime_schedule({"pool": initial["pool"]})
    assert engine.runtime_schedule() == initial
    assert torch.equal(before, engine._table)
    engine.set_runtime_schedule(reprice)
    assert engine._table.data_ptr() == table.data_ptr()
    assert (
        engine.runtime_schedule()["tables"]["up_source_cost"] != initial["tables"]["up_source_cost"]
    )
    graph.replay()
    check_internal(output, x, block, len(x))
    engine.set_runtime_schedule(initial)
    assert torch.equal(before, engine._table)
