"""Exercise the actual worker kernel with both sources of routing decisions."""

import json

import jacquard as jq
import pytest
import torch
from conftest import SPECS
from jacquard.runtime import weights_from_block
from jacquard.tools.plancheck import FIELDS, check
from jqbench.engines import routed
from jqbench.routing import make_ids
from test_moe_layer import check_experts, check_internal, inputs

LENGTHS = (1, 2, 3, 4, 8, 16, 24, 32, 64, 128, 200, 256, 512, 700, 1024)
ROUTES = ("natural", "uniform", "zipf:1.2", "hot:8", "all-same")


@pytest.fixture(scope="module")
def configurations(device):
    spec = SPECS["qwen3"]
    block = jq.JqMoEBlock.random(spec, device, seed=13)
    all_engines = []
    for controllers in (0, 1):
        engines = {}
        for mode in ("internal", "external"):
            artifact = jq.compile(
                routed(spec, mode),
                device=device.index,
                schedule={"compile": {"dispatch": "queue", "controllers": controllers}},
            )
            if controllers:
                for kernel in artifact.manifest["kernels"]:
                    usage = kernel["resources"]
                    assert (
                        usage["stack_bytes"]
                        == usage["spill_store_bytes"]
                        == usage["spill_load_bytes"]
                        == 0
                    ), (mode, usage)
            engine = jq.Engine(artifact, device.index)
            engine.set_layer(0, weights_from_block(block, artifact.manifest))
            engines[mode] = engine
        all_engines.append((engines, block))
    return all_engines


@pytest.fixture(scope="module", params=[0, 1])
def matrix(configurations, request):
    return configurations[request.param]


def prepare(matrix, device, b, dist):
    engines, block = matrix
    x, valid = inputs(block, b, device)
    args = dict(hidden=x, valid_tokens=valid)
    if dist == "natural":
        engine = engines["internal"]
        result = engine.forward(0, x, valid)
        check_internal(result, x, block, b)
        expected = result[0]

        def call():
            return engine.forward(0, x, valid)[0]
    else:
        engine = engines["external"]
        k = block.spec.routing.top_k
        ids = (
            torch.arange(k, dtype=torch.int32).repeat(b, 1)
            if dist == "all-same"
            else make_ids(dist, b, block.spec.num_experts, k, 7)
        ).to(device)
        weights = torch.full_like(ids, 1 / k, dtype=torch.float32)
        args.update(topk_ids=ids, topk_weights=weights)

        def call():
            return engine.forward_routed(0, x, ids, weights, valid)

        expected = call()
        check_experts(expected, x, ids, weights, block, b)
    return engine, args, call, expected


@pytest.mark.parametrize("b", LENGTHS)
@pytest.mark.parametrize("dist", ROUTES)
def test_plan_matrix(matrix, device, b, dist, compare_controllers):
    engine, args, call, expected = prepare(matrix, device, b, dist)
    plan = engine.dump_plan(b, args)
    check(plan)

    def verify(output):
        assert torch.equal(output.view(torch.uint8), expected.view(torch.uint8))

    verify(plan["output"])
    compare_controllers("W1", dist, b, engine, expected)
    for _ in range(19):
        verify(call())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    for _ in range(20):
        graph.replay()
        verify(output)


@pytest.mark.parametrize("dist", ROUTES)
@pytest.mark.parametrize("b", [8, 64])
def test_activation_invariance(matrix, device, dist, b):
    engine, args, call, _ = prepare(matrix, device, b, dist)
    original = engine.runtime_schedule()
    end = engine.artifact.schedule["limits"]["max_tokens"]
    # Keep N and row boundaries identical, including on forced resident tiles.
    fixed = {
        "tables": {
            "strategy": [
                {
                    "end": end,
                    "width": 8,
                    "S": 1,
                    "kind": "stream",
                    "resident_width": 8,
                    "outer_width": 8,
                }
            ],
            "sigma": 1 << 16,
        }
    }
    expected = None
    try:
        engine.set_runtime_schedule(fixed)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = call()
        for code, strategy in enumerate(("stream", "outer", "resident", "packed")):
            table = fixed["tables"]["strategy"]
            if strategy == "resident":
                entry = dict(table[0], end=8, kind=strategy)
                engine.set_runtime_schedule(
                    {"ablation": {"strategy": "auto"}, "tables": {"strategy": [entry, *table]}}
                )
            else:
                engine.set_runtime_schedule(
                    {"ablation": {"strategy": strategy}, "tables": {"strategy": table}}
                )
            graph.replay()
            plan = engine.dump_plan(b, args)
            check(plan)
            for lease in plan["leases"]:
                if not lease["projection"]:
                    multi = lease["blocks"] > 1 and strategy == "resident"
                    assert lease["strategy"] == (0 if multi else code)
            if expected is None:
                expected = output.clone()
            assert torch.equal(output.view(torch.uint8), expected.view(torch.uint8))
            assert torch.equal(plan["output"].view(torch.uint8), expected.view(torch.uint8))
    finally:
        engine.set_runtime_schedule(original)


def test_mode_transitions(matrix, device, tmp_path):
    engines, block = matrix
    config = {
        "kernel": {"warpgroups": 3},
        "dispatch": "queue",
        "controllers": engines["external"].artifact.schedule["compile"]["controllers"],
    }
    # A controlled calibration fixture makes delegation profitable only for
    # the two-state row. Never write an invented benefit to the device table.
    from jacquard.driver import package_dir

    key = engines["external"].artifact.schedule["device"]
    costs = json.loads((package_dir() / "data/calibration" / (key + ".json")).read_text())
    services = costs["groups"]["fragment"]
    for cell in services:
        _, _, _, width, states, token, pair, source, delegate, _ = map(int, cell.split("_"))
        if width == 8 and not (token or pair) and source == 0 and delegate != (states == 2):
            services[cell] *= 2
    fixture = tmp_path / "calibration.json"
    fixture.write_text(json.dumps(costs))
    artifact = jq.compile(
        routed(block.spec, "external"),
        device=device.index,
        schedule={"compile": config},
        calibration=str(fixture),
    )
    dual = jq.Engine(artifact, device.index)
    dual.set_layer(0, weights_from_block(block, artifact.manifest))
    matrix = ({"external": dual}, block)
    engine, args, call, expected = prepare(matrix, device, 128, "zipf:1.2")
    base = engine.runtime_schedule()
    # Exercise both register classes even if calibration favors one strategy.
    end = engine.artifact.schedule["limits"]["max_tokens"]
    table = [
        dict(end=limit, width=8, kind=kind, S=states, resident_width=8, outer_width=8)
        for limit, kind, states in [(1, "stream", 1), (end, "outer", 2)]
    ]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    try:
        # A single worker sees the complete mix. Keep all cuts on row edges.
        engine.set_runtime_schedule({"tables": {"strategy": table, "sigma": 65536}})
        expected = call().clone()
        loads = [0, 0] + [2147483647] * (len(base["tables"]["static_load"]) - 2)
        engine.set_runtime_schedule(
            {
                "tables": {"static_load": loads},
                "mode_hysteresis": 0,
                "ablation": {"migrate": False},
            }
        )
        for force in ("compute", "stream", "auto"):
            engine.set_runtime_schedule({"ablation": {"mode": force}})
            graph.replay()
            assert torch.equal(output.view(torch.uint8), expected.view(torch.uint8))
            plan = engine.dump_plan(len(args["hidden"]), args)
            check(plan)
            changes = [r for r in plan["leases"] if r["switch_ns"]]
            if force == "auto":
                assert changes
                assert {r["mode"] for r in plan["leases"]} == {0, 1}
                assert all(r["issue_ns"] <= r["switch_ns"] <= r["start_ns"] for r in changes)
            else:
                assert not changes
                assert all(r["mode"] == int(force == "stream") for r in plan["leases"])
            assert torch.equal(plan["output"].view(torch.uint8), expected.view(torch.uint8))
    finally:
        engine.set_runtime_schedule(base)


@pytest.mark.parametrize("dist", ROUTES)
def test_migration(configurations, device, dist):
    b = 64
    (_, _, _, expected), (engine, args, call, default) = (
        prepare(m, device, b, dist) for m in configurations
    )
    assert torch.equal(expected.view(torch.uint8), default.view(torch.uint8))
    base = engine.runtime_schedule()
    workers = len(base["tables"]["static_load"]) // 2 - 1
    try:
        # Leave a single donor at the highest key. Make every other
        # worker a candidate to accept its suffix.
        change = {
            "tables": {"static_load": [2147483647] * (2 * (workers - 1)) + [0] * 4},
            "control": {
                "hysteresis": [{"end": engine.artifact.schedule["limits"]["max_tokens"], "ns": 0}],
                "horizon": 0,
                "move_limit": workers,
                "pool_threshold": 1000000,
            },
            "phi": 4096,
        }
        engine.set_runtime_schedule(change)
        for migrate in (False, True):
            engine.set_runtime_schedule({"ablation": {"migrate": migrate}})
            plan = engine.dump_plan(b, args)
            check(plan)
            kinds = {r["transfer_kind"] for r in plan["migrations"]}
            assert kinds == ({1, 2} if migrate else {2})
            if migrate and dist == "all-same":
                event = next(r for r in plan["migrations"] if r["transfer_kind"] == 1)
                original = event.copy()
                event["source"] = event["destination"]
                with pytest.raises(ValueError, match="transfer endpoints"):
                    check(plan)
                event.update(original)
                event["receive_ns"] = event["transfer_ns"] - 1
                with pytest.raises(ValueError, match="receipt before transfer"):
                    check(plan)
                event.update(original)
            assert torch.equal(plan["output"].view(torch.uint8), expected.view(torch.uint8))
            assert torch.equal(call().view(torch.uint8), expected.view(torch.uint8))
    finally:
        engine.set_runtime_schedule(base)


def test_stress(device):
    spec = routed(SPECS["qwen3"], "external")
    block = jq.JqMoEBlock.random(spec, device, seed=13)
    artifact = jq.compile(
        spec,
        device=device.index,
        debug=True,
        schedule={"compile": {"dispatch": "queue", "controllers": 1, "fragments": {"capacity": 1}}},
    )
    for mode in artifact.schedule["compile"]["modes"]:
        assert mode["slots"] == mode["reserved_slots"] + 1
    engine = jq.Engine(artifact, device.index)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    b = 1024
    for dist in ("hot:8", "all-same"):
        engine.set_runtime_schedule(artifact.schedule["runtime"])
        _, args, _, expected = prepare(({"external": engine}, block), device, b, dist)
        engine.set_runtime_schedule(
            {
                "debug": {"delay_ns": 257, "timeout_ms": 4000},
                "tables": {"feed": ["delegate"] * len(engine.runtime_schedule()["tables"]["feed"])},
                "phi": 256,
                "control": {"horizon": 0, "move_limit": 128, "hysteresis": [{"end": b, "ns": 0}]},
            }
        )
        plan = engine.dump_plan(b, args)
        check(plan)
        assert torch.equal(plan["output"].view(torch.uint8), expected.view(torch.uint8))
        stress_invocations(engine, artifact.manifest, args, expected, len(plan["leases"]), device)
        final = engine.dump_plan(b, args)
        check(final)
        if dist == "hot:8":
            assert plan["generation"] == (1 << 32) - 2
            assert final["generation"] == 2000


def stress_invocations(engine, manifest, args, expected, leases, device):
    # The complete checker above fixes the expected geometry. Check the
    # count, lease IDs and single issue directly on every subsequent log.
    header = manifest["plan_header_words"]
    words = manifest["lease_words"]
    ids = torch.arange(leases, dtype=torch.int64, device=device)

    def launch():
        return jq._C.dump_plan(
            engine._handle,
            0,
            args["hidden"],
            args["valid_tokens"],
            args["topk_ids"],
            args["topk_weights"],
        )[:2]

    def verify(snapshot, output):
        log = snapshot.view(torch.int64)
        assert log[0].item() == leases
        ledger = log[header : header + leases * words].view(leases, words)
        assert torch.equal(ledger[:, FIELDS.index("id")], ids)
        assert (ledger[:, FIELDS.index("issues")] == 1).all()
        assert (ledger[:, FIELDS.index("end_ns")] > 0).all()
        assert torch.equal(output.view(torch.uint8), expected.view(torch.uint8))

    try:
        for _ in range(1000):
            verify(*launch())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = launch()
        for _ in range(1000):
            graph.replay()
            verify(*captured)
    except RuntimeError:
        engine.synchronize()
        raise


def test_width_only(matrix, device):
    engine, args, call, _ = prepare(matrix, device, 64, "all-same")
    base = engine.runtime_schedule()
    end = engine.artifact.schedule["limits"]["max_tokens"]
    previous = None
    try:
        for n in (8, 16, 32):
            entry = dict(end=end, width=n, S=1, kind="stream", resident_width=8, outer_width=8)
            engine.set_runtime_schedule({"tables": {"strategy": [entry], "sigma": 65536}})
            out = call()
            plan = engine.dump_plan(64, args)
            check(plan)
            assert all(
                lease["width"] == n and lease["first_parts"] == lease["last_parts"] == 1
                for lease in plan["leases"]
            )
            if previous is not None:
                assert torch.equal(previous.view(torch.uint8), out.view(torch.uint8))
            previous = out.clone()
    finally:
        engine.set_runtime_schedule(base)


def test_publication_witness(configurations, device):
    engine, args, _, _ = prepare(configurations[0], device, 1, "uniform")
    plan = engine.dump_plan(1, args)
    check(plan)
    mark = next(iter(plan["publications"].values()))
    winner = plan["leases"][mark["lease"]]
    for change, reason in [
        (dict(publish_ns=0), "lease publication maximum"),
        (dict(strategy=99), "unknown strategy"),
        (
            dict(
                selection_ns=mark["mark_ns"] + 1,
                issue_ns=mark["mark_ns"] + 2,
                start_ns=mark["mark_ns"] + 3,
                end_ns=mark["mark_ns"] + 5,
                publish_ns=mark["mark_ns"] + 4,
            ),
            "precedes contributor",
        ),
    ]:
        original = winner.copy()
        winner.update(change)
        with pytest.raises(ValueError, match=reason):
            check(plan)
        winner.update(original)
    mark["epoch"] ^= 1
    with pytest.raises(ValueError, match="stale publication epoch"):
        check(plan)
