"""Connect an actual source slot to layer-zero plan data at the pinned baseline."""

import hashlib
import json
import sys
from pathlib import Path

import jacquard as jq
import torch
from checks import assert_close_to_reference, assert_routing_valid
from compare.workloads import SPECS
from jacquard import driver, reference
from jacquard.tools.plancheck import check
from jqbench import env
from jqbench.engines import routed


def digest(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def record(w, mode):
    spec = jq.MoESpec.from_json(SPECS[w])
    source = routed(spec, mode)
    dest = output / w / mode / "L0/prod"
    art = jq.compile(source, out_dir=str(dest))
    # Reproduce all ten intermediate modules from the same inputs.
    pkg = driver.package_dir()
    costs = (
        pkg
        / "data/calibration"
        / (driver.calibration_key(json.loads((dest / "device.json").read_text())) + ".json")
    )
    ir = dest / "rebuild"
    ir.mkdir()
    driver._run(
        list(
            map(
                str,
                [
                    pkg / "bin/jq-compile",
                    dest / "input.mlir",
                    "--target",
                    pkg / "targets/sm90a.yaml",
                    "--device",
                    dest / "device.json",
                    "--policy",
                    dest / "policy.yaml",
                    "--ops",
                    pkg / "data/ops.json",
                    "--probes",
                    dest / "probes.json",
                    "--calibration",
                    costs,
                    "--out-dir",
                    ir,
                    "--dump-ir",
                ],
            )
        )
    )
    snapshots = sorted((ir / "ir").glob("*.mlir"))
    assert len(snapshots) == 10
    for name in ("schedule.json", "kernel.cu", "runtime.bin"):
        assert (dest / name).read_bytes() == (ir / name).read_bytes()
    block = jq.JqMoEBlock.random(spec, torch.device("cuda:0"), seed=919)
    weights = block.state_dict()
    engine = jq.Engine(art)
    engine.set_layer(0, {v["name"]: weights[v["param"]] for v in art.manifest["weights"]})
    x = torch.randn(
        (1, spec.hidden),
        dtype=torch.bfloat16,
        device="cuda",
        generator=torch.Generator("cuda").manual_seed(920),
    )
    valid = torch.ones((), device="cuda", dtype=torch.int32)
    args = dict(hidden=x, valid_tokens=valid)
    if mode == "internal":
        y, ids, probs = engine.forward(0, x, valid)
        assert_routing_valid(ids, probs, x, weights["jq_w_router"], block.spec, 1)
    else:
        ids = torch.arange(spec.routing.top_k, device="cuda", dtype=torch.int32).unsqueeze(0)
        probs = (ids + 1).float()
        probs /= probs.sum()
        args.update(topk_ids=ids, topk_weights=probs)
        y = engine.forward_routed(0, x, ids, probs, valid)
    ref = reference.moe_experts(
        x,
        ids,
        probs,
        weights["jq_w13"],
        weights["jq_w2"],
        weights.get("jq_ws13"),
        weights.get("jq_ws2"),
    )
    assert_close_to_reference(y, ref, spec.dtype)
    plan = engine.dump_plan(1, args)
    check(plan)
    assert torch.equal(plan["output"], y)
    expert = int(ids[0, 0])
    leases = [item for item in plan["leases"] if item["expert"] == expert and item["begin"] == 0]
    assert all(item["count"] == 1 for item in leases)
    files = [
        *snapshots,
        *(
            dest / n
            for n in (
                "schedule.json",
                "runtime.bin",
                "kernel.cu",
                "kernel.cubin",
                "manifest.json",
                "input.mlir",
                "probes.json",
                "device.json",
                "policy.yaml",
            )
        ),
        costs,
    ]
    return dict(
        w=w,
        mode=mode,
        artifacts={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        inputs={k: digest(v) for k, v in dict(weights, x=x, valid=valid.reshape(1)).items()},
        output=digest(y),
        y0=float(y[0, 0]),
        reference0=float(ref[0, 0]),
        error=float((y.float() - ref.float()).abs().max()),
        ids=ids.tolist(),
        weights=probs.tolist(),
        generation=plan["generation"],
        leases=leases,
        pack_ns=plan["pack_ns"][expert],
        hidden_stride=plan["hidden_stride"],
        kernel=art.manifest["kernels"][0],
    )


env.require_idle(0)
output = Path(sys.argv[1])
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
with torch.no_grad(), (output / "slots.jsonl").open("x") as f:
    for w in ["W1", "W5"]:
        for mode in ["external", "internal"]:
            print(w, mode, flush=True)
            print(
                json.dumps(dict(stamp=stamp, **record(w, mode)), allow_nan=False),
                file=f,
                flush=True,
            )
