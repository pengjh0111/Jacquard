"""Check cache publication, stream isolation, invalid external routes and device matching."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import monotonic

import jacquard as jq
import torch
from compare.workloads import SPECS
from jacquard.runtime import weights_from_block
from jacquard.spec import query_device
from jqbench import engines, env

dest = Path(os.environ["JQ_DIAG"])
cache = dest / "contract-cache"
spec = engines.routed(jq.MoESpec.from_json(SPECS["W1"]), "external")


def child(case):
    start = monotonic()
    art = jq.prepare(spec, cache=cache, read_only=case != "build")
    elapsed = monotonic() - start
    if case in ("sms", "cc", "smem"):
        altered = deepcopy(art.manifest)
        if case == "sms":
            altered["device"]["num_sms"] -= 1
        elif case == "cc":
            altered["device"]["compute_capability"] = [8, 0]
        else:
            altered["kernels"][0]["smem_bytes"] = query_device(0)["smem_per_block_optin"] + 1024
        try:
            jq.Engine(jq.Artifact(art.dir, altered))
        except RuntimeError as ex:
            return dict(case=case, rejection=str(ex).splitlines()[0])
        raise AssertionError("incompatible device accepted")
    if case == "schedule":
        try:
            jq.prepare(spec, cache=cache, read_only=True, schedule={"runtime": {"phi": 1}})
        except jq.CompileError as ex:
            assert "no exact match" in str(ex)
            return dict(case=case, rejection="no exact match")
        raise AssertionError("changed schedule accepted")
    engine = jq.Engine(art)
    device = torch.device("cuda", 0)
    block = jq.JqMoEBlock.random(spec, device, seed=301)
    engine.set_layer(0, weights_from_block(block, art.manifest))
    x = torch.ones((17, spec.hidden), dtype=torch.bfloat16, device=device)
    k = spec.routing.top_k
    ids = torch.arange(k, dtype=torch.int32, device=device).repeat(len(x), 1)
    valid = torch.tensor(len(x), dtype=torch.int32, device=device)
    weights = torch.full(ids.shape, 1 / k, device=device)

    def call():
        return engine.forward_routed(0, x, topk_ids=ids, topk_weights=weights, valid_tokens=valid)

    if case in ("build", "load"):
        expected = call()
        assert torch.isfinite(expected).all() and torch.equal(expected, call())
        ids.fill_(-1)
        assert not torch.count_nonzero(call())
        valid.zero_()
        ids.fill_(spec.num_experts)
        assert not torch.count_nonzero(call())
        return dict(case=case, prepare_s=elapsed, rows=len(x), dropped=True, empty_prefix=True)
    if case == "valid":
        valid.fill_(len(x) + 1)
    else:
        ids[-1, 0] = {"duplicate": 1, "negative": -2, "large": spec.num_experts}[case]
    torch.cuda.synchronize()
    try:
        call()
        torch.cuda.synchronize()
    except RuntimeError as exc:
        message = str(exc).splitlines()[0]
        if "CUDA" not in message:
            raise
        # This context has trapped. Do not hand it back to a pool.
        print(json.dumps(dict(case=case, rejection=message)), flush=True)
        os._exit(0)
    raise AssertionError("invalid device data accepted")


def launch(case):
    text = subprocess.check_output([sys.executable, __file__, case], text=True, timeout=300)
    result = json.loads(text.splitlines()[-1])
    print(result, flush=True)
    return result


if len(sys.argv) > 1:
    print(json.dumps(child(sys.argv[1])))
else:
    env.require_idle(0)
    stamp = env.stamp()
    stamp.update(uuid=str(torch.cuda.get_device_properties(0).uuid), seed=301)
    assert not stamp["dirty"]
    if not cache.exists():
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(launch, ["build", "build"]))
        assert len(list(cache.glob("*/integrity"))) == 1
        (dest / "pair.json").write_text(json.dumps(results))
    else:
        results = json.loads((dest / "pair.json").read_text())
    for case in (
        "load",
        "sms",
        "cc",
        "smem",
        "schedule",
        "duplicate",
        "negative",
        "large",
        "valid",
    ):
        results.append(launch(case))
    (dest / "contracts.json").write_text(
        json.dumps(dict(stamp=stamp, results=results), indent=2) + "\n"
    )
