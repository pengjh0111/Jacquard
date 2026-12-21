"""Replay irregular external choices into the alternate counter geometries."""

import gzip
import json
import os

import jacquard as jq
import torch
from checks import assert_close_to_reference
from collect import env
from compare.workloads import SPECS
from jacquard import reference
from jacquard.runtime import weights_from_block
from jqbench import engines

from build import ROOT, load, path


def verify(w, stamp):
    spec = engines.routed(jq.MoESpec.from_json(SPECS[w]), "external")
    module = jq.JqMoEBlock.random(spec, "cuda", seed=stamp["seed"])
    state = module.state_dict()
    g = torch.Generator(device="cuda").manual_seed(stamp["seed"] + 1)
    k = spec.routing.top_k
    b = 131
    ids = torch.empty((b, k), dtype=torch.int32, device="cuda")
    shuffled = torch.rand((b, spec.num_experts), device="cuda", generator=g).argsort(1)[:, :k].int()
    scores = torch.randn((b, k), generator=g, device="cuda").softmax(-1)
    x = torch.randn((b, spec.hidden), dtype=torch.bfloat16, device="cuda", generator=g)
    valid = torch.tensor([b], device="cuda", dtype=torch.int32)
    cases = (
        ["prod"] if os.getenv("JQ_MEMCHECK") else ["prod", "epoch", "wide", "block", "wide_block"]
    )
    ops = {}
    for case in cases:
        artifact = load(path(w, "external", "L0", case))
        engine = jq.Engine(artifact)
        engine.set_layer(0, weights_from_block(module, artifact.manifest))
        ids.copy_(shuffled)
        args = dict(layer=0, hidden=x, topk_ids=ids, topk_weights=scores, valid_tokens=valid)
        engine.forward_routed(**args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = engine.forward_routed(**args)
        ops[case] = (engine, graph, result)
    mask = torch.rand((b, k), generator=g, device="cuda") < 0.47
    mask[::5] = True
    mask[1::5] = False
    for n in (0, 1, 2, 17, 64, 65, 129, 131):
        valid.fill_(n)
        for kind in ("dropped", "sparse", "unordered"):
            ids.copy_(shuffled)
            if kind == "dropped":
                ids.fill_(-1)
            elif kind == "sparse":
                ids.masked_fill_(mask, -1)
            ref = torch.zeros_like(x)
            if n:
                ref[:n] = reference.moe_experts(
                    x[:n],
                    ids[:n],
                    scores[:n],
                    state["jq_w13"],
                    state["jq_w2"],
                    state.get("jq_ws13"),
                    state.get("jq_ws2"),
                )
            for case, (_, graph, result) in ops.items():
                result.fill_(torch.nan)
                graph.replay()
                assert_close_to_reference(result, ref, spec.dtype)
                assert torch.equal(result, ops["prod"][2]), (w, n, kind, case)
                assert torch.equal(result[n:], ref[n:])
            error = (ops["prod"][2] - ref).float().abs().max()
            print(w, n, kind, float(error), flush=True)
            yield dict(
                stamp=stamp,
                w=w,
                valid=n,
                capacity=b,
                kind=kind,
                active=int((ids[:n] >= 0).sum()),
                cases=cases,
                max_abs=float(error),
                equal=True,
            )


env.require_idle(0)
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(seed=3801, uuid=str(torch.cuda.get_device_properties(0).uuid))
name = "memcheck" if os.getenv("JQ_MEMCHECK") else "drops"
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / (name + ".jsonl.gz"), "wt") as out,
):
    for w in ("W1", "W5"):
        for row in verify(w, stamp):
            print(json.dumps(row), file=out, flush=True)
        torch.cuda.empty_cache()
