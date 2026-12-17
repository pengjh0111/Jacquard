"""Check where the phase and merged orders spend time on the same W1 input."""

import json
import sys
from pathlib import Path

import torch
from jqbench import engines, env, routing, trace
from schedules.sweep import Trial

env.require_idle(0)
stamp = env.stamp()
if stamp["dirty"]:
    raise RuntimeError("use a clean checkout")
rows = []
for b in (16, 64, 256, 1024):
    trial = Trial("W1", b, "uniform", 0)
    kernel = dict(pair=1, page_k=64, depth=2, widths=[n for n in (8, 16, 32, 64) if n <= b])
    spec = trial.spec
    x, valid = engines.inputs(spec, b)
    k = spec.routing.top_k
    ids = routing.make_ids("uniform", b, spec.num_experts, k, 0).cuda()
    weights = torch.full(ids.shape, 1 / k, device="cuda")
    torch.cuda.synchronize()
    for order in ("phase", "merged"):
        engine, stream = trial.engine(
            {
                "compile": {
                    "kernel": kernel,
                    "cuts": {"receive_slots": 1},
                    "claims": {"enabled": True},
                },
                "runtime": {"order": order, "partition": {"rule": "cost"}},
            },
            True,
        )
        with torch.cuda.stream(stream):
            for i in range(8):
                engine.forward_routed(0, x, ids, weights, valid)
                if i < 5:
                    continue
                data = trace.summarize(engine.read_trace(), engine.artifact.manifest)
                rows.append(
                    dict(
                        b=b,
                        order=order,
                        iteration=i - 5,
                        span_ns=data["span_ns"],
                        roles=data["roles"],
                        commands=data["commands"],
                    )
                )
    del trial, engine
    engines._compile.cache_clear()
Path(sys.argv[1]).write_text(json.dumps(dict(stamp=stamp, rows=rows)) + "\n")
