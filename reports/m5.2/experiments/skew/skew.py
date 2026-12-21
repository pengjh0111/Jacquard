"""Unseen shapes of route histograms with common weights and fixed precompiled entries."""

import gzip
import json
from collections import Counter
from statistics import median

import jacquard as jq
import numpy as np
import torch
from collect import bindings, env, time_calls
from compare.run import clocks
from compare.workloads import SPECS
from jacquard.runtime import weights_from_block
from jqbench import engines
from measure_core import admit

from build import ROOT, load, path


def menu(s):
    (auto,) = s["runtime"]["tables"]["strategy"]
    assert auto["kind"] == "packed" and auto["token_rows"] == 128

    def row(n, kind, end):
        return dict(
            width=n, S=1 + (kind == "outer"), kind=kind, resident_width=8, outer_width=8, end=end
        )

    variants = dict(selected=[auto], gather=[dict(auto, kind="stream")])
    for width in (8, 16, 32):
        variants["row" + str(width)] = [row(width, "packed", auto["end"])]
    for kind in ("resident", "outer"):
        variants[kind] = [row(8, kind, 8), auto]
    return variants


def measure(w, stamp):
    spec = engines.routed(jq.MoESpec.from_json(SPECS[w]), "external")
    art = load(path(w, "external", "L0"))
    block = jq.JqMoEBlock.random(spec, "cuda", seed=stamp["seed"])
    engine = jq.Engine(art)
    engine.set_layer(0, weights_from_block(block, art.manifest))
    cases = menu(art.schedule)
    random = torch.Generator(device="cuda").manual_seed(stamp["seed"] + 1)
    k = spec.routing.top_k
    for b in (5, 19, 73, 513):
        x = torch.randn((b, spec.hidden), dtype=torch.bfloat16, device="cuda", generator=random)
        weights = torch.randn((b, k), device="cuda", generator=random).softmax(-1)
        balanced = (
            torch.arange(b * k, device="cuda", dtype=torch.int32).view(b, k) % spec.num_experts
        )
        for num in (0, b // 2, b):
            ids = balanced.clone()
            if num:
                ids[:num] = balanced[0]
            counts = torch.bincount(ids.flatten(), minlength=spec.num_experts).tolist()
            assert sum(counts) == b * k
            data = dict(x=x, ids=ids, weights=weights)
            calls, _, args = bindings(engine, data, 1)
            observations = {}
            for name, options in cases.items():
                engine.set_runtime_schedule({"tables": {"strategy": options}})
                raw = calls[0]()
                ref, error = admit(engine, data, raw, block, block.state_dict())
                assert torch.equal(ref, calls[0]())
                if name == "selected":
                    baseline = ref
                plan = engine.dump_plan(b, args)
                ls = plan["leases"]
                assert all(a["issues"] == 1 and a["end_ns"] >= a["issue_ns"] for a in ls)
                finishes = [max(a["end_ns"] for a in ls if a["projection"] == p) for p in (0, 1)]
                start = min(a["issue_ns"] for a in ls)
                workers = Counter()
                for a in ls:
                    workers[a["executor"]] = max(workers[a["executor"]], a["end_ns"])
                observations[name] = dict(
                    error=error,
                    bitwise=torch.equal(baseline, ref),
                    leases=len(ls),
                    moves=len(plan["migrations"]),
                    tail_ns=max(workers.values()) - median(workers.values()),
                    end_ns=[v - start for v in finishes],
                    strategies=Counter(a["strategy"] for a in ls if not a["projection"]),
                    parts=Counter(a["first_parts"] for a in ls),
                )
            attempts = []
            order = list(cases)
            for _ in range(2):
                before = clocks()
                samples = {name: [] for name in cases}
                for name in order + order[::-1]:
                    engine.set_runtime_schedule({"tables": {"strategy": cases[name]}})
                    samples[name].append(time_calls(calls * 2, raw=True)["samples_us"])
                result = {
                    name: dict(
                        us=np.percentile(left + right, [10, 50, 90]).tolist(),
                        drift=abs(median(left) / median(right) - 1),
                        arms=[median(left), median(right)],
                    )
                    for name, (left, right) in samples.items()
                }
                attempts.append(dict(before=before, after=clocks(), results=result))
                if all(t["drift"] <= 0.03 for t in result.values()):
                    break
            print(w, b, num, counts[:k], [round(r["us"][1], 2) for r in result.values()])
            yield dict(
                stamp=stamp,
                w=w,
                b=b,
                concentrated=num,
                counts=counts,
                menu=cases,
                diagnostic=observations,
                runs=attempts,
            )


env.require_idle(0)
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(seed=1373, uuid=str(torch.cuda.get_device_properties(0).uuid))
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / "skew.jsonl.gz", "wt") as f,
):
    for w in ("W1", "W5"):
        for row in measure(w, stamp):
            print(json.dumps(row), file=f, flush=True)
        torch.cuda.empty_cache()
