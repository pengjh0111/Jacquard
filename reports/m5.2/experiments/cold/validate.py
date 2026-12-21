"""Compile against the collected profile in a separate, empty probe cache."""

import json
import os
from pathlib import Path

import jacquard as jq
import torch
from collect import Dataset, bindings, env, tensor
from jqbench import engines
from jqbench.timing import time_calls
from measure_core import admit


def run():
    out = Path(os.environ["OUT"])
    cache = Path(os.environ["XDG_CACHE_HOME"])
    assert not cache.exists()
    stamp = env.stamp()
    assert not stamp["dirty"]
    stamp.update(uuid=str(torch.cuda.get_device_properties(0).uuid), seed=919)
    records = []
    for w in ("W1", "W5"):
        ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
        for mode, route in [("internal", "natural"), ("external", "zipf:1.2")]:
            spec = engines.routed(ds.spec, mode)
            a = jq.compile(spec, calibration=str(out / "calibration.json"), out_dir=out / w / mode)
            e = jq.Engine(a)
            state = tensor(ds.state(0))
            e.set_layer(0, {w["name"]: state[w["param"]] for w in a.manifest["weights"]})
            for b in (1, 64, 1024):
                job, _ = ds.job(b, route)
                data = tensor(job["data"])
                calls = bindings(e, data, 1)[0]
                ref, error = admit(e, data, calls[0](), ds, state)
                repeat = calls[0]()
                assert torch.equal(repeat[0] if mode == "internal" else repeat, ref)
                result = dict(
                    w=w,
                    mode=mode,
                    route=route,
                    b=b,
                    us=time_calls(calls),
                    error=error,
                    resources=a.manifest["kernels"][0]["resources"],
                    schedule=a.schedule,
                )
                print(w, mode, b, result["us"]["median"], flush=True)
                records.append(result)
    (out / "validation.json").write_text(json.dumps(dict(stamp=stamp, rows=records)))


with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    run()
