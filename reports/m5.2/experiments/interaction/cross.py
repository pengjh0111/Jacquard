"""Cross frame count, eligibility and migration with the same stream layout."""

import gzip
import json
import os
import sys
from functools import partial
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np
import torch
from collect import ROOT, Dataset, bindings, env, setup, tensor, time_calls
from compare.run import clocks
from measure_core import admit
from sweep import one

import build


def measure(w, stamp):
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    jobs = [(r, b, ds.job(b, r)[0]) for b in (1, 16, 256, 1024) for r in ("uniform", "zipf:1.2")]
    n = max(j["layers"] for _, _, j in jobs)
    engines = {
        str(f): setup(ds, "external", name, "prod", n) for f, name in ((1, "fixedone"), (2, "L2"))
    }
    assert engines["1"].runtime_schedule()["tables"] == engines["2"].runtime_schedule()["tables"]
    assert all(e.runtime_schedule()["phi"] == 0 for e in engines.values())
    cases = ["".join(v) for v in product("12", "FRB", "01")]

    def configure(case):
        f, role, migrate = case
        masks = [208] * 4 + [32] * 8 if role == "F" else [255] * 12
        engines[f].set_runtime_schedule(
            dict(
                ablation=dict(
                    capability_masks=masks,
                    mode="stream",
                    migrate=migrate == "1",
                    borrow=role == "B",
                )
            )
        )

    for i, (r, b, job) in enumerate(jobs):
        data = tensor(job["data"])
        calls = {f: bindings(e, data, job["layers"])[0] for f, e in engines.items()}
        configure(cases[0])
        ref, error = admit(engines["1"], data, calls["1"][0](), ds, tensor(ds.state(0)))
        order = cases[i % len(cases) :] + cases[: i % len(cases)]
        attempts = []
        for _ in range(2):
            before = clocks()
            samples = {c: [] for c in cases}
            for c in order + order[::-1]:
                configure(c)
                group = calls[c[0]]
                assert torch.equal(group[0](), ref)
                samples[c].append(time_calls(group * 2, raw=True)["samples_us"])
            results = {
                c: dict(
                    us=np.percentile(a + z, [10, 50, 90]).tolist(),
                    arms=[median(a), median(z)],
                    drift=abs(median(a) / median(z) - 1),
                )
                for c, (a, z) in samples.items()
            }
            attempts.append(dict(before=before, after=clocks(), results=results))
            if max(m["drift"] for m in results.values()) <= 0.03:
                break
        print(w, r, b, min(results, key=lambda c: results[c]["us"][1]))
        yield dict(
            stamp=stamp,
            w=w,
            route=r,
            b=b,
            layers=job["layers"],
            error=error,
            runs=attempts,
            schedules={k: e.artifact.schedule for k, e in engines.items()},
        )


if len(sys.argv) > 1:
    build.schedule = partial(one, source="L2")
    build.main()
else:
    env.require_idle(0)
    stamp = env.stamp()
    stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
    assert not stamp["dirty"]
    with (
        torch.no_grad(),
        torch.cuda.stream(torch.cuda.Stream()),
        gzip.open(ROOT / "cross.jsonl.gz", "wt") as f,
    ):
        for w in ("W1", "W5"):
            for x in measure(w, stamp):
                print(json.dumps(x), file=f, flush=True)
            torch.cuda.empty_cache()
