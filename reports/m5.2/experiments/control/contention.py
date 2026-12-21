"""Event widths for attempted locks and joins. Assemble only in the observation tree."""

import gzip
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jacquard.driver as drv
import numpy as np
import torch
from collect import ABLATE, ROUTES, Dataset, bindings, clock, env, setup, tensor, time_calls

from build import ROOT, load, path


def build(job):
    w, m = job
    p = path(w, m, "L0", "counters")
    shutil.copytree(
        path(w, m, "L0", "time"), p, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK")
    )
    shutil.copytree("lib", p / "lib", dirs_exist_ok=True)

    def patch(name, before, after):
        h = p / "lib/jq" / name
        src = h.read_text()
        assert src.count(before) == 1, name
        h.write_text('#include "jq/common/timing.cuh"\n' + src.replace(before, after))

    patch(
        "l1/ready.cuh",
        "return Lock(busy).compare_exchange_strong(expected, 1,"
        " cuda::memory_order_acquire,\n"
        "                                              cuda::memory_order_relaxed);",
        """auto start = l0::globaltimer_ns();
    bool won = Lock(busy).compare_exchange_strong(expected,1,cuda::memory_order_acquire,
                                                   cuda::memory_order_relaxed);
    timing::mark(won ? 100 : 101, l0::globaltimer_ns() - start);
    return won;""",
    )
    patch(
        "l1/lease_table.cuh",
        "    auto raw = ref.load(cuda::memory_order_acquire);",
        """    auto type = unsigned(next >> 30) & 3;
    timing::mark(110 + type, id);
    auto raw = ref.load(cuda::memory_order_acquire);""",
    )
    patch(
        "l1/lease_table.cuh",
        "    return ref.compare_exchange_strong(raw, next,",
        "    timing::mark(114 + type, id);\n    return ref.compare_exchange_strong(raw, next,",
    )
    patch(
        "l2/ctrl/issue.cuh",
        "      if (!events.ready(first + offset + b * l.variant.width, target))",
        "      timing::mark(102,b);\n"
        "      if (!events.ready(first + offset + b * l.variant.width, target))",
    )
    patch(
        "l2/ctrl/dispatch.cuh",
        "      return current.variant.strategy != Strategy::packed ||",
        """      if(current.variant.strategy == Strategy::packed) timing::mark(103,id);
      return current.variant.strategy != Strategy::packed ||""",
    )
    patch(
        "l2/ctrl/expert.cuh",
        "        while (lock.exchange(1, cuda::memory_order_acquire)) {\n        }",
        """        unsigned retries=0;
        auto start=l0::globaltimer_ns();
        while(lock.exchange(1,cuda::memory_order_acquire)) ++retries;
        timing::mark(104,l0::globaltimer_ns()-start);
        timing::mark(105,retries);""",
    )
    patch(
        "l2/ctrl/expert.cuh",
        "        if (!collective)\n          l0::named_bar_sync(barrier, Threads);",
        """        if (!collective) {
          auto start=l0::globaltimer_ns();
          l0::named_bar_sync(barrier, Threads);
          timing::mark(106,l0::globaltimer_ns()-start);
        }""",
    )
    patch(
        "l2/ctrl/expert.cuh",
        "          job = eligible ? broadcast<warpSize>",
        "          if(eligible) timing::mark(107);\n          job = eligible ? broadcast<warpSize>",
    )
    patch(
        "l2/ctrl/expert.cuh",
        "                         : Selection{};",
        "                         : Selection{};\n          if(job.found) timing::mark(108);",
    )
    patch(
        "l2/ctrl/expert.cuh",
        "    timing::mark(81, count);",
        "    timing::mark(81, count);\n    timing::mark(109, count * panels);",
    )
    patch(
        "l2/ctrl/controller.cuh",
        "        batch = move(b, table, mail, p, hysteresis, pair, p.limit - moves, log);",
        """        auto start=l0::globaltimer_ns();
        batch = move(b, table, mail, p, hysteresis, pair, p.limit - moves, log);
        timing::mark(118,l0::globaltimer_ns()-start);
        timing::mark(119,batch);""",
    )
    manifest = load(p).manifest
    cmd = drv._toolchain(manifest["target"]["nvcc_arch"], ["-DJQ_KERNEL_TIMING"])
    cmd.insert(1, "-I" + str(p / "lib"))
    log = drv._run([*cmd, "-o", str(p / "kernel.cubin"), str(p / "kernel.cu")])
    drv._resources(manifest, log)
    (p / "manifest.json").write_text(json.dumps(manifest))
    (p / "OK").touch()


def run(w, m, stamp):
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    prod = setup(ds, m, "L0", "prod", 1)
    probe = setup(ds, m, "L0", "counters", 1)
    for r in ROUTES[:1] if m == "internal" else ROUTES[1:]:
        for b in ABLATE:
            data = tensor(ds.job(b, r)[0]["data"])
            calls, _, args = bindings(prod, data, 1)
            timed, read = clock(probe, args)
            x = calls[0]()
            base = time_calls(calls)["median"]
            observed = time_calls([timed])["median"]
            y, _, events = read()
            if isinstance(y, tuple):
                y = y[0]
            if isinstance(x, tuple):
                x = x[0]
            assert torch.equal(x, y)
            counts = np.bincount(events[:, 2], minlength=120)
            assert counts[43] == counts[44] == counts[47] == counts[113] == counts[117]
            assert counts[41] == counts[112] and counts[116] >= counts[43]
            assert counts[108] <= counts[107] and counts[106] % 4 == 0
            spans = {}
            for k in (100, 101, 104, 105, 106, 109, 118, 119):
                data = events[events[:, 2] == k, 3]
                if len(data):
                    spans[k] = dict(
                        total=int(data.sum()),
                        positive=int((data > 0).sum()),
                        pct=np.percentile(data, [10, 50, 90, 99]).tolist(),
                    )
            print(w, r, b, round(observed / base, 3), int(counts[100]), int(counts[101]))
            yield dict(
                stamp=stamp,
                w=w,
                route=r,
                b=b,
                counts=counts.tolist(),
                values=spans,
                plain=base,
                observed=observed,
                resources=probe.artifact.manifest["kernels"][0]["resources"],
            )
            del timed, read


jobs = [(w, m) for w in ("W1", "W5") for m in ("internal", "external")]
with ThreadPoolExecutor(4) as pool:
    list(pool.map(build, jobs))
env.require_idle(0)
stamp = env.stamp()
assert not stamp["dirty"]
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / "contention.jsonl.gz", "wt") as f,
):
    for w, m in jobs:
        for row in run(w, m, stamp):
            print(json.dumps(row), file=f, flush=True)
        torch.cuda.empty_cache()
