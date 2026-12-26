"""Compare two packed segment counters with bitmap acquire in the same v7 plan."""

import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from jacquard import driver
from trials import Dataset, compare, env, jobs_for

import build

# With at most two parts, every consumer reads a whole interval or one
# side of floor(pages/2). Count a straddling band on both sides in one RMW.
publication = """
    if (sliced) {
      const unsigned cut = pages / 2;
      const unsigned low = band * pages < cut * rows;
      const unsigned high = (band + 1) * pages > cut * rows;
      cuda::atomic_ref<unsigned, cuda::thread_scope_device>(events.base[index])
          .fetch_add(low + (high << 16), cuda::memory_order_acq_rel);
    } else
      events.arrive_last(index, 1, rows);
  }
  __device__ bool covers(const Lease &l, unsigned block, unsigned rows, unsigned words) const {
    const unsigned cut = l.pages / 2;
    const unsigned left = Bootstrap::ceilDiv(cut * rows, l.pages);
    const unsigned right = rows - (cut * rows / l.pages);
    unsigned count = l0::ld_acquire_gpu(events.base + first + block * words);
    return (l.page >= cut || (count & 65535u) == left) &&
           (l.stop <= cut || (count >> 16) == right);
  }
"""


def compile_one(job):
    w, m = job
    src = build.path(w, m, "L0")
    dest = build.path(w, m, "segments")
    if (dest / "OK").exists():
        return
    shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
    code = (dest / "kernel.cu").read_text()
    assert int(re.search(r"int maxParts=(\d+)", code)[1]) <= 2
    assert int(re.search(r"int upRows=(\d+)", code)[1]) < 65536
    lib = dest / "include"
    directory = Path("jq/l2/ctrl")
    orig = driver.package_dir() / "include" / directory
    out = lib / directory
    out.mkdir(exist_ok=True, parents=True)
    issue = (orig / "issue.cuh").read_text()
    start = issue.index("    if (sliced)")
    stop = issue.index("  __device__ bool operator()")
    issue = (
        issue[:start].replace("bool sliced) const", "bool sliced, unsigned pages) const")
        + publication
        + issue[stop:]
    )
    (out / "issue.cuh").write_text(issue)
    expert = (orig / "expert.cuh").read_text()
    assert expert.count("C::bandWords, sliced);") == 1
    expert = expert.replace(
        "C::bandWords, sliced);", "C::bandWords, sliced, context.bootstrap.params.shape.pages[1]);"
    )
    (out / "expert.cuh").write_text(expert)
    meta = build.load(src).manifest
    cmd = driver._toolchain(meta["target"]["nvcc_arch"], [])
    cmd.insert(1, "-I" + str(lib))
    log = driver._run([*cmd, "-o", str(dest / "kernel.cubin"), str(dest / "kernel.cu")])
    assert not re.search(r"\bC75(?:07|08|09|10|15)\b", log)
    driver._resources(meta, log)
    (dest / "manifest.json").write_text(json.dumps(meta))
    (dest / "OK").touch()
    print(job, meta["kernels"][0]["resources"])


inputs = [(w, m) for w in ("W1", "W4", "W5") for m in ("internal", "external")]
with ThreadPoolExecutor(6) as pool:
    list(pool.map(compile_one, inputs))
env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for w, m in inputs:
        ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
        compare(ds, m, "L0", "segments", "segments", {}, jobs_for(ds, m), stamp)
        torch.cuda.empty_cache()
