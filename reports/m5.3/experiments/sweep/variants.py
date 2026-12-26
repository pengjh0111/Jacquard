"""Isolated single-factor implementations. Build from the production F1/F2 source."""

import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jacquard.driver as driver
from jqbench import env

import build


def window(t):
    a = "reserveUnits, head == tail"
    assert t.count(a) == 3
    t = t.replace(a, "reserveUnits, firstRequest()")
    return t.replace(
        "  __device__ bool stopped()",
        """  // A resident frame already owns its whole contiguous run. If the
  // low run rotated out, the only issuer holds the oldest unmet request.
  __device__ bool firstRequest() {
    return head==tail || (Capacity==2 && head+1==tail && windows[head%Capacity].base>=reserveUnits);
  }
  __device__ bool stopped()""",
    )


def increment(t):
    a = """    if (cursor != l.begin)
      c.bootstrap.locate(l, cursor);"""
    assert a in t
    return t.replace(a, "").replace(
        "    ++cursor;",
        """    if (++cursor != l.end) {
      if (++l.block == l.blocks) {
        l.block = 0;
        l.offset -= (l.blocks-1)*l.variant.width;
      } else {
        l.offset += l.variant.width;
      }
      auto &b=c.bootstrap;
      unsigned count=l.expert==b.E?b.params.valid:b.counts[l.expert];
      l.count=min(count-l.block*l.variant.width,unsigned(l.variant.width));
    }""",
    )


def hint(t):
    a = "    if (!tryLock())"
    assert t.count(a) == 2
    t = t.replace(
        "bool space = count < Capacity;",
        "unsigned size=Lock(count).load(cuda::memory_order_relaxed); bool space = size < Capacity;",
    )
    t = t.replace("unsigned i = count++;", "unsigned i = size;").replace(
        "items[i] = item;", "items[i] = item; Lock(count).store(size+1,cuda::memory_order_release);"
    )
    return (
        t.replace(
            "    if (!tryLock())\n      return false;\n    bool found",
            """    if (!Lock(count).load(cuda::memory_order_acquire) || !tryLock()) return false;
    unsigned size=Lock(count).load(cuda::memory_order_relaxed);
    bool found""",
        )
        .replace("i < count", "i < size")
        .replace("--count;", "Lock(count).store(--size,cuda::memory_order_release);")
    )


def compile_one(job):
    w, m, arm, fn = job
    dest = build.path(w, m, arm + "-" + fn.__name__)
    if (dest / "OK").exists():
        return
    src = build.path(w, m, arm)
    shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
    header = Path("jq/l1/ready.cuh" if fn == hint else "jq/l2/ctrl/dispatch.cuh")
    lib = dest / "include"
    (lib / header).parent.mkdir(parents=True, exist_ok=True)
    text = (driver.package_dir() / "include" / header).read_text()
    result = fn(text)
    assert result != text
    (lib / header).write_text(result)
    manifest = build.load(src).manifest
    cmd = driver._toolchain(manifest["target"]["nvcc_arch"], [])
    cmd.insert(1, "-I" + str(lib))
    log = driver._run([*cmd, "-o", str(dest / "kernel.cubin"), str(dest / "kernel.cu")])
    (dest / "ptxas.log").write_text(log)
    assert not re.search(r"\bC75(?:07|08|09|10|15)\b", log)
    driver._resources(manifest, log)
    (dest / "manifest.json").write_text(json.dumps(manifest))
    (dest / "OK").touch()
    print(w, m, arm, fn.__name__, manifest["kernels"][0]["resources"], flush=True)


if __name__ == "__main__":
    assert not env.git_state()["dirty"]
    jobs = [
        (w, m, arm, fn)
        for arm in ["F1", "F2"]
        for fn in [window, increment, hint]
        for w, m in [
            ("W1", "internal"),
            ("W4", "internal"),
            ("W5", "internal"),
            ("W1", "external"),
            ("W4", "external"),
            ("W5", "external"),
        ]
    ]
    with ThreadPoolExecutor(9) as pool:
        tasks = [pool.submit(compile_one, j) for j in jobs]
        for t in tasks:
            t.result()
