"""Build the two native dispatch configurations and diagnostic F0."""

import itertools
import json
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jacquard.driver as driver
from jqbench import env

import build


def replace(src, old, new):
    assert old in src, old
    return src.replace(old, new, 1)


# Wire format is private to the two experimental builds. The offset table
# consists of words. Lease and PhaseRange are copied with their native ABI.
layout = """
struct Frozen {
  Prefix prefix[C::experts+1];
  PhasePair limits[C::workers], goals;
  unsigned counts[C::experts];
  PhaseRange ranges[C::workers*2];
};
static_assert(alignof(Lease)==4 && alignof(Frozen)==4);
"""
capture = """
  if(p.timestamps){
    auto *head=reinterpret_cast<unsigned*>(p.timestamps+gridDim.x*timestampCount);
    auto *dst=reinterpret_cast<Frozen*>(head+2);
    if(!blockIdx.x){
      for(unsigned i=threadIdx.x;i<=C::experts;i+=blockDim.x){
        dst->prefix[i]=boot.prefix[i];
        if(i<C::experts) dst->counts[i]=boot.counts[i];
      }
      for(unsigned i=threadIdx.x;i<C::workers;i+=blockDim.x){
        dst->limits[i]=boot.limits[i];
        for(unsigned p=0;p<2;++p) dst->ranges[2*i+p]=boot.interval(boot.params,p,i);
      }
      if(!threadIdx.x){
        dst->goals=*boot.goalPtr;
        head[0]=sizeof(Frozen)+boot.total()*sizeof(Lease);
        head[1]=boot.total();
      }
    }
    auto *entries=reinterpret_cast<Lease*>(dst+1);
    for(unsigned id=blockIdx.x*blockDim.x+threadIdx.x;id<boot.total();id+=blockDim.x*gridDim.x)
      entries[id]=boot.create(id);
  }
"""
replay = """
  for(unsigned i=threadIdx.x;i<=C::experts;i+=blockDim.x){
    boot.prefix[i]=saved->prefix[i];
    if(i<C::experts) boot.counts[i]=saved->counts[i];
  }
  for(unsigned i=threadIdx.x;i<C::workers;i+=blockDim.x)
    boot.limits[i]=saved->limits[i];
  if(!threadIdx.x) *boot.goalPtr=saved->goals;
  __syncthreads();
"""


def diagnostic(w, m, kind):
    orig = build.path(w, m, "F1")
    dest = build.path(w, m, kind)
    if (dest / "OK").exists():
        return
    shutil.copytree(orig, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
    manifest = build.load(orig).manifest
    assert len(manifest["kernels"]) == 1
    src = (orig / "kernel.cu").read_text()
    src = replace(src, "using C=Config;", "using C=Config;\n" + layout)
    point = "boot.build(boot.params,events.base+C::counts);"
    if kind == "capture":
        src = replace(src, point, point + capture)
    else:
        off = manifest["runtime_bytes"] // 4
        src = replace(
            src,
            "auto *generation=",
            f"auto *saved=reinterpret_cast<const Frozen*>(rt+rt[{off}+p.layer]);\n"
            "  auto *generation=",
        )
        src = replace(
            src,
            "context.hBase=",
            "context.entries=reinterpret_cast<const Lease*>(saved+1);\n"
            "  context.ranges=saved->ranges;\n  context.hBase=",
        )
        src = replace(src, point, replay)
        lib = dest / "include"
        path = Path("jq/l2/ctrl/dispatch.cuh")
        text = (driver.package_dir() / "include" / path).read_text()
        text = replace(
            text,
            "  struct Down {",
            "  const Lease *entries;\n  const PhaseRange *ranges;\n  struct Down {",
        )
        text = replace(text, "b.interval(cfg, p, c.owner)", "c.ranges[2*c.owner+p]")
        text = replace(text, "b.create<Direct>(id, c.owner)", "c.entries[id]")
        (lib / path).parent.mkdir(exist_ok=True, parents=True)
        (lib / path).write_text(text)
    (dest / "kernel.cu").write_text(src)
    cmd = driver._toolchain(manifest["target"]["nvcc_arch"], [])
    if kind == "F0":
        cmd.insert(1, "-I" + str(lib))
    log = driver._run([*cmd, "-o", str(dest / "kernel.cubin"), str(dest / "kernel.cu")])
    (dest / "ptxas.log").write_text(log)
    assert not re.search(r"\bC75(?:07|08|09|10)\b", log)
    driver._resources(manifest, log)
    (dest / "manifest.json").write_text(json.dumps(manifest))
    (dest / "OK").touch()
    print(w, m, kind, manifest["kernels"][0]["resources"], flush=True)


def make(w, m):
    for arm in ["F1", "F2"]:
        build.build((w, m, arm, "prod"))
        assert (build.path(w, m, arm) / "OK").exists(), (w, m, arm)
    for kind in ("capture", "F0"):
        diagnostic(w, m, kind)


def schedule(w, m, n):
    return dict(
        compile=dict(dispatch="direct" if n == "F1" else "queue"),
        runtime=dict(
            phi=0,
            fragments=dict(scan_limit=1),
            ablation=dict(migrate=False, borrow=False, mode="compute"),
        ),
    )


if __name__ == "__main__":
    print(env.git_state(), flush=True)
    build.schedule = schedule
    export = driver.export

    def serial(*args, **kw):
        with build.lock:
            return export(*args, **kw)

    driver.export = serial
    with ThreadPoolExecutor(10) as pool:
        jobs = [
            pool.submit(make, w, m)
            for w, m in itertools.product(sys.argv[1].split(","), ["internal", "external"])
        ]
        for job in jobs:
            job.result()
