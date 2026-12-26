"""Publish the current control cursor to a registered host mapping in isolated cubins."""

import ctypes as ct
import json
import os
import re
import shutil
import struct
from pathlib import Path

import numpy as np
import torch
from collect import Dataset, env, setup, tensor
from jacquard import driver
from measure_core import admit

import build

snapshot = """
      if (progress || d.stopped() || !d.issued || d.current.end) {
        // Publish on progress, exit, the first blocked attempt and then
        // sparsely while polling. Only the unique control item writes.
        unsigned seq=++d.samples;
        if (progress || d.stopped() || seq==1 || !(seq&255)) {
          volatile unsigned *row=context.status + blockIdx.x*32;
          row[0]=2*seq-1;
          __threadfence_system();
          row[1]=context.table.generation;
          row[2]=blockIdx.x;
          row[3]=threadIdx.x/warpSize;
          row[4]=d.issued; row[5]=d.completed;
          row[6]=d.head; row[7]=d.tail; row[8]=d.retired;
          row[9]=d.tickets-(d.tail-d.retired);
          auto mask=d.pool.freeUnits;
          row[10]=mask; row[11]=mask>>32;
          for (unsigned i=0;i<4;++i) {
            auto &q=d.queues.queues[i];
            if (q.tryLock()) { auto n=q.count; q.unlock(); row[12+i]=n; }
            else row[12+i]=UINT_MAX;
          }
          for (unsigned i=16;i<31;++i) row[i]=UINT_MAX;
          if (d.current.end) {
            auto &l=d.current;
            auto value=context.table.read(l.id,context.table.grant(l.owner));
            row[16]=l.id; row[17]=value&context.table.ownerMask;
            row[18]=value>>32; row[19]=(value>>30)&3;
            row[20]=d.cursor; row[21]=l.end;
            if (d.cursor==l.end && !d.stopped()) {
              auto &b=context.bootstrap;
              row[22]=l.projection? context.hBase+b.hOffset(l.expert)*C::bandWords
                                  : context.packBase+l.expert;
              row[23]=l.expert; row[24]=l.page; row[25]=l.stop;
            }
          }
          if (d.head!=d.tail) {
            auto i=d.head % C::capacity;
            auto &f=d.frames[i];
            row[26]=f.lease.id; row[27]=f.unit; row[28]=d.windows[i].base;
            row[29]=Fragment::Ref(f.started).load(cuda::memory_order_acquire);
            row[30]=f.complete();
          }
          row[31]=d.stopped();
          __threadfence_system();
          row[0]=2*seq;
        }
      }
"""


def compile_one(w):
    src = build.path(w, "external", "L0")
    dest = build.path(w, "external", "L0", "watchdog")
    if (dest / "OK").exists():
        return
    shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
    lib = dest / "include"
    for name, changes in [
        (
            "dispatch",
            [
                (
                    "const unsigned *feed = nullptr;",
                    "const unsigned *feed = nullptr; unsigned *status;",
                ),
                ("unsigned retired;", "unsigned retired, samples;"),
                ("openingLock = 0;", "samples=0; openingLock = 0;"),
            ],
        ),
        (
            "expert",
            [
                (
                    "  template <class Log> __device__ void launch(Log log) {",
                    "  __device__ void recordProgress(bool progress) { auto &d=sm.dispatch;"
                    + snapshot
                    + "}\n  template <class Log> __device__ void launch(Log log) {",
                ),
                (
                    "    direct(count, log);",
                    "    direct(count, log);\n"
                    "    if (!threadIdx.x && d.stopped()) recordProgress(true);",
                ),
                (
                    "#ifdef JQ_KERNEL_DEBUG\n      // Snapshot before handing",
                    "recordProgress(progress);\n"
                    "#ifdef JQ_KERNEL_DEBUG\n      // Snapshot before handing",
                ),
            ],
        ),
    ]:
        path = Path(f"jq/l2/ctrl/{name}.cuh")
        code = (driver.package_dir() / "include" / path).read_text()
        for old, new in changes:
            assert code.count(old) == 1
            code = code.replace(old, new)
        (lib / path).parent.mkdir(parents=True, exist_ok=True)
        (lib / path).write_text(code)
    meta = build.load(src).manifest
    offset = meta["runtime_bytes"] // 4
    assert offset * 4 == meta["runtime_bytes"]
    code = (src / "kernel.cu").read_text()
    old = "context.hBase=C::hDone;"
    assert code.count(old) == 1
    code = code.replace(
        old,
        old
        + f"""
  context.status=reinterpret_cast<unsigned*>(
    uint64_t(rt[{offset}])|(uint64_t(rt[{offset + 1}])<<32));""",
    )
    (dest / "kernel.cu").write_text(code)
    meta["runtime_bytes"] += 8
    with (dest / "runtime.bin").open("ab") as f:
        f.write(bytes(8))
    cmd = driver._toolchain(meta["target"]["nvcc_arch"], [])
    cmd.insert(1, "-I" + str(lib))
    log = driver._run([*cmd, "-o", str(dest / "kernel.cubin"), str(dest / "kernel.cu")])
    assert not re.search(r"\bC75(?:07|08|09|10|15)\b", log)
    driver._resources(meta, log)
    (dest / "manifest.json").write_text(json.dumps(meta))
    (dest / "OK").touch()


def stress(w):
    compile_one(w)
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    e = setup(ds, "external", "L0", "watchdog", 1)
    kernel = e.artifact.manifest["kernels"][0]
    assert kernel["workers"] <= len(state)
    e._table[-8:].copy_(
        torch.tensor(list(struct.pack("Q", device.value)), device="cuda", dtype=torch.uint8)
    )
    data = tensor(ds.job(131, "uniform")[0]["data"])
    original = data["ids"].clone()
    valid = torch.tensor([131], device="cuda", dtype=torch.int32)

    def call():
        return e.forward_routed(0, data["x"], data["ids"], data["weights"], valid)

    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = call()
    stats = []
    weights = tensor(ds.state(0))
    for i in range(64):
        n = [131, 1, 73, 0, 99, 128, 3, 64][i % 8]
        data["ids"].copy_(original)
        if (i // 8) % 4 == 0:
            data["ids"].fill_(-1)
        elif (i // 8) % 4 == 1:
            data["ids"].fill_(0)
        elif (i // 8) % 4 == 2:
            data["ids"][::2, ::2] = -1
        valid.fill_(n)
        graph.replay()
        torch.cuda.synchronize()
        workers = state[: kernel["workers"]].copy()
        assert np.all(workers[:, 31] == 1) and np.all(workers[:, 0] % 2 == 0)
        assert np.all(workers[:, 4] == workers[:, 5]) and np.all(workers[:, 6] == workers[:, 7])
        assert np.all(workers[:, 6] == workers[:, 8])
        assert np.all(workers[:, 1] == workers[0, 1])
        if n:
            admit(e, {k: v[:n] for k, v in data.items()}, output[:n], ds, weights)
        assert not output[n:].count_nonzero().item()
        stats.append(
            dict(
                valid=n,
                epoch=int(workers[0, 1]),
                issued=int(workers[:, 4].sum()),
                sample=workers[workers[:, 4].argmax()].tolist(),
            )
        )
    assert [x["epoch"] for x in stats] == list(range(2, 66))
    return dict(w=w, kernel=kernel, rows=stats)


folder = Path(os.environ["OUT"])
state = np.memmap(folder / "status.bin", mode="r+", dtype=np.uint32, shape=(1024, 32))
env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
rt = ct.CDLL("libcudart.so")
host = ct.c_void_p(state.ctypes.data)
device = ct.c_void_p()
assert rt.cudaHostRegister(host, ct.c_size_t(state.nbytes), 2) == 0
try:
    assert rt.cudaHostGetDevicePointer(ct.byref(device), host, 0) == 0
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        tests = [stress(w) for w in ["W1", "W5"]]
    (folder / "watchdog.json").write_text(json.dumps(dict(stamp=stamp, tests=tests)))
finally:
    assert rt.cudaHostUnregister(host) == 0
