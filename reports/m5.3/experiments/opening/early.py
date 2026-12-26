"""Try one ready, owned descriptor before packing. Leave all later retries in place."""

import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from jacquard import driver
from jqbench import env

import build


def compile_one(key):
    w, m = key
    src = build.path(w, m, "F1")
    dest = build.path(w, m, "F1-early")
    if (dest / "OK").exists():
        return
    shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
    h = Path("jq/l2/ctrl/expert.cuh")
    lib = dest / "include"
    text = (driver.package_dir() / "include" / h).read_text()
    pos = text.index("  template <class Log> __device__ void launch(Log log)")
    end = text.index("    unsigned count = context.successors", pos)
    attach = text[pos:end].replace("void launch", "void early")
    text = (
        text[:pos]
        + attach
        + """    if (!d.tail && context.successors) direct(1,log);
  }
  template <class Log> __device__ void launch(Log log) {
    auto &d = sm.dispatch;
"""
        + text[end:]
    )
    (lib / h).parent.mkdir(parents=True, exist_ok=True)
    (lib / h).write_text(text)
    code = (src / "kernel.cu").read_text()
    call = "  packSelected(boot,"
    assert code.count(call) == 1
    (dest / "kernel.cu").write_text(
        code.replace(call, "  if(blockIdx.x<C::workers)executor.early(log);\n" + call)
    )
    meta = build.load(src).manifest
    cmd = driver._toolchain(meta["target"]["nvcc_arch"], [])
    cmd.insert(1, "-I" + str(lib))
    log = driver._run([*cmd, "-o", str(dest / "kernel.cubin"), str(dest / "kernel.cu")])
    assert not re.search(r"\bC75(?:07|08|09|10|15)\b", log)
    driver._resources(meta, log)
    (dest / "manifest.json").write_text(json.dumps(meta))
    (dest / "OK").touch()
    print(w, m, meta["kernels"][0]["resources"], flush=True)


assert not env.git_state()["dirty"]
with ThreadPoolExecutor(6) as pool:
    list(
        pool.map(
            compile_one, [(w, m) for w in ("W1", "W4", "W5") for m in ("internal", "external")]
        )
    )
