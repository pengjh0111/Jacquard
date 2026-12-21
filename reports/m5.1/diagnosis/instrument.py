"""Assemble measurement variants from the corresponding emitted CUDA sources."""

import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jacquard.driver as drv

from build import HERE, load, path

SRC = HERE.parents[2]


def assemble(job):
    w, m, n, kind = job
    base = "trace" if kind.endswith("trace") else "prod"
    a = path(w, m, n, base)
    dest = path(*job)
    if not (a / "OK").exists() or (dest / "OK").exists():
        return
    try:
        shutil.copytree(a, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
        src = (a / "kernel.cu").read_text()
        opts = ["-DJQ_KERNEL_TRACE"] if base == "trace" else []
        lib = SRC / "lib"
        if "time" in kind or "repeat" in kind or kind == "compare":
            header = (SRC / "compiler/lib/Emit/WorkerLoop.h").read_text()
            first, second = re.findall(r'R"cuda\((.*?)\)cuda"', header, re.S)
            name = load(a).manifest["kernels"][0]["name"]
            src = src[: src.index("struct LeaseLog {")].rstrip() + "\n" + first + name + second
            if kind != "compare":
                opts.append("-DJQ_KERNEL_TIMING")
            if "repeat" in kind:
                opts.append("-DJQ_REPEAT_BOOTSTRAP")
        if kind == "directtime":
            # Direct publication uses one lane per frame. Warp one has
            # finished its prime and waits at the next CTA barrier.
            lib = dest / "lib"
            shutil.copytree(SRC / "lib", lib, dirs_exist_ok=True)
            clock = lib / "jq/common/timing.cuh"
            code = clock.read_text().replace("Stream &stream()", "Stream &stream(int extra=0)")
            code = code.replace(
                "streams[threadIdx.x / warpSize]", "streams[threadIdx.x / warpSize + extra]"
            )
            code = code.replace(
                "if (!(threadIdx.x % warpSize)) {\n    auto &s = stream();",
                "bool second = threadIdx.x == 1 && (code == 57 || code == 58);\n"
                "  if (!(threadIdx.x % warpSize) || second) {\n"
                "    auto &s = stream(second);",
            )
            assert "stream(second)" in code
            clock.write_text(code)
        if kind.startswith("P1"):
            src = src.replace(
                "context.scan=scan;",
                "auto lookahead=rt[C::delay];context.scan=lookahead?lookahead:scan;",
            )
        if kind.startswith("P5"):
            src = re.sub("case (?!130:).*?break;\n", "", src)
        if kind.startswith(("P3", "P4")):
            patch = next((HERE / "patches").glob(kind[:2] + "-*.patch"))
            lib = dest / "lib"
            shutil.copytree(Path("lib"), lib, dirs_exist_ok=True)
            subprocess.run(["git", "apply", patch], cwd=dest, check=True)
            if kind.startswith("P4"):
                d = int(kind[3])
                # D+1 counts are compile-time guards. ExpertStorage uses D slots.
                for field, value in [
                    ("depth", d),
                    ("reserve", d),
                    ("reserveAct", d),
                    ("slots", d + 1),
                    ("actSlots", d + 1),
                    ("unitBytes", 4096),
                ]:
                    src = re.sub("int " + field + r"=\d+;", f"int {field}={value};", src)
                if d == 4:
                    src = re.sub(
                        r"int smem=\d+;", f"int smem={load(a).schedule['limits']['smem']};", src
                    )
        (dest / "kernel.cu").write_text(src)
        manifest = load(a).manifest
        if kind == "P4d4":
            manifest["kernels"][0]["smem_bytes"] = load(a).schedule["limits"]["smem"]
        cmd = drv._toolchain(manifest["target"]["nvcc_arch"], opts)
        cmd.insert(1, "-I" + str(lib))
        log = drv._run([*cmd, "-o", str(dest / "kernel.cubin"), str(dest / "kernel.cu")])
        (dest / "ptxas.log").write_text(log)
        drv._resources(manifest, log)
        r = manifest["kernels"][0]["resources"]
        assert not re.search(r"\bC75(?:07|08|09|10)\b", log), log
        if not opts:
            assert not any(v for k, v in r.items() if k != "registers") and "C7515" not in log, log
        (dest / "manifest.json").write_text(json.dumps(manifest))
        (dest / "OK").touch()
        print(*job, r, flush=True)
    except Exception as exc:
        (dest / "error").write_text(str(exc))
        print(*job, "FAIL", str(exc)[:500], flush=True)


if __name__ == "__main__":
    import itertools

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(assemble, itertools.product(*(i.split(",") for i in sys.argv[1:]))))
