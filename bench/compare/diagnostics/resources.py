"""Read the compiled entry, including physical use at a common register ceiling."""

import ctypes as ct
import re
import subprocess
from collections import Counter
from functools import lru_cache
from pathlib import Path

from compare.observations import sha


def assemble(driver, directory: Path, arch: str, options: list[str], ceiling: int) -> str:
    """Change one PTX resource directive. Keep maxntid and every instruction."""
    tools = driver._toolchain(arch, options)
    tools[tools.index("-cubin")] = "-ptx"
    ptx = directory / "kernel.ptx"
    driver._run([*tools, "-o", str(ptx), str(directory / "kernel.cu")])
    code, count = re.subn(r"(?m)^\.minnctapersm 1$", f".maxnreg {ceiling}", ptx.read_text())
    if count != 1 or code.count(".maxnreg ") != 1:
        raise ValueError("expected a single one-CTA launch bound")
    ptx.write_text(code)
    assembler = Path(tools[0]).with_name("ptxas")
    return driver._run(
        [str(assembler), "-v", f"-arch={arch}", str(ptx), "-o", str(directory / "kernel.cubin")]
    )


@lru_cache(maxsize=48)
def inspect(directory: Path, name: str, threads: int, dynamic: int) -> dict:
    """Query the same loadable image used by Engine, outside the timed graph."""
    library = ct.CDLL("libcuda.so.1")
    module, fn = ct.c_void_p(), ct.c_void_p()
    binary = directory / "kernel.cubin"

    def call(api, *args):
        status = getattr(library, api)(*args)
        if status != 0:
            raise RuntimeError(f"resource query {api} failed with {status}")

    call("cuModuleLoad", ct.byref(module), bytes(binary))
    try:
        call("cuModuleGetFunction", ct.byref(fn), module, name.encode())
        call("cuFuncSetAttribute", fn, 8, dynamic)
        values = {}
        for field, attr in (("static", 1), ("local", 3), ("registers", 4)):
            value = ct.c_int()
            call("cuFuncGetAttribute", ct.byref(value), attr, fn)
            values[field] = value.value
        active = ct.c_int()
        call(
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
            ct.byref(active),
            fn,
            threads,
            ct.c_size_t(dynamic),
        )
        values.update(dynamic=dynamic, active=active.value)
    finally:
        call("cuModuleUnload", module)
    sass = subprocess.check_output(["cuobjdump", "-sass", str(binary)])
    instructions = Counter(re.findall(rb"/\*[0-9a-f]+\*/\s+(?:@!?\w+\s+)?([A-Z]\w*)", sass))
    log = (directory / "ptxas.log").read_text()
    barrier = re.search(r"Used \d+ registers, used (\d+) barriers", log)
    if not instructions or not barrier or active.value < 1:
        raise ValueError(f"{name}: no SASS, barriers or resident block")
    return dict(
        **values,
        barriers=int(barrier[1]),
        cubin_bytes=binary.stat().st_size,
        sass=sha(sass),
        instructions={k.decode(): v for k, v in instructions.items()},
    )
