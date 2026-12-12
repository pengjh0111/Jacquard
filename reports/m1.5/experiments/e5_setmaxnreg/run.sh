#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=bench python - "$0" <<'PY'
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import json
from jqbench.latency import start, write

device = int(os.getenv("JQ_BENCH_DEVICE", "0"))
result = start(device)
driver = Path(sys.argv[1])
result["stamp"]["command"] = shlex.join(["bash", str(driver)])
out = Path("reports/m1.5/results/e5_setmaxnreg.json")
out.parent.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(dir=out.parent) as tmp:
    binary = str(Path(tmp) / "switch")
    command = [
        "nvcc", "-std=c++17", "-arch=sm_90a", "-O3", "-Xptxas", "-v",
        str(driver.with_name("switch.cu")), "-o", binary,
    ]
    build = subprocess.run(command, text=True, stderr=subprocess.PIPE)
    print(build.stderr, file=sys.stderr)
    build.check_returncode()
    result["ptxas"] = build.stderr.splitlines()
    sass = subprocess.check_output(["cuobjdump", "-sass", binary], text=True)
    functions = {}
    for section in sass.split("Function :")[1:]:
        name = section.split()[0]
        if name.startswith("_Z6phases"):
            functions[name] = section.count("USETMAXREG")
    result["sass_counts"] = functions
    lines = subprocess.check_output([binary, str(device)], text=True).splitlines()
    rows = [json.loads(line) for line in lines]
    for row in rows:
        version = row["version"]
        name = next(x for x in functions if f"ILi{version}ELb1E" in x)
        row["expected_instructions"] = 6 if version == 1 else 9
        row["instructions"] = functions[name]
        spills = re.search(
            rf"Function properties for {name}\s+\d+ bytes stack frame, "
            r"(\d+) bytes spill stores, (\d+) bytes spill loads",
            build.stderr,
        )
        row["spill_store_bytes"], row["spill_load_bytes"] = map(int, spills.groups())
result["rows"] = rows
write(out, result)
PY
