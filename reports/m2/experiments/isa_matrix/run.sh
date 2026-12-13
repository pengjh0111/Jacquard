#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=bench python - <<'PY'
import re
import subprocess as sp
import tempfile
from pathlib import Path
from probe.driver import DEVICE, save, stamp

name = "isa_matrix"
meta = stamp(name, DEVICE)
targets = sorted(set(re.findall(r"sm_\d+[af]", sp.check_output(["ptxas", "--help"], text=True))))
rows = []
for source in sorted(Path("bench/probe/isa").glob("*.ptx")):
    for arch in targets:
        with tempfile.TemporaryDirectory() as path:
            file = Path(path, source.name)
            file.write_text(source.read_text().replace(".target sm_90a", ".target "+arch))
            cmd = ["ptxas", "-arch="+arch, file.name, "-o", "probe.cubin"]
            proc = sp.run(cmd, cwd=path, text=True, stdout=sp.PIPE, stderr=sp.STDOUT)
            rows.append(dict(form=source.stem, target=arch, code=proc.returncode,
                             status="unsupported" if proc.returncode else "ok",
                             message=proc.stdout))
save(name, meta, {"ptxas":sp.check_output(["ptxas","--version"],text=True)},
     dict(targets=targets, command="ptxas -arch=<target> <form>.ptx -o probe.cubin"), rows)
PY
