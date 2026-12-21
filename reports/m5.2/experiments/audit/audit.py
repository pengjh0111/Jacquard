"""Compare the production assembly after deleting disabled observer branches."""

import gzip
import json
import os
import re
import subprocess
from pathlib import Path

from jacquard.driver import _toolchain, package_dir
from jacquard.spec import calibration_key
from jqbench import env

root = Path(os.environ["JQ_DIAG"])
out = root / "audit"
out.mkdir(exist_ok=True)
pkg = package_dir()
stamp = env.git_state()
stamp.update(command="bash reports/m5.2/experiments/audit/run.sh")


def strip(src, dest):
    # Preserve line numbers for -lineinfo and startup diagnostics.
    depth = 0
    keep = []
    for line in src.read_text().splitlines():
        if not depth and line.strip() in ("#ifdef JQ_KERNEL_TRACE", "#ifdef JQ_KERNEL_TIMING"):
            depth = 1
        elif not depth:
            keep.append(line)
            continue
        elif line.strip().startswith("#if"):
            depth += 1
        elif line.strip().startswith("#endif"):
            depth -= 1
        elif depth == 1 and line.strip() == "#else":
            depth = 0
            # The else branch belongs to production. Keep the preprocessor pair.
            keep.append("#if 1")
            continue
        keep.append("")
    assert depth == 0
    dest.write_text("\n".join(keep) + "\n")


def sass(cubin):
    text = subprocess.check_output(["cuobjdump", "-sass", str(cubin)], text=True)
    return [s.strip() for s in text.splitlines() if re.match(r"\s*(/\*|Function :)", s)]


for src in (pkg / "include/jq").rglob("*"):
    if src.is_file():
        dest = out / "clean" / src.relative_to(pkg / "include")
        dest.parent.mkdir(exist_ok=True, parents=True)
        strip(src, dest)
results = []
for label in ("L0", "mixed", "pair32"):
    src = root / "art/W1/external" / label / "prod"
    if not (src / "OK").exists():
        continue
    work = out / label
    work.mkdir(exist_ok=True)
    meta = json.loads((src / "device.json").read_text())
    key = pkg / "data/calibration" / (calibration_key(meta) + ".json")
    args = [
        pkg / "bin/jq-compile",
        src / "input.mlir",
        "--target",
        pkg / "targets/sm90a.yaml",
        "--device",
        src / "device.json",
        "--policy",
        src / "policy.yaml",
        "--calibration",
        key,
        "--ops",
        pkg / "data/ops.json",
        "--probes",
        src / "probes.json",
        "--schedule",
        src / "schedule.json",
        "--out-dir",
        work,
        "--dump-ir",
    ]
    subprocess.run(args, check=True)
    dump = {p.name: p.read_text() for p in sorted((work / "ir").glob("*.mlir"))}
    for _name, s in dump.items():
        if "jq_warp.pool " in s:
            path = work / "bad.mlir"
            path.write_text(s.replace("phase 0", "phase 1"))
            res = subprocess.run(
                ["build/compiler/tools/jq-opt/jq-opt", path], capture_output=True, text=True
            )
            assert res.returncode != 0 and "invalid initial phase" in res.stderr
            error = res.stderr.splitlines()[0]
            break
    clean = work / "clean"
    clean.mkdir(exist_ok=True)
    strip(work / "kernel.cu", clean / "kernel.cu")
    flags = _toolchain("sm_90a", [])
    flags.insert(-1, "-I" + str(out / "clean"))
    subprocess.run([*flags, "-o", clean / "kernel.cubin", clean / "kernel.cu"], check=True)
    a = sass(src / "kernel.cubin")
    b = sass(clean / "kernel.cubin")
    assert a and a == b
    print(label, len(a), error, flush=True)
    results.append(
        dict(
            stamp=stamp,
            label=label,
            device=meta,
            sass_equal=a == b,
            lines=len(a),
            rejected=error,
            dump=dump,
            generated=(work / "kernel.cu").read_text(),
        )
    )
with gzip.open(root / "audit.jsonl.gz", "wt") as f:
    for r in results:
        print(json.dumps(r), file=f)
