"""Check the native compiler, ten snapshots and SASS on both sides of A33."""

import gzip
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from jacquard.driver import package_dir
from jacquard.spec import calibration_key
from jqbench import env

pkg = package_dir()
out = Path(os.environ["JQ_DIAG"])
stamp = env.git_state()
stamp.update(command="bash reports/m5.3/experiments/heddle/run.sh " + sys.argv[1])
assert not stamp["dirty"]
after = sys.argv[1] == "after"
mapping = {
    "jq_graph": "dynamic_graph",
    "jq_tile": "tileview",
    "jq_warp": "warp",
    "jq_sched": "execplan",
}


def norm(text):
    for a, b in mapping.items():
        text = text.replace(a, b)
    return text.replace(str(pkg), "$PKG").replace(str(out), "$OUT")


def sass(path):
    text = subprocess.check_output(["cuobjdump", "-sass", str(path)], text=True)
    return [s.strip() for s in text.splitlines() if re.match(r"\s*(/\*|Function :)", s)]


registry = (pkg / "data/ops.json").read_text()
if after:
    assert not any(key in registry for key in mapping)
    for path in (pkg / "include/jq").rglob("*"):
        if path.is_file():
            assert norm(path.read_text()) == path.read_text(), path
snapshot = {}
rows = []
for src in sorted((out / "art").glob("W?/*/L0/prod")):
    w, mode = src.parts[-4:-2]
    dest = out / "dump" / w / mode
    key = calibration_key(json.loads((src / "device.json").read_text()))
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
        pkg / "data/calibration" / (key + ".json"),
        "--ops",
        pkg / "data/ops.json",
        "--probes",
        src / "probes.json",
        "--schedule",
        src / "overrides.json",
        "--out-dir",
        dest,
        "--dump-ir",
    ]
    subprocess.run(args, check=True)
    files = sorted((dest / "ir").glob("*.mlir"))
    assert len(files) == 10
    files.extend(
        src / name
        for name in [
            "input.mlir",
            "kernel.cu",
            "schedule.json",
            "compile_report.json",
            "manifest.json",
        ]
    )
    entry = {p.name: norm(p.read_text()) for p in files}
    entry.update(
        device_table=(src / "runtime.bin").read_bytes().hex(), sass=sass(src / "kernel.cubin")
    )
    snapshot[w + mode] = entry
    m = json.loads(entry["manifest.json"])
    rows.append(
        dict(
            w=w,
            mode=mode,
            resources=m["kernels"][0]["resources"],
            smem=m["kernels"][0]["smem_bytes"],
            sass_lines=len(entry["sass"]),
            snapshots=10,
        )
    )
assert len(rows) == 10
if after:
    with gzip.open(Path(os.environ["PREVIOUS"]) / "normalized.gz", "rt") as f:
        old = json.load(f)
    for k, entry in snapshot.items():
        for n, value in entry.items():
            assert value == old[k][n], (k, n)
else:
    with gzip.open(out / "normalized.gz", "wt", compresslevel=1) as f:
        json.dump(snapshot, f)
result = dict(
    stamp=stamp, entries=rows, registry_keys=[x["implements"] for x in json.loads(registry)["ops"]]
)
(out / "heddle.json").write_text(json.dumps(result, indent=2))
