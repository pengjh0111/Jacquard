"""Scan the installed sources and compare final native machine-code resources."""

import json
import os
import re
import subprocess
from pathlib import Path

from jacquard.driver import package_dir
from jqbench import env

from build import ROOT

stamp = env.git_state()
stamp["command"] = "bash reports/m5.3/experiments/audit/run.sh"
assert not stamp["dirty"]
patterns = {
    "obsolete": r"jq_(graph|tile|warp|sched)",
    "substitution": r"fallback|cublas|triton|torch[.]matmul",
    "fixtures": r"\bW[1-5]\b|H800|H100|Mixtral|qwen3",
    "launch": r"cuLaunchKernel|cudaLaunchKernel|cudaLaunchCooperativeKernel|<<<",
}
matches = {}
for key, pattern in patterns.items():
    p = subprocess.run(
        [
            "git",
            "grep",
            "-nEi",
            pattern,
            "--",
            "compiler/lib",
            "compiler/include",
            "lib/jq",
            "runtime/csrc",
            "python/jacquard",
        ],
        text=True,
        capture_output=True,
    )
    assert p.returncode in [0, 1]
    matches[key] = p.stdout.splitlines()
assert not matches["obsolete"]
pkg = package_dir()
for path in [
    pkg / "data/ops.json",
    *(pkg / "include/jq").rglob("*.h"),
    *(pkg / "include/jq").rglob("*.cuh"),
]:
    assert not re.search(patterns["obsolete"], path.read_text()), path


def extract(p):
    manifest = json.loads((p / "manifest.json").read_text())
    assert not manifest["trace"] and not manifest["debug"]
    (k,) = manifest["kernels"]
    assert k["name"] == "jq_moe"
    assert all(
        k["resources"][x] == 0 for x in ("stack_bytes", "spill_store_bytes", "spill_load_bytes")
    )
    sass = subprocess.check_output(["cuobjdump", "-sass", p / "kernel.cubin"], text=True)
    code = (p / "kernel.cu").read_text()
    constants = {k: int(v) for k, v in re.findall(r"static constexpr int (\w+)=(\d+);", code)}
    assert code.count('extern "C" __global__') == 1
    assert "Frozen" not in code and "saved->ranges" not in code
    return dict(
        kernel=k,
        workspace=manifest["workspace"]["bytes"],
        cubin_size=(p / "kernel.cubin").stat().st_size,
        config=constants,
        counts={
            key: len(re.findall(expr, sass))
            for key, expr in {
                "HMMA": r"\bHGMMA\.",
                "TMA": r"\bUTMALDG",
                "atom": r"\b(?:ATOM|RED)[.]",
                "barrier": r"\bBAR\.",
                "op": r"/\*[0-9a-f]{4,}\*/\s+[^/\s]",
            }.items()
        },
    )


items = []
for p in sorted((ROOT / "art").glob("W?/*/L0/prod")):
    w, m = p.parts[-4:-2]
    q = Path(os.environ["PREVIOUS"]) / p.relative_to(ROOT)
    new = extract(p)
    assert new["config"]["direct"] == 1 and new["config"]["bandWords"] > 0
    items.append(dict(w=w, m=m, before=extract(q), after=new))
assert len(items) == 10
(ROOT / "hotspots.json").write_text(
    json.dumps(dict(stamp=stamp, matches=matches, entries=items), indent=2)
)
