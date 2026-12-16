"""Exercise the public schedule contract on the small compiler target."""

import json
import subprocess
import sys
from pathlib import Path

root, inputs, target, policy, ops, calibration = map(Path, sys.argv[1:])
root.mkdir(exist_ok=True)


def compile_case(case: str, data: dict | None = None, error: str | None = None) -> dict:
    out = root / case
    cmd = [
        "jq-compile",
        str(inputs / "internal.mlir"),
        "--device",
        str(inputs / "device_cc90_4sm.json"),
        "--calibration",
        str(calibration),
        "--target",
        str(target),
        "--policy",
        str(policy),
        "--ops",
        str(ops),
        "--out-dir",
        str(out),
        "--chooser",
        "rule",
    ]
    if data is not None:
        path = root / f"{case}.json"
        path.write_text(json.dumps(data))
        cmd.extend(["--schedule", str(path)])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if error:
        assert proc.returncode == 1 and error in proc.stderr, (case, proc.stderr)
        return {}
    assert proc.returncode == 0, proc.stderr
    return json.loads((out / "schedule.json").read_text())


base = compile_case("base")
assert base == compile_case("roundtrip", base)
for file in ("kernel.cu", "manifest.json", "schedule.json", "runtime.bin"):
    assert (root / "base" / file).read_bytes() == (root / "roundtrip" / file).read_bytes()
# Only extreme dispatch overhead should outweigh the synthetic padding savings.
original = calibration
prices = json.loads(original.read_text())
prices["groups"]["dispatch"]["entry"]["values"][-1] = 1000000
calibration = root / "large-dispatch.json"
calibration.write_text(json.dumps(prices))
smaller = compile_case("trim")
assert base["buckets"]["256"]["compile"]["kernel"]["widths"] == [8, 16, 32, 64, 128, 256]
assert smaller["buckets"]["256"]["compile"]["kernel"]["widths"] == [8, 256]
assert base == compile_case("forced", base)
calibration = original
edit = compile_case(
    "override",
    {
        "all": {"runtime": {"blocks": "fit", "snap": {"global": 0.3}}},
        "buckets": {"1": {"runtime": {"blocks": "uniform"}}},
    },
)
assert edit["buckets"]["1"]["runtime"]["blocks"] == "uniform"
assert edit["buckets"]["256"]["runtime"]["blocks"] == "fit"
for field, value in [
    ("groups", 0),
    ("states", 0),
    ("registers.compute", 183),
    ("pair", 3),
    ("depth", 1),
    ("page_k", 63),
    ("mma_inflight", 3),
    ("act.depth", 1),
    ("act.warps", 3),
    ("widths", [8, 8]),
    ("cluster", 0),
    ("pdl", 1),
    ("missing", 2),
]:
    nested = value
    for name in reversed(field.split(".")):
        nested = {name: nested}
    compile_case(
        field,
        {"buckets": {"1": {"compile": {"kernel": nested}}}},
        "buckets.1.compile.kernel." + field.split(".compute")[0],
    )
for name, value, path in [
    ("unknown", {"buckets": {"77": {}}}, "buckets.77"),
    ("stale", {"buckets": {"1": {"derived": {}}}}, "buckets.1.derived"),
    ("device", {"device": "different"}, "device"),
    ("spec", {"spec": "different"}, "spec"),
    ("version", {"schema": 2}, "schema"),
    (
        "combine",
        {"all": {"compile": {"combine": {"tokens": 0}}}},
        "buckets.1.compile.combine.tokens",
    ),
    ("snap", {"all": {"runtime": {"snap": {"cta": 2}}}}, "all.runtime.snap.cta"),
    ("rank", {"all": {"runtime": {"expert_order": "unstable"}}}, "all.runtime.expert_order"),
]:
    compile_case(name, value, path)

for key, values in [
    ("costs", [1]),
    ("static_load", [0]),
    ("costs", [0] * 11),
    ("costs", [2**32 - 1] * 11),
]:
    compile_case(
        "partition_" + key,
        {"buckets": {"1": {"runtime": {"partition": {key: values}}}}},
        "buckets.1.runtime.partition." + key,
    )

for placement in ("packed", "lpt"):
    resolved = compile_case(
        placement, {"all": {"compile": {"static": {"placement": placement, "workers": 2}}}}
    )
    owners = resolved["buckets"]["256"]["derived"]["static_owners"]
    assert set(owners) == {0, 1}
    explicit = compile_case(
        "explicit_" + placement,
        {
            "buckets": {
                "256": {"compile": {"static": {"placement": "explicit", "explicit": owners}}}
            }
        },
    )
    assert explicit["buckets"]["256"]["derived"]["static_owners"] == owners
for key, value in [
    ("static", {"workers": 0}),
    ("static", {"placement": "explicit", "explicit": [0]}),
    ("prefix", {"assignment": [0]}),
]:
    compile_case(
        "invalid_" + key, {"buckets": {"1": {"compile": {key: value}}}}, "buckets.1.compile." + key
    )
for key, value in [("lookahead", 2), ("phi", {"w13": 1}), ("phi", {"w2": 0.25})]:
    compile_case(
        "claim_" + key,
        {"buckets": {"1": {"runtime": {"claims": {key: value}}}}},
        "buckets.1.runtime.claims." + key,
    )
schema = json.loads(subprocess.check_output(["jq-compile", "--print-schedule-schema"]))
docs = (Path(__file__).resolve().parents[3] / "docs/schedule.md").read_text()
assert {field["name"] for field in schema["fields"]} == {
    line.split("`")[1] for line in docs.splitlines() if line.startswith("| `")
}

cmd = ["jq-compile", "--runtime-only", "--out-dir", str(root / "base"), "--schedule"]
subprocess.run([*cmd, str(root / "override.json")], check=True)
for name in ("runtime.bin", "kernel.cu", "schedule.json"):
    assert (root / "base" / name).read_bytes() == (root / "override" / name).read_bytes(), name
mismatch = subprocess.run([*cmd, str(root / "depth.json")], capture_output=True, text=True)
assert mismatch.returncode == 1 and "buckets.1.compile" in mismatch.stderr

partition = {"rule": "cost", "static_load": "derived"}
patch = {"all": {"runtime": {"order": "merged", "partition": partition}}}
cost = compile_case("cost", patch)
for entry in cost["buckets"].values():
    layout = entry["derived"]
    scale = layout["cost_unit_ns"]
    assert scale >= 1
    assert layout["static_load"] == [
        (max(work, layout["ready_ns"][3]) + scale - 1) // scale for work in layout["static_work"]
    ]
    assert layout["costs"] == [(ns + scale - 1) // scale for ns in layout["charges_ns"]]
zero = [0] * len(cost["buckets"]["1"]["derived"]["static_load"])
forced = compile_case(
    "zeros", {"buckets": {"1": {"runtime": {"partition": {"static_load": zero}}}}}
)
assert forced["buckets"]["1"]["derived"]["static_load"] == zero
subprocess.run(
    [
        "jq-compile",
        "--runtime-only",
        "--out-dir",
        str(root / "zeros"),
        "--schedule",
        str(root / "cost.json"),
    ],
    check=True,
)
for name in ("runtime.bin", "schedule.json"):
    assert (root / "cost" / name).read_bytes() == (root / "zeros" / name).read_bytes()
