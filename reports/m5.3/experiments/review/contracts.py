"""Replay native compiler stages. Never launch a mutated artifact."""

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import jacquard.driver as driver

pkg = driver.package_dir()
source = Path(os.environ["JQ_DIAG"]) / "art"
fields = ("kernel.cu", "runtime.bin", "schedule.json", "manifest.json")
stages = ("--jq-tile-to-warp", "--jq-warp-workers", "--jq-warp-to-sched")
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
dirty = bool(subprocess.check_output(["git", "status", "--porcelain"]))
assert commit.startswith("20b3dfd") and not dirty
result = dict(
    commit=commit,
    dirty=dirty,
    matching_defaults=[],
    command="bash reports/m5.3/experiments/review/run.sh contracts",
    cases={},
)
cases = result["cases"]


def call(args):
    return subprocess.run([str(x) for x in args], capture_output=True, text=True)


def record(name, proc, dst, ref, **info):
    assert proc.returncode in (0, 1), (name, proc.returncode, proc.stderr[:300])
    row = dict(accepted=not proc.returncode, **info)
    if proc.returncode:
        lines = proc.stderr.splitlines()
        row["reason"] = next(
            (line.split("error: ", 1)[-1] for line in lines if "error: " in line),
            lines[0],
        )[:255]
    else:
        outputs = fields[1:3] if info.get("runtime") else fields
        row["changed"] = [k for k in outputs if (ref / k).read_bytes() != (dst / k).read_bytes()]
    cases[name] = row


def compile_case(folder, opts=None):
    folder.mkdir(parents=True, exist_ok=True)
    args = [
        pkg / "bin/jq-compile",
        x / "input.mlir",
        "--target",
        pkg / "targets/sm90a.yaml",
        "--device",
        x / "device.json",
        "--policy",
        x / "policy.yaml",
        "--calibration",
        cal,
        "--ops",
        pkg / "data/ops.json",
        "--probes",
        x / "probes.json",
        "--out-dir",
        folder,
        "--dump-ir",
    ]
    if opts:
        path = folder / "overrides.json"
        path.write_text(json.dumps(opts))
        args += ["--schedule", path]
    return call(args)


def mutate(name, stage, before, after):
    text = next((base / "ir").glob(f"{stage:02d}-*.mlir")).read_text()
    new, n = re.subn(before, lambda _: after, text, count=1, flags=re.MULTILINE)
    assert n and new != text, name
    dst = root / name
    dst.mkdir()
    src = dst / "in.mlir"
    src.write_text(new)
    proc = call(
        [
            pkg / "bin/jq-opt",
            src,
            *stages[stage - 7 :],
            f"--jq-emit-cuda=out-dir={dst}",
            "-o",
            dst / "out.mlir",
        ]
    )
    record(name, proc, dst, base, stage=stage, remove=before, insert=after)
    if name == "wrong_weight_layout" and not proc.returncode:

        def group(path):
            return next(
                w["group"]
                for w in json.loads((path / "manifest.json").read_text())["weights"]
                if w["name"] == "w13"
            )

        cases[name]["manifest_groups"] = [group(path) for path in [base, dst]]


def patch(name, opts, runtime=False):
    dst = root / name
    if runtime:
        dst.mkdir()
        shutil.copyfile(base / "schedule.json", dst / "schedule.json")
        update = dst / "patch.json"
        update.write_text(json.dumps(opts))
        proc = call(
            [
                pkg / "bin/jq-compile",
                "--runtime-only",
                "--out-dir",
                dst,
                "--schedule",
                update,
            ]
        )
    else:
        proc = compile_case(dst, opts)
    record(name, proc, dst, base, patch=opts, runtime=runtime)
    if not proc.returncode:
        new = json.loads((dst / "schedule.json").read_text())["runtime"]["tables"]
        old = json.loads((base / "schedule.json").read_text())["runtime"]["tables"]
        cases[name]["table_deltas"] = [k for k in old if new[k] != old[k]]


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for w, mode in [(f"W{i}", m) for i in range(1, 6) for m in ["internal", "external"]]:
        x = source / w / mode / "L0/prod"
        base = root / w / mode
        cal = (
            pkg
            / "data/calibration"
            / (driver.calibration_key(json.loads((x / "device.json").read_text())) + ".json")
        )
        proc = compile_case(base)
        assert not proc.returncode, proc.stderr[:200]
        for k in fields[:3]:
            assert (x / k).read_bytes() == (base / k).read_bytes(), (w, k)
        result["matching_defaults"].append([w, mode])
        if (w, mode) == ("W2", "internal"):
            forced = {"runtime": {"tables": {"feed": ["self"] * 5}}}
            for runtime in [False, True]:
                patch(
                    "provider_runtime" if runtime else "provider_compile",
                    forced,
                    runtime,
                )
            fragments = json.loads(cal.read_text())["groups"]["fragment"]
            t = json.loads((base / "schedule.json").read_text())["runtime"]["tables"]
            result["w2_provider"] = {
                "services": {
                    k: fragments.get(k)
                    for k in ("64_2_2_128_1_1_0_1_0_1", "64_2_2_128_1_1_0_1_1_1")
                },
                "feed": t["feed"],
                "packed_price": t["up_source_cost"][-2],
            }
        if (w, mode) == ("W5", "internal"):
            for goal in ("shared_rows", "valid_tokens", "router_units"):
                mutate("drop_" + goal, 7, r"^ +tileview\.dep .* goal " + goal + "$", "")
            mutate("select_k", 7, "@topk_w k 6 score", "@topk_w k 5 score")
            mutate("omit_shared", 7, " shared @shared_out ->", " ->")
            continue
        if (w, mode) != ("W1", "external"):
            continue
        mutate("drop_hidden", 7, r"^ +tileview\.dep .* goal expert_rows .*$", "")
        mutate("drop_slots", 7, r"^ +tileview\.dep .* goal valid_pairs$", "")
        mutate("drop_slot_domain", 7, r"^ +tileview\.dep @plan -> @down .*$", "")
        mutate("wrong_map", 7, "grouped, read, 1, 0, 768", "dense, read, 1, 0, 768")
        mutate("wrong_input", 7, "@up @w13, @x ->", "@up @w13, @out ->")
        mutate("slot_domain", 7, r"@slots slots \[pairs,", "@slots slots [tokens,")
        mutate(
            "x_type",
            7,
            r"@x input abi\(x\) \[tokens, 2048\] bf16",
            "@x input abi(x) [tokens, 2048] f16",
        )
        mutate(
            "hidden_type",
            7,
            r"@hidden h \[pairs, 768\] bf16",
            "@hidden h [pairs, 768] f16",
        )
        mutate("wrong_ids", 7, r"@merge @slots, @topk_ids", "@merge @slots, @topk_w")
        mutate("wrong_reduction", 7, "reduce_slots, ordered", "reduce_slots, exclusive")
        mutate("missing_line", 7, r"lines \[@up, @down\]", "lines [@up]")
        mutate("wrong_weight_layout", 7, "gate_up_interleave, 8", "gate_up_interleave, 4")
        mutate("bad_stride", 7, "record_stride = 8192", "record_stride = 1024")
        mutate("bad_after", 8, r"after \[@routed_w13\]", "after []")
        mutate("split_pointer", 8, r"split [0-9]+ snap", "split 0 snap")
        mutate(
            "mode_eligibility",
            8,
            r"allowed \[\[@chain0, @chain1, @chain2, @chain3, @chain4, ",
            "allowed [[",
        )
        mutate("bad_barrier", 8, "full 33 empty 8", "full 32 empty 8")
        mutate("bad_phase", 8, "empty 8 phase 0", "empty 8 phase 1")
        mutate(
            "warp_dtype",
            8,
            r'@chain4 chain (?:[^\n]*?)T = "bf16"',
            "@chain4 chain warpgroup regs 64 smem 0 impl @mma_step cost 4 "
            'params {M = 64 : i64, N = 128 : i64, S = 1 : i64, T = "f16"',
        )
        mutate("missing_feed_opcode", 9, r"^ +warp\.opcode .* worktype @feed5$", "")
        mutate("missing_chain_opcode", 9, r"^ +warp\.opcode .* worktype @chain4$", "")
        mutate(
            "wrong_dispatch",
            10,
            r"#execplan<dispatch direct>",
            "#execplan<dispatch queue>",
        )
        mutate("wrong_bands", 10, "attributes {bands = 24", "attributes {bands = 0")
        mutate("feed_pointer", 10, "feed_offset = 50725", "feed_offset = 0")
        for key, update in [
            ("old", {"schema": 6}),
            ("unknown", {"compile": {"dispatch": "other"}}),
            ("migrate", {"runtime": {"ablation": {"migrate": True}}}),
            (
                "invalid_override",
                {"runtime": {"ablation": {"strategy": "unsupported"}}},
            ),
            ("missing_prime", {"runtime": {"pool": {"preissue": {"depth": 2}}}}),
            (
                "zero_packed",
                {
                    "runtime": {
                        "ablation": {"strategy": "packed"},
                        "tables": {"up_source_cost": [0] * 10},
                    }
                },
            ),
        ]:
            patch(key, update)
            patch("update_" + key, update, True)
        params = json.loads(cal.read_text())["groups"]["fragment"]
        result["prime_keys"] = {
            k: params.get(k) for k in ["64_3_1_128_1_1_0_1_0_1", "64_3_2_128_1_1_0_1_0_1"]
        }
print(json.dumps(result, indent=2))
