"""Independently specified suffix edits. No rejected artifact is assembled."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

from jacquard.driver import package_dir

STAGES = ("--jq-tile-to-warp", "--jq-warp-workers", "--jq-warp-to-sched")
FILES = ("runtime.bin", "kernel.cu", "schedule.json", "manifest.json")


def interventions(schedule: dict) -> dict:
    limits = schedule["limits"]
    c = schedule["compile"]
    feed = (
        12
        + c["kernel"]["threads"] // 32
        + 2 * (limits["workers"] - c["controllers"])
        + limits["max_tokens"]
        + 1
        + 6 * (limits["record_stride"] + 1) * len(c["entries"])
        + 260
    )
    items = {
        "drop_slot_domain": (
            7,
            r"^ +tileview.dep @plan -> @down .*$",
            "",
            "missing dependency local",
        ),
        "wrong_map": (
            7,
            "grouped, read, 1, 0, 768",
            "dense, read, 1, 0, 768",
            "incompatible view map",
        ),
        "wrong_input": (7, "@up @w13, @x ->", "@up @w13, @out ->", "wrong activation source"),
        "slot_domain": (
            7,
            r"@slots slots \[pairs,",
            "@slots slots [tokens,",
            "incorrect token/slot domain",
        ),
        "x_type": (
            7,
            r"(@x input abi\(x\) \[tokens, 2048\]) bf16",
            r"\1 f16",
            "operand dtype disagrees",
        ),
        "hidden_type": (
            7,
            r"(@hidden h \[pairs, 768\]) bf16",
            r"\1 f16",
            "operand dtype disagrees",
        ),
        "wrong_ids": (
            7,
            "@merge @slots, @topk_ids",
            "@merge @slots, @topk_w",
            "ordered slot reduction",
        ),
        "wrong_reduction": (
            7,
            "reduce_slots, ordered",
            "reduce_slots, exclusive",
            "ordered slot reduction",
        ),
        "missing_line": (7, r"lines \[@up, @down\]", "lines [@up]", "missing routed line"),
        "wrong_weight_layout": (
            7,
            "gate_up_interleave, 8",
            "gate_up_interleave, 4",
            "interleave group does not match",
        ),
        "bad_stride": (
            7,
            "record_stride = 8192",
            "record_stride = 1024",
            "incompatible record columns",
        ),
        "bad_after": (8, r"after \[@routed_w13\]", "after []", "missing w13 dependency"),
        "split_pointer": (8, r"split \d+ snap", "split 0 snap", "split or snap pointer"),
        "mode_eligibility": (8, r"allowed \[\[@chain0, ", "allowed [[", "inconsistent eligibility"),
        "bad_barrier": (8, "full 33 empty 8", "full 32 empty 8", "incorrect full or empty"),
        "bad_phase": (8, "empty 8 phase 0", "empty 8 phase 1", "invalid initial phase"),
        "warp_dtype": (8, '(@chain[0-9]+ chain .*?T = )"bf16"', r'\1"f16"', "warp.worktype.T"),
        "missing_feed_opcode": (
            9,
            r"^ +warp.opcode .*worktype @feed\d+$",
            "",
            "unbound feed worktype",
        ),
        "missing_chain_opcode": (
            9,
            r"^ +warp.opcode .*worktype @chain\d+$",
            "",
            "unbound chain worktype",
        ),
        "wrong_dispatch": (
            10,
            "#execplan<dispatch direct>",
            "#execplan<dispatch queue>",
            "dispatch disagrees",
        ),
        "wrong_bands": (10, "attributes {bands = 24", "attributes {bands = 0", "bands disagree"),
        "feed_pointer": (
            10,
            f"feed_offset = {feed} ",
            f"feed_offset = {feed + 1} ",
            "inconsistent feed_offset",
        ),
        "select_k": (7, "@topk_w k 6 score", "@topk_w k 5 score", "selector route bindings"),
        "omit_shared": (7, " shared @shared_out ->", " ->", "shared reduction input disagrees"),
    }
    for goal, label in (
        ("valid_pairs", "slots"),
        ("expert_rows", "hidden"),
        ("router_units", "router_units"),
        ("shared_rows", "shared_rows"),
        ("valid_tokens", "valid_tokens"),
    ):
        items["drop_" + label] = (
            7,
            rf"^ +tileview\.dep .* goal {goal}.*$",
            "",
            "missing dependency " + goal,
        )
    return items


def run(source: Path, target: Path, stage: int) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            package_dir() / "bin/jq-opt",
            source,
            *STAGES[stage - 7 :],
            f"--jq-emit-cuda=out-dir={target}",
            "-o",
            target / "out.mlir",
        ],
        text=True,
        capture_output=True,
        timeout=30,
    )


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def replay(base: Path, work: Path) -> tuple:
    work.mkdir()
    defaults = {}
    for w in range(1, 6):
        for mode in ("internal", "external"):
            name = f"W{w}-{mode}"
            real = base / name / "snapshots"
            evidence = {}
            for stage in range(1, 11):
                src = next((real / "ir").glob(f"{stage:02d}-*.mlir"))
                evidence[src.name] = sha(src)
                if stage >= 7:
                    dest = work / (name + f"-{stage}")
                    dest.mkdir()
                    run(src, dest, stage).check_returncode()
                    for f in FILES:
                        if sha(dest / f) != sha(real / f):
                            raise ValueError(f"{name} suffix {stage} changed {f}")
            defaults[name] = evidence | {f: sha(real / f) for f in FILES}
    cases = {}
    w1 = base / "W1-external" / "snapshots"
    changes = interventions(json.loads((w1 / "schedule.json").read_text()))
    for key, (stage, pattern, replacement, expected) in (changes | STORAGE_EDITS).items():
        folder = (
            base / "W5-internal" / "snapshots"
            if key in W5_EDITS
            or key
            in {
                "select_k",
                "omit_shared",
                "drop_router_units",
                "drop_shared_rows",
                "drop_valid_tokens",
            }
            else w1
        )
        src = next((folder / "ir").glob(f"{stage:02d}-*.mlir"))
        original = src.read_text()
        match = re.search(pattern, original, re.M)
        if not match or match[0] == match.expand(replacement):
            raise ValueError(f"{key}: no exact injection")
        dst = work / key
        dst.mkdir()
        new = dst / "input.mlir"
        new.write_text(
            original[: match.start()] + match.expand(replacement) + original[match.end() :]
        )
        result = run(new, dst, stage)
        diagnostic = next(
            (
                line.split("error: ", 1)[-1]
                for line in result.stderr.splitlines()
                if "error: " in line
            ),
            "",
        )
        if (
            result.returncode != 1
            or expected not in diagnostic
            or any((dst / f).exists() for f in FILES)
        ):
            raise ValueError(
                f"{key}: expected {expected}, got {result.returncode}: {result.stderr[:250]}"
            )
        cases[key] = dict(
            stage=stage,
            entry=folder.parent.name,
            exit=result.returncode,
            base=sha(src),
            mutation=sha(new),
            old=match[0],
            new=match.expand(replacement),
            expected=expected,
            observed=diagnostic,
        )
    storage = {k: cases.pop(k) for k in STORAGE_EDITS}
    return defaults, cases, storage


W5_EDITS = {
    "missing_static": (10, r"^ +warp.static_lease @static_w2 .*$", "", "missing static placement"),
    "extra_edge": (
        10,
        r"after \[@routed_w13\]",
        "after [@routed_w13, @static_w13]",
        "unsupported predecessors",
    ),
    "late_stride": (
        10,
        r"(warp.lease_line @routed_w2 .*record_stride = )\d+",
        r"\g<1>1",
        "invalid grouped record stride",
    ),
    "absent_down": (10, r"^ +warp.lease_line @routed_w2 .*$", "", "incomplete projection lines"),
    "static_count": (
        10,
        r"(placement \{workers = )\d+",
        r"\g<1>0",
        "inconsistent static placement",
    ),
    "late_bands": (
        10,
        r"(warp.lease_line @routed_w2 .*bands = )\d+",
        r"\g<1>1",
        "inconsistent routed band count",
    ),
}

STORAGE_EDITS = {
    **W5_EDITS,
    "launch_grid": (10, r"(execplan.kernel .* grid\()\d+", r"\g<1>1", "launch disagrees"),
    "signal_extent": (
        10,
        r"(execplan.events .* h = array<i64: \d+, )\d+",
        r"\g<1>1",
        'inconsistent region "h"',
    ),
    "group_extent": (
        10,
        r"(execplan.workspace .* pairs = array<i64: \d+, )\d+",
        r"\g<1>4",
        'inconsistent region "pairs"',
    ),
    "panel_extent": (
        10,
        r"(execplan.smem .* pages = array<i64: \d+, )\d+",
        r"\g<1>128",
        'inconsistent region "pages"',
    ),
    "wrong_target": (
        10,
        r'(execplan.kernel .*nvcc_arch = ")[^"]+',
        r"\g<1>bad_arch",
        "target disagrees with jq.target",
    ),
    "wrong_interval": (
        10,
        r"(execplan.kernel .*interval = array<i64: )1,",
        r"\g<1>2,",
        "interval disagrees with schedule",
    ),
    "static_policy": (
        10,
        r"placement\(round_robin\)",
        "placement(lpt)",
        "unsupported static placement",
    ),
}
