"""Run an ordered grid in a single process per GPU. Keep all failures in the result."""

import atexit
import itertools
import json
import os
import shlex
import subprocess as sp
from collections.abc import Callable, Iterable
from pathlib import Path

import torch
from jqbench import env

ROOT = Path("reports/m2")
INPUT = Path(os.getenv("JQ_PROBE_INPUT", ROOT / "results"))
DEVICE = int(os.getenv("JQ_BENCH_DEVICE", "0"))
SPEC = json.loads(Path("specs/qwen3_30b_a3b.json").read_text())
METRICS = [
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "lts__t_sectors_op_read.sum",
    "lts__t_sectors_op_read_lookup_hit.sum",
    "lts__t_sectors_op_red.sum",
    "smsp__warp_issue_stalled_no_instruction_per_warp_active.pct",
]


def grid(**axes: Iterable) -> list[dict]:
    return [dict(zip(axes, values, strict=True)) for values in itertools.product(*axes.values())]


def read(name: str) -> dict:
    return json.loads((INPUT / (name + ".json")).read_text())


def snapshot(device: int) -> dict:
    state = env.gpu_state(device)
    fields = "clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active"
    state.update(zip(fields.split(","), env._query(device, fields)[0], strict=True))
    return state


def stamp(name: str, device: int) -> dict:
    state = snapshot(device)
    if state["other_processes"]:
        raise SystemExit(f"GPU {device} busy: {state['other_processes']}")
    return {
        **env.git_state(),
        "command": f"JQ_BENCH_DEVICE={DEVICE} {ROOT}/experiments/{name}/run.sh",
        "device": device,
        "uuid": f"GPU-{torch.cuda.get_device_properties(device).uuid}",
        "before": state,
    }


# Publish together so earlier outputs cannot dirty a later device's stamp.
_pending = {}


@atexit.register
def publish() -> None:
    for path, payload in _pending.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload)
        print(path, path.stat().st_size, flush=True)


def save(name: str, meta: dict, device: dict, config: dict, rows: list[dict]) -> None:
    meta["after"] = snapshot(meta["device"])
    path = ROOT / "results" / (name + ".json")
    result = dict(stamp=meta, device=device, config=config, rows=rows)
    _pending[path] = json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"


def counters(device: int, command: list[str], lines: str) -> list[dict]:
    version = sp.check_output(["ncu", "--version"], text=True).strip().splitlines()[-1]
    query = sp.run(
        ["ncu", "--query-metrics", "--devices", str(device)],
        text=True,
        stdout=sp.PIPE,
        stderr=sp.STDOUT,
    )
    rec = dict(source="ncu", version=version, metrics=METRICS)
    if query.returncode or "ERR_" in query.stdout:
        return [{**rec, "status": "error", "error": query.stdout.strip()}]
    out = sp.run(
        [
            "ncu",
            "--csv",
            "--page",
            "raw",
            "--metrics",
            ",".join(METRICS),
            "--kernel-name",
            "regex:^(?!.*(calibrate|flush))",
            *command,
            "warmup=0",
            "reps=1",
        ],
        input=lines,
        text=True,
        stdout=sp.PIPE,
        stderr=sp.STDOUT,
    )
    if out.returncode:
        return [{**rec, "status": "error", "error": out.stdout.strip()}]
    import csv

    table = [line for line in out.stdout.splitlines() if line.startswith('"')]
    return [
        {
            **rec,
            "status": "ok",
            "counters": [
                {k: row[k] for k in ["Kernel Name", *METRICS]}
                for row in csv.DictReader(table)
                if row.get("ID", "").isdigit()
            ],
        }
    ]


def run(
    name: str,
    cases: list[dict],
    *,
    device: int = DEVICE,
    suffix: str = "",
    profile: bool = False,
    post: Callable | None = None,
    **config: object,
) -> None:
    meta = stamp(name, device)
    if "JQ_PROBE_INPUT" in os.environ:
        meta["input_dir"] = os.environ["JQ_PROBE_INPUT"]
    command = [f"build/bench/probe/{name}", f"device={device}", "batch=1"]
    meta["executable"] = shlex.join(command)
    lines = "".join(" ".join(f"{k}={v}" for k, v in c.items()) + "\n" for c in cases)
    out = sp.run(command, input=lines, text=True, stdout=sp.PIPE, check=True)
    header, *results = map(json.loads, out.stdout.splitlines())
    if header["uuid"] != meta["uuid"]:
        raise RuntimeError("CUDA ordinal mismatch")
    rows = [case | row for case, row in zip(cases, results, strict=True)]
    log = Path(os.getenv("JQ_PROBE_BUILD_LOG", ROOT / "check.log"))
    if log.exists():
        lines = log.read_text().splitlines()
        header["ptxas_entries"] = [
            [s.strip() for s in lines[i : i + 4]]
            for i, line in enumerate(lines)
            if "Compiling entry function" in line and name + "_cu" in line
        ]
    if post:
        post(header, rows)
    if profile:
        rows.extend(counters(device, command, lines))
    axes = {
        k: list(dict.fromkeys(c[k] for c in cases if k in c))
        for k in dict.fromkeys(k for c in cases for k in c)
    }
    save(name + suffix, meta, header, dict(axes=axes, cases=len(cases), **config), rows)
