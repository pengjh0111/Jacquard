import csv
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone

import torch


def _output(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def git_state() -> dict:
    return {
        "commit": _output("git", "rev-parse", "HEAD"),
        "dirty": bool(_output("git", "status", "--porcelain")),
    }


def _query(device: int, fields: str, table: str = "gpu") -> list[list[str]]:
    uid = torch.cuda.get_device_properties(device).uuid
    result = _output(
        "nvidia-smi",
        "-i",
        f"GPU-{uid}",
        f"--query-{table}={fields}",
        "--format=csv,noheader,nounits",
    )
    return list(csv.reader(result.splitlines(), skipinitialspace=True))


def gpu_state(device: int) -> dict:
    fields = "index,name,driver_version,clocks.max.sm,clocks.max.memory,power.limit"
    state = dict(zip(fields.split(","), _query(device, fields)[0], strict=True))
    state["other_processes"] = [
        {"pid": int(pid), "memory_MiB": mem}
        for pid, mem in _query(device, "pid,used_memory", "compute-apps")
        if int(pid) != os.getpid()
    ]
    return state


def require_idle(device: int) -> None:
    for i in range(5):
        if i:
            time.sleep(0.25)
        procs = gpu_state(device)["other_processes"]
        if procs:
            raise SystemExit(f"cuda:{device} has other compute processes {procs}")
        util = int(_query(device, "utilization.gpu")[0][0])
        if util > 5:
            raise SystemExit(f"cuda:{device} utilization {util}% exceeds 5%")


def stamp() -> dict:
    return {
        "command": shlex.join(sys.orig_argv),
        **git_state(),
        "gpu": gpu_state(torch.cuda.current_device()),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "time": datetime.now(timezone.utc).isoformat(),
    }
