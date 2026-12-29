"""Watch a native experiment without loading CUDA in the supervisor."""

import argparse
import gzip
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def classify(sample: dict, slack: int, *, running: bool) -> str | None:
    """Allow allocation races only when a bracketing read supports that explanation."""
    if sample["foreign"]:
        return "foreign GPU process"
    if min(sample["before"], sample["after"]) > sample["visible"] + slack:
        return "unattributed GPU memory"
    if not running and (sample["clients"] or sample["utilization"] > 5):
        return "device busy"
    return None


class Device:
    def __init__(self, device: str):
        import pynvml as nv

        nv.nvmlInit()
        self.nv = nv
        spec = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                device,
                "--query-gpu=uuid,memory.reserved",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        self.uuid, reserved = spec.split(",")
        self.reserved = int(reserved) * 2**20
        self.handle = nv.nvmlDeviceGetHandleByUUID(self.uuid)
        if nv.nvmlDeviceGetUUID(self.handle) != self.uuid:
            raise ValueError(f"NVML device disagrees with {spec}")

    def sample(self, session: int | None) -> dict:
        nv, device = self.nv, self.handle
        before = nv.nvmlDeviceGetMemoryInfo(device).used
        procs = nv.nvmlDeviceGetComputeRunningProcesses(device)
        after = nv.nvmlDeviceGetMemoryInfo(device).used
        foreign = []
        for item in procs:
            try:
                if session is None or os.getsid(item.pid) != session:
                    foreign.append(item.pid)
            except ProcessLookupError:
                # Allocation and process lists are separate snapshots.
                foreign.append(item.pid)
        return dict(
            time_ns=time.time_ns(),
            before=before - self.reserved,
            after=after - self.reserved,
            clients=len(procs),
            visible=sum(p.usedGpuMemory for p in procs),
            foreign=foreign,
            utilization=nv.nvmlDeviceGetUtilizationRates(device).gpu,
        )


def watch(device: Device, command: list[str], slack: int, wait: int, emit) -> int:
    deadline = time.monotonic() + wait
    idle = 0
    while idle < 5:
        sample = device.sample(None)
        reason = classify(sample, slack, running=False)
        emit(dict(sample, stage="before", reason=reason))
        idle = 0 if reason else idle + 1
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{device.uuid} did not become idle in {wait}s")
        if idle < 5:
            time.sleep(1)
    env = os.environ | {"CUDA_VISIBLE_DEVICES": device.uuid}
    child = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        emit(dict(stage="start", pid=child.pid, time_ns=time.time_ns()))
        while child.poll() is None:
            sample = device.sample(child.pid)
            reason = classify(sample, slack, running=True)
            emit(dict(sample, stage="run", reason=reason))
            if reason == "unattributed GPU memory":
                # NVML can publish a new allocation before updating the
                # per-client total. Keep both samples for later review.
                time.sleep(0.02)
                sample = device.sample(child.pid)
                reason = classify(sample, slack, running=True)
                emit(dict(sample, stage="confirm", reason=reason))
            if reason:
                raise RuntimeError(f"{device.uuid} {reason} during measurement")
            try:
                child.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                continue
        emit(dict(stage="exit", status=child.returncode, time_ns=time.time_ns()))
        return child.returncode
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", required=True)
    p.add_argument("--slack-mib", type=int, required=True)
    p.add_argument("--wait", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.slack_mib < 0 or args.wait < 5 or args.command[:1] != ["--"] or len(args.command) < 2:
        p.error("expected nonnegative slack, at least five seconds and -- COMMAND")
    device = Device(args.gpu)
    script = Path(__file__).resolve()

    def git(*argv):
        return subprocess.check_output(["git", "-C", script.parent, *argv], text=True).strip()

    with gzip.open(args.out, "xt") as out:

        def emit(value):
            out.write(json.dumps(value, separators=(",", ":")) + "\n")
            out.flush()

        slack = args.slack_mib * 2**20
        emit(
            dict(
                uuid=device.uuid,
                reserved=device.reserved,
                slack=slack,
                commit=git("rev-parse", "HEAD"),
                dirty=bool(git("status", "--porcelain")),
                script=hashlib.sha256(script.read_bytes()).hexdigest(),
                command=sys.orig_argv,
            )
        )

        def stop(*_):
            raise InterruptedError("monitor interrupted")

        signal.signal(signal.SIGTERM, stop)
        try:
            status = watch(device, args.command[1:], slack, args.wait, emit)
        except (TimeoutError, RuntimeError, InterruptedError) as exc:
            emit(dict(stage="rejected", reason=str(exc), time_ns=time.time_ns()))
            raise SystemExit(str(exc)) from exc
        raise SystemExit(status)


if __name__ == "__main__":
    main()
