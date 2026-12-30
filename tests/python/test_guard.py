"""The GPU can be occupied even when its local process list is empty."""

import os
import select
import signal
import sys
import time
from unittest.mock import Mock

import pytest
from jqbench.guard import classify, watch

IDLE = dict(before=0, after=0, visible=0, foreign=[], clients=0, utilization=0)


def test_unlisted_gpu_memory():
    busy = dict(IDLE, before=1024, after=1024, visible=500)
    assert classify(busy, 64, running=True) == "unattributed GPU memory"
    assert classify(dict(busy, before=512), 64, running=True) is None
    assert classify(dict(IDLE, foreign=[7]), 64, running=True) == "foreign GPU process"
    assert classify(dict(IDLE, utilization=99), 64, running=False) == "device busy"
    assert classify(dict(IDLE, utilization=99), 64, running=True) is None


def test_stop_during_graph(monkeypatch):
    monkeypatch.setattr("jqbench.guard.time.sleep", lambda _: None)
    rows = []
    gpu = Mock(uuid="GPU-test")
    gpu.sample.side_effect = [IDLE] * 5 + [dict(IDLE, before=128, after=128)] * 2
    with pytest.raises(RuntimeError, match="unattributed GPU memory"):
        watch(gpu, [sys.executable, "-c", "import time;time.sleep(20)"], 64, 10, rows.append)
    assert rows[-1]["stage"] == "confirm" and rows[-1]["reason"] == "unattributed GPU memory"


def test_child_status(monkeypatch):
    monkeypatch.setattr("jqbench.guard.time.sleep", lambda _: None)
    gpu = Mock(uuid="GPU-test")
    gpu.sample.return_value = IDLE
    rows = []
    assert watch(gpu, [sys.executable, "-c", "raise SystemExit(22)"], 64, 10, rows.append) == 22
    assert rows[-1]["stage"] == "exit" and rows[-1]["status"] == 22


def test_allocation_accounting_lag(monkeypatch):
    monkeypatch.setattr("jqbench.guard.time.sleep", lambda _: None)
    gpu = Mock(uuid="GPU-test")
    samples = iter([IDLE] * 5 + [dict(IDLE, before=128, after=128)])
    gpu.sample.side_effect = lambda _: next(
        samples, dict(IDLE, before=128, after=128, visible=128, clients=1)
    )
    rows = []
    assert (
        watch(gpu, [sys.executable, "-c", "import time;time.sleep(0.1)"], 64, 10, rows.append) == 0
    )
    assert [r["stage"] for r in rows[5:8]] == ["start", "run", "confirm"]
    assert rows[6]["reason"] == "unattributed GPU memory" and rows[7]["reason"] is None


@pytest.mark.parametrize("leader_exits", [False, True])
def test_separate_process_group(monkeypatch, tmp_path, leader_exits):
    # Like GNU timeout, the worker has its own process group in the same session.
    # It ignores TERM so completion requires a second signal after the grace period.
    ready = tmp_path / "worker"
    worker = """
import os, signal, sys, time
os.setpgrp()
signal.signal(signal.SIGTERM, signal.SIG_IGN)
with open(sys.argv[1], "w") as f:
    print(os.getpid(), os.getsid(0), file=f)
time.sleep(20)
"""
    parent = """
import subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, "-c", *sys.argv[1:3]])
while not Path(sys.argv[2]).exists() or not Path(sys.argv[2]).stat().st_size:
    time.sleep(0.01)
if sys.argv[3] == 'False':
    child.wait()
"""
    rows = []
    gpu = Mock(uuid="GPU-test")
    pause = time.sleep
    monkeypatch.setattr("jqbench.guard.time.sleep", lambda delay: pause(min(delay, 0.01)))
    monkeypatch.setattr("jqbench.guard.TERM_GRACE", 0.05)
    pidfd = None

    def sample(sid):
        nonlocal pidfd
        if sid is None:
            return IDLE
        deadline = time.monotonic() + 5
        while not ready.exists() or not ready.stat().st_size:
            assert time.monotonic() < deadline
            pause(0.01)
        pid, session = map(int, ready.read_text().split())
        assert session == sid and os.getpgid(pid) == pid != sid
        if pidfd is None:
            pidfd = os.pidfd_open(pid)
        return IDLE if leader_exits else dict(IDLE, foreign=[7])

    gpu.sample.side_effect = sample
    try:
        expected = "live descendants" if leader_exits else "foreign GPU process"
        with pytest.raises(RuntimeError, match=expected):
            watch(
                gpu,
                [sys.executable, "-c", parent, worker, str(ready), str(leader_exits)],
                64,
                10,
                rows.append,
            )
        assert all(row["stage"] != "exit" for row in rows)
        poll = select.poll()
        poll.register(pidfd, select.POLLIN)
        assert poll.poll(0), "worker still alive after guard returned"
    finally:
        if pidfd is not None:
            try:
                signal.pidfd_send_signal(pidfd, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.close(pidfd)
