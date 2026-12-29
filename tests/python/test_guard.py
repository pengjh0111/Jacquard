"""The GPU can be occupied even when its local process list is empty."""

import sys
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
