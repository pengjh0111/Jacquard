"""Retain the complete pair and bound the lifetime of native comparison state."""

from types import SimpleNamespace

import pytest
from compare import run


def test_release_pool(tmp_path, monkeypatch):
    created = []
    closed = []

    class Process:
        def __init__(self, python, package, *, cache):
            created.append((python, cache))
            self.proc = SimpleNamespace(pid=len(created))

        def close(self):
            closed.append(self.proc.pid)

    monkeypatch.setattr(run, "Worker", Process)
    names = ("jq-r53", "jq-default", "trtllm-cutlass", "deepgemm")
    pool = run.WorkerPool(
        tmp_path,
        {"jq-r53": "old", "trtllm-cutlass": "external", "deepgemm": "external"},
        separate_methods=True,
    )
    with pool.group(names) as (first, pids):
        assert list(first) == list(names)
        assert pids == [1, 2, 3, 4]
        assert not closed
    assert closed == [3]
    with pytest.raises(RuntimeError, match="failed admission"):
        with pool.group(names) as (second, pids):
            assert sorted(pids) == [1, 2, 4, 5]
            assert created[2] == created[4]
            assert created[2] != created[3]
            assert first["jq-default"] is second["jq-default"]
            raise RuntimeError("failed admission")
    assert closed == [3, 5]
    with pool.group(("jq-f1", "jq-f2")) as (workers, pids):
        assert workers["jq-f1"] is workers["jq-f2"] is first["jq-default"]
        assert pids == [1, 2, 4]
    pool.close()
    assert sorted(closed) == [1, 2, 3, 4, 5]
