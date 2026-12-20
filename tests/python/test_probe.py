"""A ptxas diagnostic before the first symbol must not taint other entries."""

import json
from pathlib import Path

import yaml
from jacquard import driver


def test_probe_isolates_diagnostics(monkeypatch):
    target = yaml.safe_load((Path(__file__).parents[2] / "targets/sm90a.yaml").read_text())

    def assemble(directory, arch, options):
        rows = json.loads((directory / "menu.json").read_text())
        log = "warning C7515\n" if any(r["token"] for r in rows) else ""
        for i, row in enumerate(rows):
            stack = int(row["s"] == 2)
            log += (
                f"Function properties for candidate_{i}\n"
                f"{stack} bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
                "ptxas info : Used 64 registers\n"
            )
        return log

    monkeypatch.setattr(driver, "_assemble", assemble)
    monkeypatch.setattr(driver, "_run", lambda args: "")
    rows = driver.probe_menu(target, {"regs_per_sm": target["regs"]["file_per_sm"]}, [])
    assert any(row["legal"] for row in rows)
    for row in rows:
        assert row["legal"] == (not row["token"] and row["s"] == 1)
        assert row["codes"] == (["C7515"] if row["token"] else [])


def test_probe_cache_key(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(driver, "package_dir", lambda: tmp_path)
    monkeypatch.setattr(driver, "_run", lambda args: "nvcc a")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "jq-compile").write_text("generator")
    (tmp_path / "include").mkdir()
    header = tmp_path / "include" / "handler.cuh"
    header.write_text("handler")
    calls = []

    def build(*args):
        calls.append(args)
        return [len(calls)]

    monkeypatch.setattr(driver, "probe_menu", build)

    def load(options=()):
        data = driver._probe_file(
            tmp_path, {"nvcc_arch": "test"}, {"regs_per_sm": 1}, list(options)
        )
        return json.loads(data.read_text())

    assert load() == load() == [1]
    assert load(["-DTEST"]) == [2]
    header.write_text("changed")
    assert load() == [3]
    monkeypatch.setattr(driver, "_run", lambda args: "nvcc b")
    assert load() == [4]
