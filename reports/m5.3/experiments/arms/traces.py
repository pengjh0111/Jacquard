"""Compile dedicated probe binaries for the fixed arms."""

import sys
from concurrent.futures import ThreadPoolExecutor

import instrument
from compile_arms import driver, env, schedule

import build

assert not env.git_state()["dirty"]
build.schedule = schedule
orig = driver.export


def serial(*args, **kwargs):
    with build.lock:
        return orig(*args, **kwargs)


driver.export = serial


def assemble(w, m, n):
    build.build((w, m, n, "trace"))
    instrument.assemble((w, m, n, "time"))
    for kind in ["time", "trace"]:
        assert (build.path(w, m, n, kind) / "OK").exists(), (w, m, n, kind)


with ThreadPoolExecutor(8) as pool:
    jobs = [
        pool.submit(assemble, w, m, n)
        for n in ("F1", "F2")
        for w in sys.argv[1].split(",")
        for m in ["internal", "external"]
    ]
    for job in jobs:
        job.result()
