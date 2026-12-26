"""Build legal full/slice controls with native dispatch and a shared table."""

from concurrent.futures import ThreadPoolExecutor

import jacquard.driver as driver
from jqbench import env

import build


def schedule(w, m, n):
    return dict(
        compile=dict(
            dispatch="direct" if n.startswith("F1") else "queue",
            hidden="slice" if n.endswith("slice") else "full",
        ),
        runtime=dict(
            fragments=dict(scan_limit=1), ablation=dict(migrate=False, borrow=False, mode="compute")
        ),
    )


def serial(*args, **kwargs):
    with build.lock:
        return export(*args, **kwargs)


assert not env.git_state()["dirty"]
build.schedule = schedule
export = driver.export
driver.export = serial
with ThreadPoolExecutor(9) as pool:
    jobs = [
        (w, m, n, "prod")
        for w in ("W1", "W4", "W5")
        for m in ("internal", "external")
        for n in ("F1", "F1-slice", "F2", "F2-slice")
    ]
    list(pool.map(build.build, jobs))
    for w, m, n, _ in jobs:
        path = build.path(w, m, n)
        assert (path / "OK").exists(), path
        assert (path / "runtime.bin").read_bytes() == (
            build.path(w, m, n[:2]) / "runtime.bin"
        ).read_bytes()
