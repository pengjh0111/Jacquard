"""Inject a supply mutation between TileToWarp and WarpWorkers. Run both binaries."""

import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from collect import ROOT, Dataset, bindings, setup, tensor
from jacquard import driver
from jacquard.tools.plancheck import check
from jqbench import env
from measure_core import admit

import build

pkg = driver.package_dir()
opt = pkg / "bin/jq-opt"


def lower(path, text):
    path.mkdir(parents=True, exist_ok=True)
    ir = path / "mutation.mlir"
    ir.write_text(text)
    subprocess.run(
        [
            opt,
            ir,
            "--jq-warp-workers",
            "--jq-warp-to-sched=trace=true",
            f"--jq-emit-cuda=out-dir={path}",
            "-o",
            path / "out.mlir",
        ],
        check=True,
    )


def binary(path):
    manifest = build.load(path).manifest
    log = driver._assemble(path, manifest["target"]["nvcc_arch"], ["-DJQ_KERNEL_TRACE"])
    assert not re.search(r"\bC75(?:07|08|09|10)\b", log)
    driver._resources(manifest, log)
    (path / "manifest.json").write_text(json.dumps(manifest))
    (path / "OK").touch()


def compile_ir(w, m):
    src = build.path(w, m, "seed", "trace")
    build.schedule = lambda *args: dict(compile=dict(dispatch="direct", kernel=dict(warpgroups=3)))
    build.build((w, m, "seed", "trace"))
    assert (src / "OK").exists(), src
    key = driver.calibration_key(json.loads((src / "device.json").read_text()))
    subprocess.run(
        [
            pkg / "bin/jq-compile",
            src / "input.mlir",
            "--target",
            pkg / "targets/sm90a.yaml",
            "--device",
            src / "device.json",
            "--policy",
            src / "policy.yaml",
            "--calibration",
            pkg / "data/calibration" / (key + ".json"),
            "--ops",
            pkg / "data/ops.json",
            "--probes",
            src / "probes.json",
            "--schedule",
            src / "overrides.json",
            "--trace",
            "--out-dir",
            src,
            "--dump-ir",
        ],
        check=True,
    )
    text = next((src / "ir").glob("08-*.mlir")).read_text()
    assert "#warp<supply " in text
    paths = []
    with ThreadPoolExecutor(2) as pool:
        jobs = []
        for supply in ("self", "delegate"):
            path = build.path(w, m, supply, "trace")
            paths.append(path)
            arm = re.sub(r"#warp<supply (self|delegate)>", f"#warp<supply {supply}>", text)
            lower(path, arm)
            jobs.append(pool.submit(binary, path))
        for job in jobs:
            job.result()
    a, b = paths
    assert (a / "kernel.cu").read_bytes() == (b / "kernel.cu").read_bytes()
    assert (a / "runtime.bin").read_bytes() != (b / "runtime.bin").read_bytes()
    one, two = (build.load(p).schedule for p in paths)
    for sched, kind in [(one, "self"), (two, "delegate")]:
        assert set(sched["runtime"]["tables"].pop("feed")) == {kind}
    assert one == two
    # The referenced contract buffers can be declared in any order.
    rows = (a / "mutation.mlir").read_text().replace("@chain0", "@renamed").splitlines()
    i, j = [i for i, row in enumerate(rows) if "tileview.buffer " in row][:2]
    rows[i], rows[j] = rows[j], rows[i]
    alt = src / "reordered"
    lower(alt, "\n".join(rows))
    for file in ("kernel.cu", "runtime.bin", "schedule.json"):
        assert (a / file).read_bytes() == (alt / file).read_bytes(), file
    inputs = next((src / "ir").glob("06-*.mlir")).read_text()
    reduced = [s for s in inputs.splitlines() if "tileview.dep @up -> @down " not in s]
    assert len(reduced) < len(inputs.splitlines())
    p = subprocess.run(
        [opt, "--jq-choose-capabilities", "--jq-tile-to-warp", "-o", "/dev/null"],
        input="\n".join(reduced),
        text=True,
        capture_output=True,
    )
    assert p.returncode != 0 and "missing hidden producer" in p.stderr
    lines = [
        s.strip()
        for s in text.splitlines()
        if any(
            x in s
            for x in [
                "warp.worktype",
                "warp.lease_line",
                "tileview.contract",
                "tileview.plan",
                "tileview.dep",
                "tileview.combine",
            ]
        )
    ]
    return dict(
        ir=lines,
        negative=p.stderr.splitlines()[0],
        source=[
            s
            for s in (a / "kernel.cu").read_text().splitlines()
            if any(
                key in s for key in ["int bandWords", "int feed=", "int pairStride", "int direct"]
            )
        ],
    )


def execute(w, m, r, b, stamp):
    ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
    data = tensor(ds.job(b, r)[0]["data"])
    result = dict(stamp=stamp, w=w, mode=m, b=b, r=r, execution={})
    original = None
    for supply in ("self", "delegate"):
        engine = setup(ds, m, supply, "trace", 1)
        calls, _, args = bindings(engine, data, 1)
        raw = calls[0]()
        ref, error = admit(engine, data, raw, ds, tensor(ds.state(0)))
        plan = engine.dump_plan(b, args)
        check(plan)
        trace = engine.read_trace()
        if original is None:
            original = ref
        assert torch.equal(ref, original)
        feeds = trace[trace["kind"] == 4]
        chains = trace[trace["kind"] == 5]
        assert len(feeds) == int(chains["delegated"].sum())
        assert (len(feeds) > 0) == (supply == "delegate")
        result["execution"][supply] = dict(
            error=error,
            chains=len(chains),
            feeds=len(feeds),
            warps=sorted(set(map(int, feeds["warp"]))),
            sample=[
                [
                    int(row[k])
                    for k in (
                        "sm",
                        "warp",
                        "lease",
                        "phase",
                        "block",
                        "page",
                        "pages",
                        "executors",
                        "t_begin",
                        "t_end",
                    )
                ]
                for row in feeds[:4]
            ],
            chain_warps=sorted(set(map(int, chains["warp"]))),
        )
    return result


if __name__ == "__main__":
    env.require_idle(0)
    stamp = env.stamp()
    stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
    assert not stamp["dirty"]
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for w, m, r, b in [("W1", "external", "uniform", 4), ("W5", "internal", "natural", 16)]:
            doc = compile_ir(w, m)
            doc.update(execute(w, m, r, b, stamp))
            (ROOT / (w + "-mutation.json")).write_text(json.dumps(doc, indent=2))
            print(w, doc["execution"], flush=True)
