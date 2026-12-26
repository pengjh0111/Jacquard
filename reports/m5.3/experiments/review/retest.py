"""Check the release baselines and v7 dispatch controls in one ABBA session."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from compare import run

old = os.environ["ORIGINAL_PYTHON"]
peer = os.environ["SGLANG_PYTHON"]
run.env.require_idle(0)
stamp = run.env.stamp()
assert stamp["commit"].startswith("20b3dfd") and not stamp["dirty"]
stamp["uuid"] = str(torch.cuda.get_device_properties(0).uuid)
stamp["original"] = json.loads(
    subprocess.check_output(
        [
            old,
            "-I",
            "-c",
            """
import json,subprocess,jacquard
from pathlib import Path
root=Path(jacquard.__file__).resolve().parents[2]
def git(*a):
    return subprocess.check_output(["git","-C",root,*a],text=True).strip()
print(json.dumps(dict(commit=git("rev-parse","HEAD"),dirty=bool(git("status","--porcelain")))))
""",
        ],
        text=True,
    )
)
assert stamp["original"]["commit"].startswith("7043f76") and not stamp["original"]["dirty"]
stamp["sglang"] = subprocess.check_output(
    [
        peer,
        "-I",
        "-c",
        "from importlib.metadata import version;print(version('sglang'))",
    ],
    text=True,
).strip()
assert stamp["sglang"] == "0.5.5"
bw = run.bandwidth.measure(0)
stamp["bandwidth_Bps"] = bw
configs = {
    "sglang-triton": None,
    "jq-original": None,
    "jq-default": None,
    "jq-fixed": {
        "compile": {"dispatch": "queue"},
        "runtime": {
            "fragments": {"scan_limit": 1},
            "ablation": {"migrate": False, "borrow": False, "mode": "compute"},
        },
    },
    "jq-queue": {"compile": {"dispatch": "queue"}},
}
stamp["schedules"] = configs


class RecordingWorker(run.Worker):
    def request(self, job):
        response = super().request(job)
        if "samples_us" in response:
            assert response["graph"] and len(response["samples_us"]) == 50
            samples.append([job["method"], response["samples_us"]])
        return response


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


current = RecordingWorker(sys.executable, "")
original = RecordingWorker(old, "")
external = RecordingWorker(peer, "")
workers = {k: current for k in configs}
workers.update({"sglang-triton": external, "jq-original": original})
points = {
    "W1": [("natural", b) for b in [1, 16, 64, 1024]],
    "W3": [("hot:8", 1024), ("uniform", 1024)],
    "W4": [("natural", 1024), ("hot:8", 1024)],
    "W5": [("natural", 1024)],
}
try:
    for seed in [7301, 15913]:
        for w, keys in points.items():
            if seed != 7301 and w not in ("W1", "W3"):
                continue
            ds = run.Dataset(w, Path(os.environ["JQ_CACHE"]), seed)
            checks = {}

            def check(b, r, ds=ds, w=w):
                tests = {}
                for k, worker in workers.items():
                    value = run.admit(worker, k, ds, b, r, configs[k])
                    assert "error" not in value, (w, b, r, k, value)
                    tests[k] = value
                return tests

            for b in [8, 64]:
                checks[b] = check(b, "uniform")
            hashes = {}
            for r, b in keys:
                job, traffic = ds.job(b, r)
                for p in [job["data"], *job["states"]]:
                    if p not in hashes:
                        hashes[p] = digest(p)
                admission = check(b, r)
                samples = []
                attempts = run.rounds(workers, job, configs, traffic, bw)
                assert len(samples) == 2 * len(configs) * len(attempts)
                for a in attempts:
                    assert a["results"]["sglang-triton"]["source"] == "tuned"
                    for v in a["results"].values():
                        v.pop("fastest_ratio", None)
                        v.pop("speedups", None)
                record = dict(
                    stamp=stamp,
                    w=w,
                    seed=seed,
                    r=r,
                    b=b,
                    layers=job["layers"],
                    checks=checks,
                    admission=admission,
                    files={Path(p).name: hashes[p] for p in [job["data"], *job["states"]]},
                    attempts=attempts,
                    samples=samples,
                )
                print(json.dumps(record, allow_nan=False), flush=True)
finally:
    for worker in (external, original, current):
        worker.close()
