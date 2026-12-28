"""One native backend at a time. Preserve misses as well as admitted graphs."""

import argparse
import gzip
import os
import sys
import tempfile
from pathlib import Path

import torch
from archive import serial, write_once
from compare import admission, run
from evidence import replay_changes, require
from matrix import WORKLOADS
from qualification import BACKENDS, check_result, domain


def capture(ds, worker, method, key, stamp, root):
    _, route, b = key
    job, _ = ds.job(b, route, check=True)
    del job["check"]
    record = dict(key=key, method=method, stamp=stamp)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        output = Path(folder) / "capture.pt"
        response = worker.request(
            dict(job, method=method, record=True, capture_nodes=True, graph_outputs=str(output))
        )
        record["run"] = response
        if "error" in response:
            record["failure"] = dict(stage="native graph", message=response["error"])
        else:
            try:
                record["errors"] = admission.evaluate(job, ds.spec, response, output)
            except (AssertionError, ValueError) as exc:
                record["failure"] = dict(stage="reference", message=str(exc))
    if "errors" in record:
        changes = replay_changes(record["errors"], response["identity"], key)
        if changes:
            record["failure"] = dict(
                stage="repeatability", message="replay mismatch", changes=changes
            )
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=BACKENDS, required=True)
    parser.add_argument("--workload", choices=WORKLOADS)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    root = args.out
    require(
        root.is_absolute() and not root.resolve().is_relative_to(run.ROOT),
        "fresh external directory required",
    )
    run.env.require_idle(0)
    stamp = run.env.stamp() | dict(uuid=str(torch.cuda.get_device_properties(0).uuid), seed=919)
    require(not stamp["dirty"] or args.pilot, "dirty admission")
    variable = BACKENDS[args.method]
    native = os.environ[variable] if variable else sys.executable
    stamp["native"] = native
    root.mkdir()
    for w in (args.workload,) if args.workload else WORKLOADS:
        ds = run.Dataset(w, root / "inputs", 919)
        worker = None
        try:
            for idx, key in enumerate(domain(w, args.method)):
                if worker is None:
                    worker = run.Worker(native, "", cache=root / "cache")
                row = capture(ds, worker, args.method, key, stamp, root)
                check_result(row, key, args.method, stamp, pilot=args.pilot)
                write_once(root / f"{w}-{idx}.json.gz", gzip.compress(serial(row), mtime=0))
                print(
                    key, args.method, row.get("failure", {}).get("message", "graph checked")[:240]
                )
                if "failure" in row:
                    worker.close()
                    worker = None
        finally:
            if worker:
                worker.close()


if __name__ == "__main__":
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        main()
