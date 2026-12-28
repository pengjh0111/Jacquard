"""Collect isolated, same-device graph observations. A failed method invalidates its group."""

import argparse
import csv
import os
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch
from archive import FIELDS, serial, strict, write_once
from compare import admission, run
from evidence import require
from matrix import GROUPS, SUITES, TAIL, patch


def collect(
    job: dict, spec, workers: dict, group: str, directory: Path, traffic: dict, bw: float
) -> dict:
    schedules = {m: patch(m) for m in GROUPS[group]}
    checks = {}
    for method, config in schedules.items():
        with tempfile.TemporaryDirectory(dir=directory) as scratch:
            output = Path(scratch) / "graph.pt"
            response = workers[method].request(
                dict(job, method=method, schedule=config, graph_outputs=str(output))
            )
            if "error" in response:
                raise RuntimeError(f"{method} graph admission: {response['error']}")
            errors = admission.evaluate(job, spec, response, output)
            checks[method] = dict(run=response, errors=errors)
            if not method.startswith("jq-"):
                require(response["source"] in ("tuned", "bundled"), "unqualified baseline")
    attempts = run.rounds(workers, job, schedules, traffic, bw)
    return dict(admission=checks, attempts=attempts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="development only, first release key")
    args = parser.parse_args()
    require(args.out.is_absolute() and not args.out.exists(), "need a fresh absolute --out")
    require(not args.out.resolve().is_relative_to(run.ROOT), "output must be outside source")
    if args.suite == "holdout":
        freeze = strict((args.out.parent / "freeze.json").read_bytes())
        require(
            freeze["seed"] == args.seed
            and args.seed not in (919, 7301, 15913)
            and freeze["commit"] == run.env.git_state()["commit"]
            and not args.pilot,
            "holdout must match frozen source and unused seed",
        )
    else:
        require(args.seed == (7301 if args.suite == "regression" else 919), "suite seed")
    run.env.require_idle(0)
    stamp = run.env.stamp()
    require(args.pilot or not stamp["dirty"], "dirty measurement tree")
    stamp["uuid"] = str(torch.cuda.get_device_properties(0).uuid)
    args.out.mkdir()
    write_once(args.out / "env.json", serial(stamp))
    interpreters = {
        "jq-r53": os.environ["R53_PYTHON"],
        "sglang-triton": os.environ["SGLANG_PYTHON"],
    }
    require(
        len({sys.executable, *interpreters.values()}) == 3, "separate native interpreters required"
    )
    bw = run.bandwidth.measure(0)
    keys = SUITES[args.suite]
    with ExitStack() as stack:
        pool = {}
        summary = stack.enter_context((args.out / "summary.csv").open("x", newline=""))
        writer = csv.writer(summary)
        writer.writerow(FIELDS)
        for index, key in enumerate(keys[:1] if args.pilot else keys):
            w, route, b = key
            ds = run.Dataset(w, args.out / "inputs", args.seed)
            job, traffic = ds.job(b, route)
            job["record"] = True
            point = dict(
                kind="pilot" if args.pilot else "measurement",
                suite=args.suite,
                key=key,
                seed=args.seed,
                groups={},
                layers=job["layers"],
                traffic=traffic,
                bandwidth_Bps=bw,
                **stamp,
            )
            groups = ["release"]
            if not args.pilot and (
                args.suite in ("mechanisms", "smoke")
                or (args.suite == "regression" and key in TAIL)
            ):
                groups += ["selection", "migration"]
            for group in groups:
                workers = {}
                for m in GROUPS[group]:
                    python = interpreters.get(m, sys.executable)
                    if python not in pool:
                        worker = run.Worker(python, "", cache=args.out / f"cache-{len(pool)}")
                        stack.callback(worker.close)
                        pool[python] = worker
                    workers[m] = pool[python]
                print(index, key, group, flush=True)
                try:
                    session = collect(job, ds.spec, workers, group, args.out, traffic, bw)
                    point["groups"][group] = session
                    for attempt_no, attempt in enumerate(session["attempts"]):
                        for method, record in attempt["results"].items():
                            if "error" in record:
                                raise RuntimeError(f"{method} timing: {record['error']}")
                            writer.writerow(
                                [
                                    *key,
                                    args.seed,
                                    group,
                                    attempt_no,
                                    method,
                                    record["p10"],
                                    record["median"],
                                    record["p90"],
                                    *record["rounds"],
                                    method in attempt["drift"],
                                ]
                            )
                    summary.flush()
                except Exception as exc:
                    point["failure"] = dict(group=group, message=str(exc))
                    write_once(args.out / f"failed-{index:04d}.json", serial(point))
                    raise
            write_once(args.out / f"point-{index:04d}.json", serial(point))
    if args.suite in ("mechanisms", "smoke") and not args.pilot:
        raise SystemExit(
            "missing diagnostic construction group F0/F1, captured groups are exploratory"
        )


if __name__ == "__main__":
    main()
