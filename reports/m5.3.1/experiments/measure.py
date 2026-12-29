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
from driver_stamp import check, origin
from evidence import check_replays, paired_plans, require
from matrix import (
    ATTRIBUTION,
    BRIDGES,
    CEILINGS,
    EXPERIMENTS,
    REGISTER_CAP,
    SUITES,
    WORKLOADS,
    groups_for,
    patch,
)
from peers.catalog import classify, methods, verify_run
from qualification import BACKENDS, graph_nodes


def collect(
    job: dict,
    spec,
    workers: dict,
    group: str,
    directory: Path,
    traffic: dict,
    bw: float,
    *,
    point: dict,
    catalog: dict | None,
) -> dict:
    if point["suite"] in CEILINGS:
        job = dict(job, register_cap=CEILINGS[point["suite"]])
    elif group.startswith("bounded-"):
        job = dict(job, register_cap=REGISTER_CAP)
    schedules = {m: patch(m) for m in workers}
    if any(v and v["compile"]["dispatch"] == "queue" for v in schedules.values()):
        job = dict(job, queue_control=patch("jq-f2"))
    checks = {}
    for method, config in schedules.items():
        with tempfile.TemporaryDirectory(dir=directory) as scratch:
            output = Path(scratch) / "graph.pt"
            response = workers[method].request(
                dict(
                    job,
                    method=method,
                    schedule=config,
                    graph_outputs=str(output),
                    capture_nodes=point["suite"] in ATTRIBUTION
                    or (catalog is not None and group == "release"),
                    observe_loans=group == "borrowing",
                )
            )
            if "error" in response:
                raise RuntimeError(f"{method} graph admission: {response['error']}")
            try:
                errors = admission.evaluate(job, spec, response, output)
                check_replays(errors, response["identity"], point["key"])
            except (AssertionError, ValueError) as exc:
                point["failed_admission"] = dict(method=method, run=response, message=str(exc))
                raise RuntimeError(f"{method} failed independent admission: {exc}") from exc
            if method == "jq-default" and "capture_routing" in job:
                # Use the first real replay, after admission has inspected all
                # layers and replay indices. Never recompute a peer's top-k.
                records = torch.load(output, map_location="cpu", weights_only=True)
                replay, turn, layer, (_, ids, weights) = records[0]
                require((replay, turn, layer) == (0, 0, 0), "missing bridge source")
                x = torch.load(job["data"], map_location="cpu", weights_only=True)["x"]
                with open(job["capture_routing"], "xb") as file:
                    torch.save(dict(x=x, ids=ids, weights=weights), file)
            if point["suite"] in ATTRIBUTION:
                graph_nodes(response, method, point["key"][2])
            checks[method] = dict(run=response, errors=errors)
            if catalog is not None and group == "release":
                verify_run(catalog, point, response)
            elif not method.startswith("jq-"):
                require(response["source"] in ("tuned", "bundled"), "unqualified baseline")
    attempts = run.rounds(workers, job, schedules, traffic, bw)
    return dict(admission=checks, attempts=attempts, worker_pids=job["worker_pids"])


def main() -> None:
    from tail_matrix import populations, study_groups

    studies = ("priority", "actions", "history", "tails", "followup")
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=(*SUITES, *studies), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="development only, one key")
    parser.add_argument("--workload", choices=WORKLOADS, help="collect a disjoint workload shard")
    parser.add_argument("--pilot-index", type=int, default=0)
    args = parser.parse_args()
    parent = args.out.parent.parent if args.workload else args.out.parent
    domains = populations() if args.suite in studies else SUITES
    if args.suite == "followup":
        from followup import domain

        require(not args.pilot, "followup requires an entire release")
        domains["followup"] = domain(parent, args.seed, run.env.git_state()["commit"])
        require(domains["followup"], "no additional regressions in this release")
    require(
        (not args.pilot_index or args.pilot) and 0 <= args.pilot_index < len(domains[args.suite]),
        "pilot index",
    )
    require(
        not args.workload
        or (not args.pilot and any(k[0] == args.workload for k in domains[args.suite])),
        "empty or pilot shard",
    )
    require(args.out.is_absolute() and not args.out.exists(), "need a fresh absolute --out")
    require(not args.out.resolve().is_relative_to(run.ROOT), "output must be outside source")
    if args.suite in studies and args.suite != "followup":
        require(
            args.seed == 7301 or (args.seed == 919 and args.suite == "actions"), "intervention seed"
        )
    elif args.suite == "holdout":
        freeze = strict((parent / "freeze.json").read_bytes())
        require(
            freeze["seed"] == args.seed
            and args.seed not in (919, 7301, 15913)
            and freeze["commit"] == run.env.git_state()["commit"]
            and not args.pilot,
            "holdout must match frozen source and unused seed",
        )
    elif args.suite != "followup":
        require(args.seed == (7301 if args.suite == "regression" else 919), "suite seed")
    catalog = None
    if args.suite in ("regression", "holdout"):
        payload = (parent / "qualification.json.xz").read_bytes()
        catalog = classify(payload)
        if args.suite == "holdout":
            from freeze import validate

            registration = validate(freeze, args.seed, catalog)
    run.env.require_idle(0)
    stamp = run.env.stamp() | origin(__file__)
    check(stamp, pilot=args.pilot)
    require(args.suite in CEILINGS or stamp["driver"] == stamp["commit"], "foreign suite driver")
    require(args.pilot or not stamp["dirty"], "dirty measurement tree")
    stamp["uuid"] = str(torch.cuda.get_device_properties(0).uuid)
    args.out.mkdir()
    write_once(args.out / "env.json", serial(stamp))
    interpreters = {}
    if catalog is not None:
        require(stamp["commit"] == catalog["commit"], "stale qualification source")
        write_once(args.out / "qualification.json.xz", payload)
        if args.suite == "holdout":
            write_once(args.out / "freeze.json", serial(freeze))
        for m, var in BACKENDS.items():
            if var and any(m in methods(catalog, w) for w in WORKLOADS):
                interpreters[m] = os.environ[var]
    elif args.suite not in studies and args.suite not in CEILINGS:
        interpreters["sglang-triton"] = os.environ["SGLANG_PYTHON"]
    if args.suite not in ("actions", "tails", *CEILINGS):
        interpreters["jq-r53"] = os.environ["R53_PYTHON"]
    if args.suite in ("priority", "history", "followup"):
        interpreters["jq-r52"] = os.environ["R52_PYTHON"]
    require(
        len({sys.executable, *(v for k, v in interpreters.items() if k.startswith("jq-"))})
        == 1 + sum(k.startswith("jq-") for k in interpreters),
        "separate native interpreters required",
    )
    bw = run.bandwidth.measure(0)
    keys = domains[args.suite]
    with ExitStack() as stack:
        pool = {}
        summary = stack.enter_context((args.out / "summary.csv").open("x", newline=""))
        writer = csv.writer(summary, lineterminator="\n")
        writer.writerow(FIELDS)
        selected = [args.pilot_index] if args.pilot else list(range(len(keys)))
        if args.pilot and keys[args.pilot_index] in BRIDGES:
            w, _, b = keys[args.pilot_index]
            selected.insert(0, keys.index((w, "natural", b)))
        for index in selected:
            key = keys[index]
            w, route, b = key
            if args.workload and args.workload != w:
                continue
            ds = run.Dataset(w, args.out / "inputs", args.seed)
            capture = ds.cache / f"layer0-{b}.pt"
            if route == "captured":
                require(
                    capture.is_file(),
                    "bridge requires a preceding internal admission in the same shard",
                )
                data = torch.load(capture, weights_only=True, map_location="cuda")
                job, _ = ds.job(b, "natural", check=True)
                del job["check"]
                job["data"] = str(capture)
                traffic = run.sol.traffic(run.routed(ds.spec, "external"), data["ids"], 0)
                traffic["partial_bytes_per_split"] = 0
                del data
            else:
                job, traffic = ds.job(b, route)
                if (
                    args.suite == "mechanisms"
                    and route == "natural"
                    and (w, "captured", b) in BRIDGES
                ):
                    job["capture_routing"] = str(capture)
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
            if catalog is not None:
                point["qualification"] = catalog["digest"]
                if args.suite == "holdout":
                    point["registration"] = registration
            if args.suite in studies:
                job["observe_actions"] = True
                groups = study_groups(args.suite)
            else:
                groups = groups_for(args.suite, key)
            for group in groups:
                workers = {}
                names = (
                    methods(catalog, w)
                    if catalog is not None and group == "release"
                    else EXPERIMENTS[group]
                )
                for m in names:
                    python = interpreters.get(m, sys.executable)
                    process = (python, m if catalog and not m.startswith("jq-") else None)
                    if process not in pool:
                        worker = run.Worker(python, "", cache=args.out / f"cache-{len(pool)}")
                        stack.callback(worker.close)
                        pool[process] = worker
                    workers[m] = pool[process]
                job["worker_pids"] = sorted(worker.proc.pid for worker in pool.values())
                print(index, key, group, flush=True)
                try:
                    session = collect(
                        job,
                        ds.spec,
                        workers,
                        group,
                        args.out,
                        traffic,
                        bw,
                        point=point,
                        catalog=catalog,
                    )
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
            if "construction" in groups:
                try:
                    point["comparison"] = paired_plans(
                        point["groups"], point["layers"], suite=args.suite
                    )
                except Exception as exc:
                    point["failure"] = dict(group="plan", message=str(exc))
                    write_once(args.out / f"failed-{index:04d}.json", serial(point))
                    raise
            write_once(args.out / f"point-{index:04d}.json", serial(point))


if __name__ == "__main__":
    main()
