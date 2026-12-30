"""Authoritative offline entry. A partial archive cannot establish a release gate."""

import argparse
import json
import lzma
import subprocess
import sys
import zlib
from pathlib import Path

from archive import check_suite, strict
from evidence import Reject, require
from matrix import ATTRIBUTION, GROUPS, SUITES
from protocols import contracts, fixed, workers
from relations import verify_views
from shared_check import describe, shared

HERE = Path(__file__).resolve().parent


def gate(root: Path, name: str) -> None:
    required = list(ATTRIBUTION)
    if name == "G1":
        required += ["regression", "holdout"]
    missing = [s for s in required if not (root / s).is_dir()]
    require(not missing, "missing suites " + ", ".join(missing))
    commits = set()
    drivers, captures = {}, set()
    for suite in required:
        seed = 7301 if suite == "regression" else 919
        if suite == "holdout":
            freeze = strict((root / "freeze.json").read_bytes())
            seed = freeze["seed"]
            require(
                seed not in (919, 7301, 15913) and freeze["commit"] in commits, "holdout freeze"
            )
        commits.update(
            check_suite(
                root / suite, suite, SUITES[suite], seed, drivers=drivers, captures=captures
            )
        )
    if name == "G1":
        from archive import serial
        from release import summarize

        require(
            (root / "freeze.json").read_bytes() == (root / "holdout/freeze.json").read_bytes(),
            "registration changed",
        )
        require(
            (root / "regression/qualification.json.xz").read_bytes()
            == (root / "holdout/qualification.json.xz").read_bytes(),
            "qualification changed",
        )
        for label, run_seed in (("regression", 7301), ("holdout", freeze["seed"])):
            observed = lzma.decompress((root / (label + ".json.xz")).read_bytes())
            require(
                observed == serial(summarize(root / label, label, run_seed)),
                "release table mismatch",
            )
    require(len(commits) == 1, "mixed source revisions")
    _, _, _, revision = verify_views(root / "typed", segmented=True)
    require(revision in commits, "stale typed traces")
    contracts(root / "contracts", revision, layout=True)
    workers(root / "workers", revision)
    fixed(root, revision)
    shared(root / "shared", revision)
    from gates import accept, obligations

    accept(root, revision)
    if name == "G1":
        from barriers.check import read
        from followup import reconcile
        from withdrawals import check as check_withdrawals

        reconcile(root, revision, freeze["seed"], drivers=drivers, captures=captures)
        check_withdrawals(root, revision)
        evidence = read(root / "detectors.json.xz", revision)
        require(not evidence["native"], "native sanitizer failures")
    obligations(root, name, revision)
    print(f"{name} evidence verified at {revision}")


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gate", choices=("G0", "G1"), default="G1")
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--claim-streams", type=Path, nargs=2, metavar=("STREAMS", "SMOKE"))
    mode.add_argument("--clock-pairs", type=Path)
    mode.add_argument("--extra-diagnostics", metavar="CODE_PREFIX")
    mode.add_argument("--smoke-projections", type=Path)
    mode.add_argument("--stream-pair", type=Path)
    mode.add_argument("--retirement", metavar="CODE_SHA")
    mode.add_argument("--page-reuse", metavar="CODE_SHA")
    mode.add_argument("--frame-handoff", metavar="CODE_SHA")
    mode.add_argument("--mechanism-shard", metavar="WORKLOAD")
    mode.add_argument("--regression-shard", metavar="WORKLOAD")
    mode.add_argument("--isolation", choices=("original", "full"))
    mode.add_argument("--visibility", metavar="CODE_SHA")
    mode.add_argument("--detectors", metavar="CODE_SHA")
    mode.add_argument("--storage", metavar="CODE_SHA")
    mode.add_argument("--wide-cross", metavar="CODE_SHA")
    mode.add_argument("--wide-repeat", metavar="CODE_SHA")
    mode.add_argument("--wide", metavar="CODE_SHA")
    mode.add_argument("--ack", metavar="CODE_SHA")
    mode.add_argument("--pairing", metavar="CODE_SHA")
    mode.add_argument("--sources", metavar="CODE_SHA")
    mode.add_argument("--default-cuts", metavar="CODE_SHA")
    mode.add_argument("--placement", metavar="CODE_SHA")
    mode.add_argument("--placement-history", action="store_true")
    mode.add_argument("--capture-windows", metavar="CODE_PREFIX")
    mode.add_argument("--inventory", action="store_true")
    mode.add_argument("--tail-summary", action="store_true")
    mode.add_argument("--priorities", action="store_true")
    mode.add_argument("--native-repeat", action="store_true")
    parser.add_argument("--interventions", action="store_true")
    mode.add_argument("--action-summary", action="store_true")
    mode.add_argument("--rotation", metavar="CODE_SHA")
    parser.add_argument("--clocks", type=Path)
    mode.add_argument("--service", metavar="CODE_SHA")
    mode.add_argument("--study", choices=("history", "priority", "actions", "tails"))
    parser.add_argument("--seed", type=int, default=7301)
    mode.add_argument("--shared", metavar="CODE_SHA")
    mode.add_argument("--shared-tail", metavar="CODE_SHA")
    mode.add_argument("--projections", metavar="WORKLOAD")
    mode.add_argument("--release", choices=("regression", "holdout"))
    mode.add_argument("--catalog", action="store_true")
    mode.add_argument("--rounding", type=Path, metavar="ORIGINAL")
    mode.add_argument("--paired", choices=("smoke", "mechanisms"))
    parser.add_argument("--summary", type=Path)
    mode.add_argument("--timeline", type=Path)
    mode.add_argument("--single-row", action="store_true")
    mode.add_argument("--retries", action="store_true")
    mode.add_argument("--retry-index", metavar="CODE_SHA")
    mode.add_argument("--clock-index", metavar="CODE_SHA")
    mode.add_argument("--qualification", metavar="METHOD")
    mode.add_argument("--tuning", metavar="CODE_SHA")
    parser.add_argument("--workload")
    parser.add_argument("--isolation-ref")
    parser.add_argument("--complete-projections", action="store_true")
    parser.add_argument("--dot", action="store_true")
    mode.add_argument("--views", action="store_true")
    parser.add_argument("--padded", action="store_true")
    parser.add_argument("--segmented", action="store_true")
    mode.add_argument("--protocols", metavar="CODE_SHA")
    mode.add_argument("--fixture", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--results", type=Path, default=HERE.parent / "results")
    args = parser.parse_args()
    if args.isolation_ref and not args.isolation:
        parser.error("--isolation-ref requires --isolation")
    if args.segmented and not args.views:
        parser.error("--segmented requires --views")
    if args.padded and not args.views:
        parser.error("--padded requires --views")
    if args.complete_projections and not args.projections:
        parser.error("--complete-projections requires --projections")
    if args.dot and not args.projections:
        parser.error("--dot requires --projections")
    if args.interventions and not args.native_repeat:
        parser.error("--interventions requires --native-repeat")
    if args.self_test:
        from ack.cross import faults as withdrawal_faults
        from barriers.check import faults as detector_faults
        from columns import faults as column_faults
        from event_codec import faults as event_faults
        from followup import faults as followup_faults
        from inventory import faults as inventory_faults
        from isolation import faults as isolation_faults
        from loans import faults as loan_faults
        from monitors import faults as monitor_faults
        from order.check import faults as order_faults
        from peers.catalog import faults as catalog_faults
        from projection_check import faults as projection_faults
        from regressions import faults as repeat_faults
        from release import faults as release_faults
        from retirement.check import faults as retirement_faults
        from retries.check import faults
        from selftest import self_test
        from service.check import faults as service_faults

        withdrawal_faults(HERE.parent / "results/wide-8e0ca8f.json.xz")
        retirement_faults(HERE.parent / "results/retirement-c269e11.json.xz")
        detector_faults(HERE.parent / "results/barriers-2acf65e.json.xz")
        monitor_faults(HERE.parent / "results/windows-8f61210.json.xz")
        order_faults()
        isolation_faults()
        event_faults()
        release_faults()
        catalog_faults(HERE.parent / "results/qualification-c912339.json.xz")
        column_faults()
        inventory_faults()
        followup_faults()
        projection_faults(HERE.parent / "results/W1-projections-8f61210.jsonl.xz")
        repeat_faults()
        service_faults()
        loan_faults()
        faults()
        self_test()
        print("Evidence self-test passed. No milestone gate was requested.")
    elif args.claim_streams:
        from order.streams import read

        print(json.dumps(read(*args.claim_streams, args.results, args.workload), allow_nan=False))
    elif args.extra_diagnostics:
        from gates import additional

        print(json.dumps(additional(args.results, args.extra_diagnostics), allow_nan=False))
    elif args.smoke_projections:
        from gates import smoke_populations

        print(json.dumps(smoke_populations(args.smoke_projections, args.results), allow_nan=False))
    elif args.clock_pairs:
        from gates import six

        print(json.dumps(six(args.clock_pairs, args.results), allow_nan=False))
    elif args.isolation:
        from isolation import evaluate

        print(
            json.dumps(
                evaluate(
                    args.results, original=args.isolation == "original", ref=args.isolation_ref
                ),
                allow_nan=False,
            )
        )
    elif args.retirement:
        from retirement.check import read

        report = read(args.results, args.retirement)
        print(json.dumps(report, allow_nan=False))
        require(not report["native"], "native retirement detector failures")
    elif args.page_reuse:
        from page_reuse.observe import require_clean, verify

        report = verify(strict(lzma.decompress(args.results.read_bytes())), args.page_reuse)
        print(json.dumps(report))
        require_clean(report)
    elif args.frame_handoff:
        from frames.observe import verify

        print(
            json.dumps(
                verify(strict(lzma.decompress(args.results.read_bytes())), args.frame_handoff)
            )
        )
    elif args.mechanism_shard:
        from attribution import summarize

        print(
            json.dumps(
                summarize(args.results, "mechanisms", workload=args.mechanism_shard),
                allow_nan=False,
            )
        )
    elif args.regression_shard:
        from release import regression_shard

        print(json.dumps(regression_shard(args.results, args.regression_shard), allow_nan=False))
    elif args.stream_pair:
        from streams.measure import pair

        print(json.dumps(pair(args.stream_pair, args.results)))
    elif args.visibility:
        from visibility.observe import verify

        failures = verify(strict(lzma.decompress(args.results.read_bytes())), args.visibility)
        print(json.dumps(failures))
        require(not failures, "visibility detector failures")
    elif args.detectors:
        from barriers.check import read

        report = read(args.results, args.detectors)
        print(json.dumps(report))
        require(not report["native"], "native sanitizer failures")
    elif args.storage:
        from storage.pack import verify

        print(
            json.dumps(
                verify(strict(lzma.decompress(args.results.read_bytes())), args.storage),
                allow_nan=False,
            )
        )
    elif args.wide_cross:
        from ack.cross import read

        print(json.dumps(read(args.results, args.wide_cross), allow_nan=False))
    elif args.wide_repeat:
        from ack.repeat import read

        print(json.dumps(read(args.results, args.wide_repeat), allow_nan=False))
    elif args.ack or args.wide:
        from ack.pack import verify

        print(
            json.dumps(
                verify(
                    strict(lzma.decompress(args.results.read_bytes())),
                    args.ack or args.wide,
                    broad=bool(args.wide),
                ),
                allow_nan=False,
            )
        )
    elif args.pairing:
        from pairing.pack import verify

        print(json.dumps(verify(args.results.read_bytes(), args.pairing), allow_nan=False))
    elif args.sources:
        from sources.pack import verify

        print(
            json.dumps(
                verify(strict(lzma.decompress(args.results.read_bytes())), args.sources),
                allow_nan=False,
            )
        )
    elif args.default_cuts:
        from placement.defaults import verify

        print(
            json.dumps(
                verify(strict(lzma.decompress(args.results.read_bytes())), args.default_cuts),
                allow_nan=False,
            )
        )
    elif args.placement:
        from placement.pack import verify

        print(json.dumps(verify(args.results, args.placement), allow_nan=False))
    elif args.placement_history:
        from placement.check import historical

        print(json.dumps(historical()))
    elif args.capture_windows:
        from monitors import check

        print(
            json.dumps(
                check(
                    args.results,
                    args.capture_windows,
                    args.results / f"windows-{args.capture_windows}.json.xz",
                )
            )
        )
    elif args.inventory:
        from inventory import check

        print(json.dumps(check(args.results)))
    elif args.priorities:
        from regressions import priority

        print(json.dumps(priority(args.results), allow_nan=False))
    elif args.tail_summary:
        from regressions import dispositions, join

        print(json.dumps(dispositions(join(args.results, interventions=True)), allow_nan=False))
    elif args.native_repeat:
        from regressions import join

        print(json.dumps(join(args.results, interventions=args.interventions), allow_nan=False))
    elif args.action_summary:
        from regressions import describe as action_summary
        from tail_check import read

        print(json.dumps(action_summary(read(args.results, "actions", args.seed)), allow_nan=False))
    elif args.rotation:
        from rotation.read import verify

        if not args.clocks:
            parser.error("--rotation needs --clocks")
        print(json.dumps(verify(args.results, args.clocks, args.rotation), allow_nan=False))
    elif args.service:
        from service.check import verify

        print(json.dumps(verify(args.results, args.service), allow_nan=False))
    elif args.study:
        from tail_check import read

        print(json.dumps(read(args.results, args.study, args.seed), allow_nan=False))
    elif args.tuning:
        from peer_archive import check_search

        records = strict(lzma.decompress(args.results.read_bytes()))
        print(json.dumps(check_search(records, args.tuning), allow_nan=False))
    elif args.qualification:
        from qualification import verify

        rows = verify(args.results, args.qualification, args.workload)
        for key, ok in rows.items():
            print(key, "admitted" if ok else "excluded")
        require(all(rows.values()), "excluded admission points")
    elif args.projections:
        from projection_check import verify

        print(
            json.dumps(
                verify(
                    args.results, args.projections, dot=args.dot, complete=args.complete_projections
                ),
                allow_nan=False,
            )
        )
    elif args.rounding:
        from rounding.check import verify

        print(json.dumps(verify(args.rounding, args.results), allow_nan=False))
    elif args.catalog:
        from peers.catalog import classify

        print(json.dumps(classify(args.results.read_bytes()), allow_nan=False))
    elif args.release:
        from release import verify

        print(
            json.dumps(
                verify(args.results, args.release, args.seed, args.summary),
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
    elif args.paired:
        from attribution import verify

        print(
            json.dumps(
                verify(args.results, args.paired, args.summary),
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
    elif args.clock_index:
        from clock_index import verify

        print(json.dumps(verify(args.results, args.clock_index), allow_nan=False))
    elif args.retry_index:
        from retries.index import read

        print(json.dumps(read(args.results, args.retry_index), allow_nan=False))
    elif args.retries:
        from retries.check import verify

        print(json.dumps(verify(args.results), allow_nan=False))
    elif args.single_row:
        from single_row.check import verify

        print(json.dumps(verify(args.results), allow_nan=False))
    elif args.timeline:
        from causality import compare, fault_checks
        from timeline.records import opened

        with opened(args.timeline) as folder:
            observations = compare(folder)
            fault_checks(folder / "jq-f1")
        print(json.dumps(observations, allow_nan=False))
    elif args.protocols:
        contracts(args.results / "contracts", args.protocols)
        workers(args.results / "workers", args.protocols)
        fixed(args.results, args.protocols)
        print("Compiler contracts, service controls and worker trace checks passed")
    elif args.shared_tail:
        from shared_check import repeated

        describe(repeated(args.results, args.shared_tail))
    elif args.shared:
        describe(shared(args.results / "shared", args.shared))
    elif args.views:
        n, early, total, revision = verify_views(
            args.results / "typed", padded=args.padded, segmented=args.segmented
        )
        if args.segmented:
            from relations import segment_faults

            segment_faults(args.results / "typed")
        print(f"D1 and D2: {n} traces, {early}/{total} early issues, {revision}")
    elif args.fixture:
        from selftest import KEYS

        check_suite(args.fixture, "fixture", KEYS, 919, tuple(GROUPS))
        print("Synthetic fixture accepted")
    else:
        gate(args.results, args.gate)


if __name__ == "__main__":
    try:
        main()
    except KeyError as exc:
        print(f"rejected: missing field {exc}", file=sys.stderr)
        sys.exit(2)
    except (
        Reject,
        TypeError,
        ValueError,
        OSError,
        zlib.error,
        lzma.LZMAError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"rejected: {exc}", file=sys.stderr)
        sys.exit(2)
