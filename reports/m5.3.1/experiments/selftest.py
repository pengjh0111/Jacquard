"""Positive and single-fault archives for the same offline reconstruction code."""

import base64
import copy
import csv
import gzip
import hashlib
import io
import itertools
import lzma
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

from archive import FIELDS, check_bridges, mechanism_keys, pack, point_record, serial, strict
from bundle import unpack
from compact import faults as column_faults
from evidence import Reject, check_error, check_schedule, require
from matrix import GROUPS, R53, SMOKE, patch
from rotation.read import faults as frame_faults

HERE = Path(__file__).resolve().parent
KEYS = SMOKE[:2]
H = "a" * 64
CODE = "b" * 40


def fixture(key: tuple) -> tuple:
    n = key[2]
    x = dict(shape=[n, 2048], dtype="torch.bfloat16", sha256=H)
    point = dict(
        kind="fixture",
        suite="fixture",
        key=key,
        seed=919,
        dirty=False,
        commit=CODE,
        uuid="test",
        layers=2,
        groups={},
    )
    captures = itertools.count()

    def capture():
        return f"{n}-{next(captures)}"

    def observation(method):
        info = dict(
            uuid="test",
            valid=n,
            weights=[dict(jq_w13=x, jq_w2=x, jq_w_router=x)] * 2,
            inputs=dict(x=x),
        )
        run = dict(identity=info, capture=capture(), method=method, graph=True, calls=4)
        if method.startswith("jq-"):
            info.update(commit=R53 if method == "jq-r53" else CODE, dirty=False, extension=H)
            configuration = patch(method)
            run.update(patch=configuration, source="manual" if configuration else "default")
            resolved = copy.deepcopy(configuration or patch("jq-f1"))
            resolved.update(schema=7 if method == "jq-r53" else 9, limits=dict(max_tokens=16))
            resolved["limits"].update(record_stride=16, workers=1, shared_intermediate=0)
            resolved["compile"].update(
                controllers=0,
                kernel=dict(threads=256),
                variants=[dict(family="row", N=8, S=1)],
                entries=[dict(widths=[8], end=16)],
            )
            rt = resolved["runtime"]
            rt["ablation"].update(capability_masks=[255] * 8, strategy="auto")
            rt.update(
                worker=dict(poll=1, spin=0),
                debug=dict(timeout_ms=100, delay_ns=0),
                lease=dict(min_per_worker=1),
                prefetch=dict(w2_pages=1),
                pool=dict(preissue=dict(depth=1, fragments=1)),
                mode_lookahead=1,
                mode_hysteresis=2,
                control=dict(
                    alpha=1,
                    move_limit=1,
                    horizon=1,
                    pool_threshold=1,
                    spin=1,
                    initial_rate=1,
                    min_time=1,
                    hysteresis=[dict(end=16, ns=4)],
                ),
                tables=dict(
                    mode=[0],
                    reconf=2,
                    feed=["self"],
                    sigma=0,
                    static_load=[0, 0],
                    lease_target=[dict(end=16, cost=7)],
                    strategy=[dict(end=16, width=8, S=1, kind="packed")],
                    chain_fixed=[10, 20],
                    merge_cost=[1, 2],
                    page_cost=[2, 5],
                    up_source_cost=[3, 4],
                ),
            )
            words = (
                [0, 1, 100, 0, 0, 0, 1, 1, 1, 1, 1, 0]
                + [255] * 8
                + [0, 0]
                + [7] * 17
                + [0x03010008, 3, 5, 11, 22, 0] * 17
                + [1, 1, 2, 2]
                + [0] * 512
                + [int(method == "jq-migrate")]
                + [1] * 7
                + [4] * 17
            )
            binary = struct.pack(f"<{len(words)}I", *words)
            files = dict.fromkeys(
                (
                    "kernel.cu",
                    "kernel.cubin",
                    "manifest.json",
                    "schedule.json",
                    "input.mlir",
                    "device.json",
                    "policy.yaml",
                    "probes.json",
                ),
                H,
            )
            files["runtime.bin"] = hashlib.sha256(binary).hexdigest()
            run.update(
                artifact=dict(
                    files=files,
                    resolved=resolved,
                    resources=[dict(threads=256)],
                    runtime=base64.b64encode(zlib.compress(binary)).decode(),
                )
            )
        else:
            info.update(version="fixture")
            run.update(source="tuned", config=dict(shape=1))
        return run

    summary = []
    for group, methods in GROUPS.items():
        admission = {}
        table = {}
        for method in methods:
            run = observation(method)
            indices = list(itertools.product(range(2), range(2), range(2))) + [(2, 1, 1), (3, 1, 1)]
            errors = [
                dict(
                    index=i,
                    valid=n,
                    legal=n,
                    illegal=[],
                    invalid_score=[],
                    x="c" * 64 if i[0] == 3 else H,
                    output=H,
                    reference=H,
                    ids=H,
                    weights=H,
                    witness=[[0, 1.0, 1.0]] * 4,
                    metrics=dict(
                        reference_max=1.0,
                        max_abs=0.0,
                        normalized=0.0,
                        relative=0.0,
                        elements=n * 2048,
                        outside=0,
                        nonfinite=0,
                        rtol=0.01,
                        atol=0.01,
                        passed=True,
                    ),
                )
                for i in indices
            ]
            admission[method] = dict(run=run, errors=errors)
            runs = [
                dict(
                    copy.deepcopy(run),
                    capture=capture(),
                    warmup=5,
                    events_ms=[0.04] * 50,
                    samples_us=[10.0] * 50,
                )
                for _ in range(2)
            ]
            table[method] = dict(
                observations=runs,
                source=run["source"],
                graph=True,
                rounds=[10.0, 10.0],
                median=10.0,
                p10=10.0,
                p90=10.0,
            )
            summary.append([*key, 919, group, 0, method, 10.0, 10.0, 10.0, 10.0, 10.0, False])
        sequence = [
            [m, table[m]["observations"][d]["capture"]]
            for d in range(2)
            for m in (methods[::-1] if d else methods)
        ]
        attempt = dict(results=table, order=list(methods), sequence=sequence, drift=[])
        point["groups"][group] = dict(admission=admission, attempts=[attempt])
    return point, summary


def verify_fixture(path: Path, diagnostic: str | None) -> None:
    result = subprocess.run(
        [sys.executable, "-O", str(HERE / "verify.py"), "--fixture", str(path)],
        text=True,
        capture_output=True,
    )
    if diagnostic is None:
        if result.returncode:
            raise RuntimeError(result.stderr)
    elif result.returncode != 2 or f"rejected: {diagnostic}" not in result.stderr:
        raise RuntimeError(f"expected {diagnostic}, got {result.returncode} {result.stderr}")
    print(path.name, diagnostic or "accepted")


def protocol_faults() -> None:
    """Reopen real commits, then independently remove or substitute one witness."""
    root = HERE.parent / "results"
    protocols = root / "segments-8f61210"
    control = "C2.json.gz"
    row = strict(gzip.decompress((protocols / "contracts" / control).read_bytes()))
    sha = row["stamp"]["commit"]

    def invoke(folder, option, reason=None):
        args = [sys.executable, "-O", str(HERE / "verify.py"), "--results", str(folder), *option]
        result = subprocess.run(args, text=True, capture_output=True)
        if result.returncode != (2 if reason else 0) or (
            reason and "rejected: " + reason not in result.stderr
        ):
            raise RuntimeError(
                f"{option} expected {reason}, got {result.returncode} {result.stderr}"
            )
        print(option[0], reason or "accepted")

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shutil.copytree(protocols / "typed", folder / "typed")
        unpack(protocols / "shared", folder / "shared")
        unpack(protocols / "workers", folder / "workers")
        for name in ("contracts", "fixed"):
            shutil.copytree(protocols / name, folder / name)
        for option in (["--views", "--segmented"], ["--protocols", sha], ["--shared", sha]):
            invoke(folder, option)
        bundle = folder / "typed/records.json.xz"
        contents = strict(lzma.decompress(bundle.read_bytes()))
        del contents["W1-internal/cut2/native.json.gz"]
        bundle.write_bytes(lzma.compress(serial(contents)))
        invoke(folder, ["--views", "--segmented"], "missing typed trace")

        def damage(file, reason, change):
            original = file.read_bytes()
            data = strict(gzip.decompress(original))
            change(data)
            changed = serial(data)
            if changed == serial(strict(gzip.decompress(original))):
                raise RuntimeError("fault not injected " + reason)
            try:
                file.write_bytes(gzip.compress(changed))
                invoke(folder, ["--protocols", sha], reason)
            finally:
                file.write_bytes(original)

        def replace_feed(record):
            before, after = record["before"], record["after"]
            old = zlib.decompress(base64.b64decode(before["words"]))
            image = bytearray(zlib.decompress(base64.b64decode(after["words"])))
            # Restore the token-major supplier from the original device table,
            # preserving the new prices, service request and schedule.
            token = after["table"]["strategy"][0]["token_rows"]
            index = len(image) // 4 - after["limits"]["max_tokens"] - 9 - 256 + 128 + token // 64
            image[index * 4 : (index + 1) * 4] = old[index * 4 : (index + 1) * 4]
            after["words"] = base64.b64encode(zlib.compress(image)).decode()

        def duplicate(record):
            leases = record["before"]["routed"]
            leases.append(leases[0])

        def charge(record):
            record["after"]["routed"][0][8] += 1

        def change_executor(record):
            fields = record["fields"]
            job = next(r for r in record["trace"] if r[fields.index("kind")] == 4)
            job[fields.index("warp")] = len(record["masks"])

        suite = folder / "contracts/contracts.json.gz"
        damage(
            suite,
            "probe diagnostic bad_after",
            lambda d: d["cases"]["bad_after"].update(expected="parse", observed="parse error"),
        )
        damage(suite, "suffix source bad_after", lambda d: d["cases"]["bad_after"].update(stage=9))
        damage(
            suite, "schedule path old", lambda d: d["cases"]["update_old"].update(incremental=False)
        )
        damage(suite, "probe diagnostic drop_slots", lambda d: d["cases"]["drop_slots"].pop("exit"))
        image = folder / "contracts" / control
        worker = folder / "workers/W1/delegate.json.gz"
        damage(image, "C2 encoded provider", replace_feed)
        damage(image, "C2 routed coverage", duplicate)
        damage(image, "C2 requested provider", lambda d: d.update(request={}))
        damage(image, "C2 routed price", charge)
        damage(worker, "D3 invocation identity", lambda d: d["stamp"].update(uuid="unrelated"))
        damage(worker, "D3 executor eligibility", change_executor)
        damage(worker, "D3 output", lambda d: d.update(output=hashlib.sha256(b"other").hexdigest()))
        row["after"]["table"] = row["before"]["table"]
        (folder / "contracts" / control).write_bytes(gzip.compress(serial(row)))
        invoke(folder, ["--protocols", sha], "C2 stale resolved table")

        # Confirm that the public gate reaches both semantic readers before
        # rejecting the historical packet's missing graph observations.
        from reassemble import restore

        staged = folder / "staged"
        restore(root / "staged-8f61210/members.json", staged)
        invoke(staged, ["--gate", "G1"], "missing suites regression, holdout")
        invoke(staged, ["--gate", "G0"], "missing admission nodes in 115 points")

        def tamper(directory, option, reason, mutate, index=0):
            # Reseal both dictionary and shard. The consumer must reject the
            # changed evidence rather than a stale hash or an unrelated error.
            from compact import encode

            path = directory / "points-0000.jsonl.xz"
            manifest = directory / "sha256.json"
            original, hashes = path.read_bytes(), manifest.read_bytes()
            rows = lzma.decompress(original).splitlines()
            point = point_record(rows[index])
            before = serial(point)
            mutate(point)
            require(before != serial(point), "empty provenance mutation")
            rows[index] = serial(encode(point))
            data = lzma.compress(b"\n".join(rows) + b"\n", preset=0)
            try:
                path.write_bytes(data)
                manifest.write_bytes(
                    serial(strict(hashes) | {path.name: hashlib.sha256(data).hexdigest()})
                )
                invoke(staged if option[0] == "--gate" else directory, option, reason)
            finally:
                path.write_bytes(original)
                manifest.write_bytes(hashes)

        def telemetry(point):
            point["groups"]["release"]["attempts"][0]["clocks"][0][0]["power.draw"] = "Infinity"

        def strip_driver(point):
            for field in ("driver", "driver_dirty", "driver_sha256"):
                del point[field]

        def reuse(point):
            with lzma.open(staged / "smoke/points-0000.jsonl.xz", "rb") as stream:
                parent = point_record(next(stream))
            arm = parent["groups"]["selection"]["admission"]["jq-f1"]["run"]
            point["groups"]["construction"]["admission"]["jq-f0"]["run"]["capture"] = arm["capture"]

        gate = ["--gate", "G0"]
        for reason, change in (
            ("measurement driver", strip_driver),
            ("measurement driver", lambda p: p.update(driver_dirty=True)),
            ("measurement driver", lambda p: p.update(driver_sha256="")),
            ("foreign suite driver", lambda p: p.update(driver=R53)),
            (
                "measurement command",
                lambda p: p.update(command=p["command"].replace("919", "7301")),
            ),
            ("invalid telemetry", telemetry),
        ):
            tamper(staged / "smoke", gate, reason, change)
        tamper(
            staged / "smoke",
            gate,
            "mixed measurement driver digests",
            lambda p: p.update(driver_sha256=H),
            index=1,
        )
        tamper(staged / "mechanisms", gate, "admission identity", reuse)
        release = folder / "regression"
        shutil.copytree(root / "regression-W1-8f61210", release)
        tamper(release, ["--regression-shard", "W1"], "measurement driver", strip_driver)

        for broken, reason in ((bundle, "missing typed trace"), (image, "C2 stale resolved table")):
            target = staged / broken.relative_to(folder)
            original = target.read_bytes()
            try:
                target.write_bytes(broken.read_bytes())
                invoke(staged, ["--gate", "G0"], reason)
            finally:
                target.write_bytes(original)

        record = next((folder / "shared").glob("*.json.gz"))
        data = strict(gzip.decompress(record.read_bytes()))
        data["attempts"][0]["runs"][0]["events_ms"].pop()
        record.write_bytes(gzip.compress(serial(data)))
        invoke(folder, ["--shared", sha], "shared timing")
        packed = root / "single-row-26b0052" / "W1-natural.json.xz"
        invoke(packed, ["--single-row"])
        record = strict(lzma.decompress(packed.read_bytes()))
        packet = record["jq-f1"]["blocks"][1]["packets"][0]
        packet["118"] = packet["118"][16:]
        damaged = folder / "missing-hit.json.xz"
        damaged.write_bytes(lzma.compress(serial(record)))
        invoke(damaged, ["--single-row"], "physical single-row eligibility")
        smoke = root / "smoke-dcaf0d5"
        physical = root / "physical-repeat-dcaf0d5.json.xz"
        invoke(smoke, ["--clock-pairs", str(physical)])
        for name, reason in (
            ("first_issue", "trace phase order"),
            ("union", "trace interval union"),
        ):
            records = strict(lzma.decompress(physical.read_bytes()))
            layer = records[0]["arms"][0]["layers"][0]
            if name == "union":
                del layer["union"]["supply"]
            else:
                layer[name] = layer["duration"] + 1
            bad = folder / (name + ".json.xz")
            bad.write_bytes(lzma.compress(serial(records)))
            invoke(smoke, ["--clock-pairs", str(bad)], reason)
        streams = root / "streams-dcaf0d5.json.xz"
        mechanisms = root / "mechanisms-dcaf0d5"
        invoke(mechanisms, ["--claim-streams", str(streams), str(smoke)])
        entries = strict(lzma.decompress(streams.read_bytes()))
        entries[0]["arms"]["jq-f0"][0]["trace"] = hashlib.sha256(b"other").hexdigest()
        bad = folder / "swapped.json.xz"
        bad.write_bytes(lzma.compress(serial(entries)))
        invoke(mechanisms, ["--claim-streams", str(bad), str(smoke)], "foreign physical trace")
        current = root / "smoke-8f61210"
        packet = root / "distribution-8f61210.jsonl.xz"
        invoke(current, ["--smoke-projections", str(packet)])
        invoke(smoke, ["--smoke-projections", str(packet)], "projection origin")
        missing = folder / "missing-case.jsonl.xz"
        rows = lzma.decompress(packet.read_bytes()).splitlines(keepends=True)
        missing.write_bytes(lzma.compress(b"".join(rows[:-1])))
        invoke(current, ["--smoke-projections", str(missing)], "projection population count")
        for gate in ("G0", "G1"):
            invoke(folder, ["--gate", gate], "missing suites")
        # G0 must not read the release folders. Make the shared inputs present
        # but deliberately incomplete so that the next exact error is observable.
        from matrix import ATTRIBUTION

        source = folder / "collect"
        dest = folder / "packet"
        for label in ATTRIBUTION:
            (source / label).mkdir(parents=True)
        for gate, reason in (
            ("G0", "missing summary smoke"),
            ("G1", "missing suites regression, holdout"),
        ):
            result = subprocess.run(
                [
                    sys.executable,
                    "-O",
                    str(HERE / "archive.py"),
                    "--gate",
                    gate,
                    "--lab",
                    str(source),
                    "--out",
                    str(dest),
                ],
                capture_output=True,
                text=True,
            )
            if (
                result.returncode != 1
                or result.stderr.strip() != "archive rejected: " + reason
                or dest.exists()
            ):
                raise RuntimeError(f"{gate} archive rejection: {result.stderr}")
            print(gate, reason)


def schedule_faults() -> None:
    root = HERE.parent / "results/smoke-8f61210"
    points = []
    for path in sorted(root.glob("points-*.jsonl.xz")):
        with lzma.open(path, "rb") as stream:
            points.extend(point_record(line) for line in stream)
    for w in ("W1", "W5"):
        point = next(r for r in points if r["key"][0] == w)
        run = point["groups"]["selection"]["admission"]["jq-f2"]["run"]
        check_schedule(run, "jq-f2")
        image = run["artifact"]
        doc = image["resolved"]
        raw = zlib.decompress(base64.b64decode(image["runtime"]))
        first = 12 + len(doc["runtime"]["ablation"]["capability_masks"])
        target = first + 2 * (doc["limits"]["workers"] - doc["compile"]["controllers"])
        slot = target + doc["limits"]["max_tokens"] + 1
        controller = len(raw) // 4 - doc["limits"]["max_tokens"] - 9
        index = controller - 516
        changes = {
            10: "runtime header",
            12: "capability masks",
            first: "static load",
            target + 1: "cost",
            slot + 7: "routed price",
            index: "mode",
            index + 4 + 1: "mode gain",
            controller - 256 + 1: "provider",
            controller + 1: "controller",
            controller + 8: "ns",
        }
        if doc["limits"]["shared_intermediate"]:
            changes[slot + 1] = "shared price"
        for i, reason in changes.items():
            data = bytearray(raw)
            data[i * 4] ^= 1
            changed = copy.deepcopy(run)
            result = changed["artifact"]
            result["runtime"] = base64.b64encode(zlib.compress(data)).decode()
            result["files"]["runtime.bin"] = hashlib.sha256(data).hexdigest()
            try:
                check_schedule(changed, "jq-f2")
            except Reject as exc:
                require(str(exc) == "encoded " + reason, "wrong runtime word diagnostic")
            else:
                raise Reject("accepted altered " + reason)
            print(w, "runtime word", i, reason)


def bridge_faults() -> None:
    keys = set(mechanism_keys("W1"))
    natural = ("W1", "natural", 1)
    captured = ("W1", "captured", 1)
    records = {k: (k[0], k[2]) for k in keys}
    check_bridges(records, keys)
    for reason in ("missing natural parent", "captured route mismatch"):
        changed = records.copy()
        if reason.startswith("missing"):
            del changed[natural]
        else:
            changed[captured] = records["W1", "natural", 16]
        try:
            check_bridges(changed, set(changed))
        except Reject as exc:
            if str(exc) != reason:
                raise
        else:
            raise RuntimeError("accepted " + reason)
        print("mechanism", reason)


def self_test() -> None:
    schedule_faults()
    bridge_faults()
    frame_faults()
    column_faults()
    protocol_faults()
    subprocess.run(
        [sys.executable, "-O", str(HERE.parents[2] / "tests/python/test_plancheck.py")], check=True
    )
    for bad in (b"NaN", b"Infinity", b"-Infinity", b"1e9999"):
        try:
            strict(bad)
        except Reject as exc:
            if str(exc) != "nonfinite value":
                raise
        else:
            raise AssertionError(f"accepted nonfinite {bad!r}")
    check_error(
        dict(
            legal=0,
            valid=0,
            illegal=[],
            invalid_score=[],
            witness=[],
            metrics=dict(
                reference_max=0.0,
                max_abs=0.0,
                normalized=0.0,
                relative=0.0,
                elements=0,
                outside=0,
                nonfinite=0,
                rtol=0.01,
                atol=0.0,
                passed=True,
            ),
        ),
        0,
        2048,
    )
    base, summary = zip(*(fixture(key) for key in KEYS), strict=True)
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(FIELDS)
    writer.writerows(itertools.chain.from_iterable(summary))
    csv_bytes = stream.getvalue().encode()
    cases = {
        "positive": None,
        "E01": "oracle max_abs",
        "E02": "layer coverage",
        "E03": "round median",
        "E04": "requested schedule",
        "E05": "pooled p10",
        "E06": "point coverage",
        "E07": "router coverage",
        "E08": "sample count",
        "nonfinite": "invalid event",
        "input": "admission and timing identity",
        "uuid": "device or valid",
        "eager": "non-graph method",
        "schedule": "runtime words",
        "replay": "layer coverage",
        "unstable": "replay mismatch",
        "cache": "native revision",
        "tuning": "tuning provenance",
        "direction": "ABBA order",
        "csv": "summary mismatch",
        "missing-table": "file inventory",
        "schema": "missing field",
        "mix": "capture reuse",
        "empty": "missing inventory",
        "unreported": "experiment coverage",
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name, diagnostic in cases.items():
            data = list(copy.deepcopy(base))
            groups = data[0]["groups"]
            release = groups["release"]
            item = release["admission"]["jq-default"]
            row = item["errors"][0]
            attempt = release["attempts"][0]
            table = attempt["results"]["jq-default"]
            obs = table["observations"][0]
            if name == "E01":
                row["metrics"]["max_abs"] = 100
            if name == "E02":
                item["errors"].clear()
            if name == "E03":
                table["rounds"] = [20.0, 20.0]
            if name == "E04":
                for p in data:
                    p["groups"]["migration"]["admission"]["jq-migrate"]["run"]["patch"] = None
            if name == "E05":
                for p in data:
                    record = p["groups"]["construction"]["attempts"][0]["results"]["jq-f0"]
                    for k in ("p10", "median", "p90"):
                        record[k] *= 0.8
            if name == "E06":
                data.pop()
            if name == "E07":
                row["legal"] = 0
            if name == "E08":
                obs["events_ms"].pop()
            if name == "input":
                obs["identity"]["inputs"]["x"]["sha256"] = "f" * 64
            if name == "uuid":
                item["run"]["identity"]["uuid"] = "other"
            if name == "eager":
                table["graph"] = False
            if name == "schedule":
                item["run"]["artifact"]["resolved"]["runtime"]["phi"] = 1
            if name == "replay":
                row["index"] = [0, 1, 0]
            if name == "unstable":
                row["output"] = f"{int(row['output'], 16) ^ 1:064x}"
            if name == "cache":
                item["run"]["identity"]["commit"] = R53
            if name == "tuning":
                release["admission"]["sglang-triton"]["run"]["source"] = "untuned"
            if name == "direction":
                attempt["sequence"].reverse()
            if name == "unreported":
                del groups["construction"]
            if name == "schema":
                del item["run"]["artifact"]["resolved"]["schema"]
            if name == "mix":
                obs["capture"] = item["run"]["capture"]
            if name == "nonfinite":
                obs["events_ms"][1] = -1
            path = Path(tmp) / name
            if name == "empty":
                path.mkdir()
            else:
                pack(path, data, csv_bytes if name != "csv" else csv_bytes + b"duplicate\n")
            if name == "missing-table":
                (path / "summary.csv").unlink()
            verify_fixture(path, diagnostic)
