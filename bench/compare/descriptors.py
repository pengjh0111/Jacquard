"""Diagnostic-only capture and replay of the direct bootstrap's geometry."""

import copy
import json
import re
import shutil
import struct
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import torch
from compare.diagnostics.resources import assemble
from compare.observations import sha
from jacquard import Engine, driver

INCLUDE = Path(__file__).parent / "diagnostics/descriptors.cuh"


def specialize(
    base: Path,
    read: bool | None,
    ceiling: int = 0,
    *,
    timeline: bool = False,
    retain: bool = False,
    protect: bool = False,
    loans: bool = False,
    source_log: bool = False,
    release: str | None = None,
    cyclic: int = 0,
    common: Path | None = None,
) -> driver.Artifact:
    # Normalize omitted and explicit defaults before consulting the cache.
    # Every matched control must reference the exact same assembled parent.
    return _image(
        base, read, ceiling, timeline, retain, protect, loans, source_log, release, cyclic, common
    )


@lru_cache(maxsize=16)
def _image(
    base: Path,
    read: bool | None,
    ceiling: int,
    timeline: bool,
    retain: bool,
    protect: bool,
    loans: bool,
    source_log: bool,
    release: str | None,
    cyclic: int,
    common: Path | None,
) -> driver.Artifact:
    manifest = json.loads((base / "manifest.json").read_text())
    if len(manifest["kernels"]) != 1 or manifest["runtime_bytes"] % 4:
        raise ValueError("descriptor diagnostic requires one aligned entry")
    out = tempfile.TemporaryDirectory(prefix="descriptor-")
    directory = Path(out.name)
    for file in (
        "kernel.cu",
        "schedule.json",
        "runtime.bin",
        "input.mlir",
        "probes.json",
        "policy.yaml",
        "device.json",
    ):
        shutil.copyfile(base / file, directory / file)
    options = [] if read is None else ["-include", str(INCLUDE)]
    if sum((retain, protect, loans, source_log, release is not None, bool(cyclic))) > 1:
        raise ValueError("diagnostic interventions must be isolated")
    if (common is None) != (not cyclic):
        raise ValueError("cyclic image needs a shared compilation base")
    if cyclic:
        schedule = json.loads((base / "schedule.json").read_text())
        cfg = schedule["compile"]
        tables = schedule["runtime"]["tables"]
        kernel = manifest["kernels"][0]
        # Force exactly one lease per unit and part with the regular
        # bootstrap formula. No product values or ready state are injected.
        if (
            read is not None
            or cyclic not in (1, 2, 3)
            or cfg["dispatch"] != "direct"
            or kernel["workers"] < 3
            or cfg["kernel"]["max_parts"] != 2
            or tables["sigma"] != (65536 if cyclic == 1 else 0)
            or any(v["cost"] != 1 for v in tables["lease_target"])
        ):
            raise ValueError(
                "cyclic placement requires fixed direct cuts and at least three workers"
            )
        if common != base or cyclic != 2:
            original = specialize(common, None, timeline=timeline, cyclic=2, common=common)
            if (directory / "kernel.cu").read_bytes() != (
                original.dir / "kernel.cu"
            ).read_bytes() or original.manifest["runtime_bytes"] != manifest["runtime_bytes"] + 4:
                raise ValueError("partition changed the compiled template or table extent")
            for file in ("kernel.cubin", "ptxas.log", "manifest.json"):
                shutil.copyfile(original.dir / file, directory / file)
            with (directory / "runtime.bin").open("ab") as stream:
                stream.write(struct.pack("<I", int(cyclic == 3)))
            return driver.Artifact(directory, copy.deepcopy(original.manifest), out)
        offset = manifest["runtime_bytes"] // 4 - (12 + kernel["threads"] // 32)
        options.extend(
            ["-include", str(INCLUDE.with_name("cyclic.cuh")), f"-DJQ_DIAG_CYCLIC={offset}"]
        )
        with (directory / "runtime.bin").open("ab") as stream:
            stream.write(bytes(4))
        manifest["runtime_bytes"] += 4
    if release is not None:
        if read is not None or release not in ("normal", "wide", "tight", "joined"):
            raise ValueError("release diagnostic needs a native image and one valid treatment")
        if timeline:
            options.append("-DJQ_DIAG_RELEASE")
        if release == "wide":
            options.append("-DJQ_DIAG_WIDE_ACK")
        if release == "joined":
            options.append("-DJQ_DIAG_JOINED")
        if release == "tight":
            options.append("-DJQ_DIAG_TIGHT_TICKETS")
    if source_log:
        if not timeline or read is not None:
            raise ValueError("source trace requires an ordinary timing image")
        options.append("-DJQ_DIAG_INPUT")
    if retain:
        if (
            read is not None
            or json.loads((base / "schedule.json").read_text())["compile"]["dispatch"] != "direct"
        ):
            raise ValueError("head retention requires the native direct plan")
        options.append("-DJQ_DIAG_RETAIN_HEAD")
    if loans:
        if not timeline or protect or read is not None:
            raise ValueError("loan diagnostics require an ordinary timing image")
        options.append("-DJQ_DIAG_LOAN_EVENTS")
    if protect:
        if read is not None:
            raise ValueError("reserve control requires ordinary dispatch")
        options.append("-DJQ_DIAG_PROTECT_RESERVE")
    if timeline:
        if read is False:
            raise ValueError("descriptor capture and timing require disjoint timestamp buffers")
        options.append("-DJQ_KERNEL_TIMING")
    if read:
        options.extend(
            ["-DJQ_READ_DESCRIPTORS", f"-DJQ_TABLE_WORDS={manifest['runtime_bytes'] // 4}"]
        )
    arch = manifest["target"]["nvcc_arch"]
    log = (
        assemble(driver, directory, arch, options, ceiling)
        if ceiling
        else driver._assemble(directory, arch, options)
    )
    (directory / "ptxas.log").write_text(log)
    if re.search(r"\bC75(?:07|08|09|10)\b", log):
        raise driver.CompileError(log)
    driver._resources(manifest, log)
    if ceiling and manifest["kernels"][0]["resources"]["registers"] > ceiling:
        raise ValueError("assembler ignored the requested ceiling")
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return driver.Artifact(directory, manifest, out)


def timed(function):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    value = function()
    end.record()
    end.synchronize()
    return value, start.elapsed_time(end) * 1000


def freeze(original: driver.Artifact, job: dict, data: dict, bind, meta: dict) -> tuple:
    n = job["layers"]
    capture = specialize(original.dir, False)
    replay = specialize(
        original.dir, True, job.get("register_cap", 0), timeline=job.get("timeline", False)
    )
    engine = Engine(capture, num_layers=n)
    bind(engine, True)
    cfg = capture.manifest
    grid = cfg["kernels"][0]["grid"]
    # Header plus aligned descriptors fit an independently bounded allocation.
    reserve = 65536 + 128 * cfg["plan_capacity"]
    buf = torch.zeros(9 * grid + reserve // 8, dtype=torch.int64, device="cuda")
    ts = buf[: grid * 9].view(grid, 9)
    raw = buf[grid * 9 :].view(torch.int32)
    valid = torch.tensor(len(data["x"]), device="cuda", dtype=torch.int32)
    original_bytes = cfg["runtime_bytes"]
    stats = []

    def capture_set():
        offsets = []
        records = []
        cursor = original_bytes + 4 * n
        for i in range(n):
            buf.zero_()

            def measure(i=i):
                return engine.observe(i, data["x"], valid, ts, data.get("ids"), data.get("weights"))

            result, elapsed = timed(measure)
            size, count = raw[:2].tolist()
            if not (
                0 < size <= reserve - 8 and 0 < count <= cfg["plan_capacity"] and size % 4 == 0
            ):
                raise ValueError("invalid descriptor capture")
            start = time.perf_counter_ns()
            offsets.append(cursor // 4)
            block = raw[2:].view(torch.uint8)[:size].cpu().numpy().tobytes()
            records.append(block)
            cursor += len(block)
            route = data["ids"] if "ids" in data else result[1]
            stats.append(
                dict(
                    layer=i,
                    count=count,
                    bytes=size,
                    capture_us=elapsed,
                    host_us=(time.perf_counter_ns() - start) / 1000,
                    ids=sha(route.cpu().contiguous().numpy().tobytes()),
                    descriptors=sha(block),
                )
            )
        return struct.pack(f"<{n}I", *offsets) + b"".join(records)

    normal = capture_set()
    changed = None
    if "graph_outputs" in job:
        data["x"].neg_()
        changed = capture_set()
        data["x"].neg_()
    del engine
    length = max(len(normal), len(changed or b""))
    folder = tempfile.TemporaryDirectory(prefix="snapshot-")
    directory = Path(folder.name)
    (directory / "kernel.cubin").hardlink_to(replay.dir / "kernel.cubin")
    (directory / "schedule.json").hardlink_to(replay.dir / "schedule.json")
    full = copy.deepcopy(replay.manifest)
    full["runtime_bytes"] += length
    with (directory / "runtime.bin").open("xb") as f:
        f.write((replay.dir / "runtime.bin").read_bytes())
        f.truncate(full["runtime_bytes"])
    engine = Engine(driver.Artifact(directory, full, folder), num_layers=n)
    bind(engine, False)

    def upload(source):
        host = torch.frombuffer(bytearray(source), dtype=torch.uint8).pin_memory()
        return timed(
            lambda: engine._table[original_bytes : original_bytes + len(source)].copy_(
                host, non_blocking=True
            )
        )[1]

    elapsed = upload(normal)
    if (
        engine._table[original_bytes : original_bytes + len(normal)].cpu().numpy().tobytes()
        != normal
    ):
        raise ValueError("descriptor upload")
    meta["descriptor"] = dict(
        blob=sha(normal),
        include=sha(INCLUDE.read_bytes()),
        bytes=len(normal),
        layers=n,
        capture=sha((capture.dir / "kernel.cubin").read_bytes()),
    )
    meta["preparation"] = dict(records=stats, upload_us=elapsed)

    def refresh(alternate: bool):
        if changed is None:
            raise ValueError("absent changed input capture")
        upload(changed if alternate else normal)

    return replay, engine, refresh
