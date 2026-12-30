"""Replay the actual expert populations through one projection implementation at four grids."""

import argparse
import hashlib
import lzma
from functools import partial
from pathlib import Path
from statistics import median

import jacquard as jq
import torch
from archive import serial, strict, write_once
from archive import shard as source_shard
from compare import run
from compare.admission import error_record
from compare.diagnostics.nodes import Capture
from compare.diagnostics.projections import Projection, build
from compare.observations import inputs, tensor
from distribution.check import CASES, faults, verify
from driver_stamp import origin
from evidence import check_point, require
from jqbench.engines import routed
from jqbench.timing import time_calls
from matrix import SUITES, groups_for, patch


def group(lib, x, w13, w2, scores, width):
    h, i = w2.shape
    gate, up = w13.chunk(2)
    weights = torch.stack([t.reshape(-1, 8, h) for t in (gate, up)], 1).reshape(-1, h)
    ref = torch.nn.functional.silu(x.double() @ gate.double().T) * (x.double() @ up.double().T)
    data = dict(
        x=x,
        w13=weights,
        w2=w2,
        scores=scores,
        slots=torch.empty_like(x),
        hidden=torch.empty_like(ref, dtype=x.dtype),
    )
    op = Projection(lib, data, width)
    spec = dict(
        m=len(x),
        tokens=op.tokens,
        cols=op.outputs,
        resources=op.resources,
        up=op.tasks(True),
        down=op.tasks(False),
        menu=list(op.menu(isolate=True)),
        single=op.single,
        budget=op.reserved,
        x=tensor(x),
        scores=tensor(scores),
        w13=tensor(weights),
        w2=tensor(w2),
    )
    return op, ref.bfloat16(), spec


def output(parts, phase):
    return torch.cat(
        [op.data["hidden" if phase == "up" else "slots"].flatten() for op, _, _ in parts]
    )


def invoke(parts, index, capture, launches):
    for op, _, row in parts:
        op.run(*row["menu"][index][2:])
    # Observe the actual measured graph during capture, outside event timing.
    if torch.cuda.is_current_stream_capturing():
        launches.append(capture.delta())


def replay(layers, out: Path, stamp: dict, attempt: int):
    menu = layers[0][0][2]["menu"]
    baseline = {}
    rows = []
    for index in [*range(len(menu)), *reversed(range(len(menu)))]:
        level, phase, *_ = menu[index]
        capture = Capture(torch.cuda.current_stream().cuda_stream)
        launches = []
        calls = [partial(invoke, layer, index, capture, launches) for layer in layers]
        valid = ("up", "down") if phase == "both" else (phase,)
        for parts, call in zip(layers, calls, strict=True):
            for op, _, _ in parts:
                for name in valid:
                    op.data["hidden" if name == "up" else "slots"].fill_(float("nan"))
            call()
        errors = []
        for layer, parts in enumerate(layers):
            checks = {}
            for name in valid:
                actual = output(parts, name)
                if (layer, name) not in baseline:
                    targets = []
                    for op, ref, _ in parts:
                        if name == "up":
                            target = ref
                        else:
                            data = op.data
                            target = (ref.double() @ data["w2"].double().T) * data["scores"][
                                :, None
                            ]
                        targets.append(target.flatten())
                    expected = torch.cat(targets)
                    try:
                        checked = error_record(actual, expected)
                    except (AssertionError, ValueError) as exc:
                        import json

                        from distribution.diagnose import discrepancies

                        report = dict(
                            stamp=stamp,
                            layer=layer,
                            attempt=attempt,
                            level=level,
                            phase=name,
                            reason=str(exc),
                            **discrepancies(parts, name, actual, expected),
                        )
                        # A nonfinite value is evidence of failure. Preserve it
                        # as text in the failure archive rather than JSON NaN.
                        import math

                        for row in report["rows"]:
                            for field, values in row.items():
                                if isinstance(values, list):
                                    row[field] = [v if math.isfinite(v) else str(v) for v in values]
                        write_once(out / "failure.json", serial(report))
                        print(
                            json.dumps(
                                {k: report[k] for k in ("layer", "level", "phase", "outside")}
                            )
                        )
                        raise
                    baseline[layer, name] = dict(
                        output=tensor(actual)["sha256"],
                        reference=tensor(expected)["sha256"],
                        **checked,
                    )
                digest = tensor(actual)["sha256"]
                require(
                    baseline[layer, name]["output"] == digest, "projection changed across levels"
                )
                checks[name] = digest
            errors.append(checks)
        before = run.clocks()
        timing = time_calls(calls * 2, raw=True)
        after = run.clocks()
        for parts, checks in zip(layers, errors, strict=True):
            require(
                not torch.cat([op.counters.flatten() for op, _, _ in parts]).any(), "counter leak"
            )
            for name in valid:
                require(
                    tensor(output(parts, name))["sha256"] == checks[name],
                    "projection replay changed",
                )
        rows.append(
            dict(
                launches=launches,
                level=level,
                phase=phase,
                before=before,
                after=after,
                outputs=errors,
                timing=timing,
            )
        )
    return rows, [{name: baseline[i, name] for name in ("up", "down")} for i in range(len(layers))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=int, choices=range(len(CASES)), required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    w, route, b = key = CASES[args.case]
    suite = "smoke" if key in SUITES["smoke"] else "mechanisms"
    root = source_shard(args.lab / suite, w)
    file = root / f"point-{SUITES[suite].index(key):04d}.json"
    point = strict(file.read_bytes())
    require(
        tuple(point["key"]) == key and point["suite"] == suite and point["seed"] == 919,
        "wrong parent",
    )
    check_point(point, groups_for(suite, key), set())
    run.env.require_idle(0)
    out = args.out
    require(out.is_absolute() and not out.resolve().is_relative_to(run.ROOT), "external output")
    out.mkdir()
    stamp = run.env.stamp() | dict(
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        **origin(__file__),
        pilot=args.pilot,
        key=key,
        seed=919,
    )
    require(
        (not stamp["dirty"] and not stamp["driver_dirty"]) or args.pilot, "dirty distribution probe"
    )
    require(
        point["commit"] == stamp["commit"] and stamp["uuid"] == point["uuid"],
        "parent device or version",
    )
    stamp["build"] = build(out)
    parent = point["groups"]["construction"]["admission"]["jq-f1"]
    spec = jq.MoESpec.from_json(run.SPECS[w])
    external = route != "natural"
    artifact = jq.prepare(
        routed(spec, "external" if external else "internal"),
        cache=out / "cache",
        schedule=patch("jq-f1"),
    )
    require(artifact.schedule == parent["run"]["artifact"]["resolved"], "distribution schedule")
    engine = jq.Engine(artifact, num_layers=point["layers"])
    info = parent["run"]["identity"]
    base = root / "inputs" / w / "919"
    source = base / (f"layer0-{b}.pt" if route == "captured" else f"{b}_{route}.pt")
    data = torch.load(source, map_location="cuda", weights_only=True)
    require(inputs(data) == info["inputs"], "different parent input")
    x = data["x"]
    valid = torch.tensor(b, device="cuda", dtype=torch.int32)
    layers, metadata = [], []
    for layer, expected in enumerate(info["weights"]):
        cpu = torch.load(
            base / f"layer{layer}.pt", map_location="cpu", mmap=True, weights_only=True
        )
        require(inputs(cpu) == expected, "different parent weights")
        state = {k: v.cuda() for k, v in cpu.items()}
        engine.set_layer(
            layer, {a["name"]: state[a["param"]] for a in artifact.manifest["weights"]}
        )
        if external:
            ids, scores = data["ids"], data["weights"]
            y = engine.forward_routed(layer, x, ids, scores, valid)
        else:
            y, ids, scores = engine.forward(layer, x, valid)
        witness = next(r for r in parent["errors"] if r["index"] == [0, 0, layer])
        require(
            all(
                tensor(v)["sha256"] == witness[k]
                for k, v in (("output", y), ("ids", ids), ("weights", scores))
            ),
            "different parent routing or output",
        )
        parts = []
        for expert in range(spec.num_experts):
            t, j = torch.where(ids == expert)
            if len(t):
                parts.append(
                    group(
                        out / "project.so",
                        x[t],
                        state["jq_w13"][expert],
                        state["jq_w2"][expert],
                        scores[t, j],
                        128,
                    )
                )
                parts[-1][-1]["expert"] = expert
        if "jq_ws13" in state:
            parts.append(
                group(
                    out / "project.so",
                    x,
                    state["jq_ws13"],
                    state["jq_ws2"],
                    torch.ones(b, dtype=torch.float32, device="cuda"),
                    32,
                )
            )
            parts[-1][-1]["expert"] = spec.num_experts
        layers.append(parts)
        metadata.append(
            dict(
                weights=expected,
                output=tensor(y)["sha256"],
                ids=ids.cpu().tolist(),
                scores=scores.cpu().tolist(),
                experts=[row for _, _, row in parts],
            )
        )
        print(key, layer, len(parts), sum(row["m"] for _, _, row in parts))
    del engine
    rows, checks = replay(layers, out, stamp, 0)
    half = len(rows) // 2
    if any(
        abs(median(b["timing"]["samples_us"]) / median(a["timing"]["samples_us"]) - 1) > 0.03
        for a, b in zip(rows[:half], reversed(rows[half:]), strict=True)
    ):
        retry, observed = replay(layers, out, stamp, 1)
        require(checks == observed, "different projection retry output")
        rows.extend(retry)
    doc = dict(
        stamp=stamp,
        layers=metadata,
        records=rows,
        errors=checks,
        parent=hashlib.sha256(serial(point)).hexdigest(),
        sms=layers[0][0][0].sms,
    )
    payload = serial(doc)
    result = verify(strict(payload), point, key, pilot=args.pilot)
    faults(strict(payload), point, key, pilot=args.pilot)
    write_once(out / "observations.json.xz", lzma.compress(payload))
    print(result)


if __name__ == "__main__":
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        main()
