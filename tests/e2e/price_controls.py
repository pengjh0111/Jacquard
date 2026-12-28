"""Run the actual service-table interventions with fixed compiled templates."""

import base64
import gzip
import hashlib
import json
import subprocess
import sys
import zlib
from pathlib import Path

import jacquard as jq
import torch
from contracts.prices import PKG, compile_args, load
from jacquard import driver
from jacquard.runtime import weights_from_block
from jacquard.tools.plancheck import check
from jqbench import env
from test_plan_matrix import prepare
from typed_access import SPECS, digest, require


def shared_case(base: Path, work: Path) -> Path:
    doc = load(base)
    width = doc["compile"]["entries"][0]["widths"][-1]
    page = doc["compile"]["pool"]["page_k"][0]
    depth = doc["compile"]["pool"]["window"]
    prime = doc["runtime"]["pool"]["preissue"]["depth"]
    key = f"{page}_{depth}_{prime}_{width}_1_0_0_0_0_1"
    values = json.loads((PKG / "data/calibration" / (doc["device"] + ".json")).read_bytes())
    values["groups"]["fragment"][key] *= 1.25
    folder = work / "shared"
    folder.mkdir()
    calibration = folder / "control.json"
    calibration.write_text(json.dumps(values))
    update = folder / "patch.json"
    settings = doc["runtime"]
    for field in ("mode", "chain_fixed", "merge_cost", "page_cost", "up_source_cost"):
        settings["tables"].pop(field)
    update.write_text(json.dumps(dict(compile=doc["compile"], runtime=settings)))
    subprocess.run(compile_args(base, folder, calibration, update), check=True)
    return folder


def build_engine(folder: Path, base: Path, block) -> jq.Engine:
    # The cubin is deliberately common to the service intervention.
    for f in ("kernel.cu", "manifest.json"):
        if f == "kernel.cu":
            require((folder / f).read_bytes() == (base / f).read_bytes(), "different CUDA template")
        else:
            expected = load(base, f)
            for entry in expected["kernels"]:
                entry.pop("resources", None)
            actual = load(folder, f)
            for entry in actual["kernels"]:
                entry.pop("resources", None)
            require(actual == expected, "different launch or layout")
    if base != folder:
        (folder / "kernel.cubin").hardlink_to(base / "kernel.cubin")
    artifact = driver.Artifact(folder, load(base, "manifest.json"))
    engine = jq.Engine(artifact)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    return engine


def observe(engine, block, mode: str, b: int) -> dict:
    _, args, _, expected = prepare(
        ({mode: engine}, block),
        torch.device("cuda:0"),
        b,
        "natural" if mode == "internal" else "uniform",
    )
    plan = engine.dump_plan(b, args)
    check(plan)
    out = plan.pop("output")
    require(torch.equal(out, expected), "plan output differs")
    cfg = engine.artifact.schedule
    runtime = engine.runtime_schedule()
    raw = engine._table.cpu().numpy().tobytes()
    words = engine._table.view(torch.int32).cpu().tolist()
    limits = cfg["limits"]
    offset = (
        12
        + cfg["compile"]["kernel"]["threads"] // 32
        + 2 * (limits["workers"] - cfg["compile"]["controllers"])
        + limits["max_tokens"]
        + 1
    )
    owners = []
    prices = []
    for lease in plan["leases"]:
        phase = lease["projection"]
        if lease["expert"] == limits["experts"]:
            width = cfg["compile"]["entries"][0]["widths"][-1]
            v = cfg["compile"]["variants"].index(dict(family="row", N=width, S=1))
            index = 2 * v + phase
            pages = (limits["shared_intermediate"] if phase else limits["hidden"]) // plan[
                "page_k"
            ][phase]
            price = (
                pages * runtime["tables"]["page_cost"][index]
                + runtime["tables"]["chain_fixed"][index]
            )
            require(
                price
                == lease["cost"]
                == pages * words[offset + 1 + phase] + words[offset + 3 + phase],
                "shared lease price",
            )
            require(lease["strategy"] == 0 and lease["width"] == width, "shared layout")
            prices.append([phase, price, lease["owner"]])
        else:
            owners.append(
                [
                    lease[k]
                    for k in (
                        "projection",
                        "expert",
                        "begin",
                        "end",
                        "part",
                        "page",
                        "stop",
                        "owner",
                        "cost",
                        "strategy",
                        "width",
                        "token_rows",
                    )
                ]
            )
    return dict(
        inputs={k: digest(t.reshape(-1)) for k, t in args.items()},
        ids=plan["ids"],
        words=base64.b64encode(zlib.compress(raw)).decode(),
        table=runtime["tables"],
        limits=limits,
        page_k=plan["page_k"],
        generation=plan["generation"],
        routed=owners,
        shared=prices,
        output=digest(out),
    )


def run(root: Path) -> None:
    env.require_idle(0)
    stamp = env.stamp() | dict(uuid=str(torch.cuda.get_device_properties(0).uuid), seed=919)
    work = root / "suffix"
    for w, mode, name, b in (
        ("W1", "external", "C1", 4),
        ("W2", "internal", "C2", 16),
        ("W5", "internal", "C3", 128),
    ):
        block = jq.JqMoEBlock.random(
            jq.MoESpec.from_json(SPECS[w]), torch.device("cuda:0"), seed=919
        )
        base = root / f"{w}-{mode}" / "normal"
        request = {}
        evidence = {}
        if name == "C1":
            request = dict(pool=dict(preissue=dict(depth=2)))
            engine = build_engine(work / "missing", base, block)
            saved = engine._table.clone()
            initial = engine.runtime_schedule()
            before = observe(engine, block, mode, b)
            try:
                engine.set_runtime_schedule(request)
            except jq.CompileError as err:
                require("missing fragment service 64_3_2_128_1_1_0_1_0_1" in str(err), str(err))
                evidence["rejection"] = str(err)
            else:
                raise ValueError("missing prime accepted")
            require(
                initial == engine.runtime_schedule() and torch.equal(saved, engine._table),
                "transactional failure",
            )
            require(
                before["output"] == observe(engine, block, mode, b)["output"],
                "failure corrupted next invocation",
            )
            del engine
        engine = build_engine(work / "complete" if name == "C1" else base, base, block)
        before = observe(engine, block, mode, b)
        if name == "C3":
            del engine
            full = shared_case(base, work)
            engine = build_engine(full, base, block)
        else:
            full = work / ("complete_prime" if name == "C1" else "provider_compile")
            if name == "C2":
                request = dict(tables=dict(feed=["self"] * len(before["table"]["feed"])))
            pointer = engine._table.data_ptr()
            engine.set_runtime_schedule(request)
            require(engine._table.data_ptr() == pointer, "device address")
        after = observe(engine, block, mode, b)
        require(
            before["inputs"] == after["inputs"] and before["ids"] == after["ids"], "changed input"
        )
        require(
            (full / "runtime.bin").read_bytes()
            == zlib.decompress(base64.b64decode(after["words"])),
            "full/update mismatch",
        )
        if name == "C3":
            require(
                before["shared"] and before["shared"] != after["shared"],
                "shared intervention missed",
            )
        owners = [{tuple(r[:7]): r[7] for r in doc["routed"]} for doc in (before, after)]
        common = owners[0].keys() & owners[1].keys()
        changes = sum(owners[0][i] != owners[1][i] for i in common)
        evidence["owner_denominator"] = len(common)
        print(name, "routed owner differences", changes, flush=True)
        with gzip.open(root / (name + ".json.gz"), "xt") as out:
            json.dump(
                dict(
                    stamp=stamp,
                    workload=w,
                    b=b,
                    request=request,
                    cubin=hashlib.sha256((base / "kernel.cubin").read_bytes()).hexdigest(),
                    before=before,
                    after=after,
                    owner_changes=changes,
                    **evidence,
                ),
                out,
                allow_nan=False,
            )
        del engine, block


if __name__ == "__main__":
    with torch.no_grad():
        run(Path(sys.argv[1]))
