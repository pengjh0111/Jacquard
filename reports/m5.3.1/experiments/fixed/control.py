"""Apply only the emitted typed provider mask while holding placement prices fixed."""

import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

import jacquard as jq
import numpy as np
import torch
from compare.workloads import SPECS
from jacquard.runtime import weights_from_block
from jacquard.tools.plancheck import check
from jqbench import env
from test_plan_matrix import prepare
from typed_access import digest, require


def trial(folder: Path, mode: str, block, b: int, route: str) -> dict:
    a, z = folder / "self", folder / "delegate"
    code = (a / "kernel.cu").read_bytes()
    require(code == (z / "kernel.cu").read_bytes(), "provider template changed")
    (feed,) = re.findall(rb"int feed=(\d+);", code)
    start = int(feed)
    original, changed = [np.fromfile(d / "runtime.bin", dtype="<u4") for d in (a, z)]
    require(
        len(changed) == len(original) and not original[start : start + 256].any(),
        "unexpected self mask",
    )
    artifact = jq.Artifact(a, json.loads((a / "manifest.json").read_bytes()))
    engine = jq.Engine(artifact)
    engine.set_layer(0, weights_from_block(block, artifact.manifest))
    runs = []
    baseline = None
    for delegate in (False, True):
        table = original.copy()
        if delegate:
            table[start : start + 256] = changed[start : start + 256]
        engine._table.copy_(torch.from_numpy(table.view("u1")))
        require(engine._table.cpu().numpy().tobytes() == table.tobytes(), "table copy")
        torch.manual_seed(919)
        _, args, _, expected = prepare(({mode: engine}, block), torch.device("cuda:0"), b, route)
        plan = engine.dump_plan(b, args)
        check(plan)
        trace = engine.read_trace()
        require(torch.equal(plan["output"], expected), "unexpected logged output")
        leases = sorted(
            [
                r[field]
                for field in (
                    "projection expert block begin end page stop part first_parts last_parts "
                    "count offset rows width token_rows strategy states owner executor cost"
                ).split()
            ]
            for r in plan["leases"]
        )
        identity = dict(
            output=digest(expected),
            inputs={k: digest(v.reshape(-1)) for k, v in args.items()},
            domain=hashlib.sha256(json.dumps(leases).encode()).hexdigest(),
            leases=len(leases),
        )
        if baseline is None:
            baseline = identity
        require(baseline == identity, "placement or output changed")
        events = trace[(trace["kind"] == 4) | (trace["kind"] == 5)]
        chains = events[events["kind"] == 5]
        n = int(chains["delegated"].sum())
        require(
            len(chains) > 0 and n == len(events) - len(chains) and bool(n) == delegate,
            "unexpected delegate branch",
        )
        runs.append(
            dict(
                **identity,
                epoch=plan["generation"],
                sha=hashlib.sha256(table.tobytes()).hexdigest(),
                feed=table[start : start + 256].tolist(),
                fields=list(trace.dtype.names),
                events=events.tolist(),
            )
        )
    return dict(
        runs=runs,
        start=start,
        images=[hashlib.sha256((d / "runtime.bin").read_bytes()).hexdigest() for d in (a, z)],
        cubin=hashlib.sha256((a / "kernel.cubin").read_bytes()).hexdigest(),
    )


def main(root: Path, out: Path) -> None:
    env.require_idle(0)
    stamp = env.stamp() | dict(
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        seed=919,
        driver=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    require(not stamp["dirty"], "dirty installation")
    out.mkdir()
    for w, mode, b, route in (("W1", "external", 4, "uniform"), ("W5", "internal", 16, "natural")):
        block = jq.JqMoEBlock.random(
            jq.MoESpec.from_json(SPECS[w]), torch.device("cuda:0"), seed=919
        )
        result = trial(root / w, mode, block, b, route)
        del block
        print(w, [len(r["events"]) for r in result["runs"]])
        with gzip.open(out / f"{w}.json.gz", "xt") as f:
            json.dump(
                dict(stamp=stamp, w=w, mode=mode, b=b, route=route, **result), f, allow_nan=False
            )


if __name__ == "__main__":
    with torch.no_grad():
        main(Path(sys.argv[1]), Path(sys.argv[2]))
