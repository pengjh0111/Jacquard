"""Compare two static load estimates with identical code and routed cuts on W5."""

import hashlib
import json
import os
import re
import shutil
import struct
import tempfile
from pathlib import Path

import jacquard as jq
import torch
from collect import Dataset, bindings, env, tensor
from compare.run import clocks
from jacquard import driver
from jacquard.tools.plancheck import check
from jqbench.timing import time_calls
from measure_core import admit


def compare(mode, cases):
    src = Path(os.environ["JQ_DIAG"]) / "art" / "W5" / mode / "L0/prod"
    s = json.loads((src / "schedule.json").read_text())
    tables = s["runtime"]["tables"]
    (row,) = tables["strategy"]
    assert row["kind"] == "packed" and row["token_rows"] == 128 and set(tables["feed"]) == {"self"}
    code = (src / "kernel.cu").read_text()
    shared_width = int(re.search(r"int sharedWidth=(\d+);", code)[1])
    variants = s["compile"]["variants"]
    actual = variants.index(dict(family="row", N=shared_width, S=1))
    charged = variants.index(dict(family="token", N=row["token_rows"], S=1))

    def service(i):
        page = [
            tables["up_source_cost" if i == charged else "page_cost"][2 * i],
            tables["page_cost"][2 * i + 1],
        ]
        fixed = [tables["chain_fixed"][p] + tables["merge_cost"][p] for p in (2 * i, 2 * i + 1)]
        return page + fixed

    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp)
        rel = Path("jq/l2/ctrl/bootstrap.cuh")
        header = (driver.package_dir() / "include" / rel).read_text()
        assert header.count("c.byCount[c.valid]") == 2
        header = header.replace("c.byCount[c.valid]", "*c.sharedService").replace(
            "unsigned partitions = 0;",
            "unsigned partitions = 0; const Variant *sharedService;",
        )
        include = dst / "include"
        (include / rel).parent.mkdir(parents=True)
        (include / rel).write_text(header)
        rt = (src / "runtime.bin").read_bytes()
        assert len(rt) % 4 == 0 and code.count("unsigned(valid),gridDim.x});") == 1
        code = code.replace(
            "unsigned(valid),gridDim.x});",
            "unsigned(valid),gridDim.x,reinterpret_cast<const Variant*>(rt+"
            + str(len(rt) // 4)
            + ")});",
        )
        (dst / "kernel.cu").write_text(code)
        manifest = json.loads((src / "manifest.json").read_text())
        cmd = driver._toolchain(manifest["target"]["nvcc_arch"], [])
        cmd.insert(1, "-I" + str(include))
        log = driver._run([*cmd, "-o", str(dst / "kernel.cubin"), str(dst / "kernel.cu")])
        assert not re.search(r"\bC75(?:07|08|09|10|15)\b", log)
        driver._resources(manifest, log)
        (kernel,) = manifest["kernels"]
        assert not any(
            kernel["resources"][k] for k in ["stack_bytes", "spill_store_bytes", "spill_load_bytes"]
        )
        manifest["runtime_bytes"] = len(rt) + 24
        shutil.copyfile(src / "schedule.json", dst / "schedule.json")
        ds = Dataset("W5", Path(os.environ["JQ_CACHE"]), 7301)
        jobs = {(r, b): ds.job(b, r)[0] for r, b in cases}
        n = max(j["layers"] for j in jobs.values())
        states = [tensor(ds.state(i)) for i in range(n)]

        def engine(i):
            (dst / "runtime.bin").write_bytes(rt + struct.pack("<6I", 0, *service(i), 0))
            engine = jq.Engine(jq.Artifact(dst, manifest), num_layers=n)
            for j, state in enumerate(states):
                engine.set_layer(j, {v["name"]: state[v["param"]] for v in manifest["weights"]})
            return engine

        a = engine(charged)
        z = engine(actual)
        native = jq.Engine(
            jq.Artifact(src, json.loads((src / "manifest.json").read_text())),
            num_layers=1,
        )
        native.set_layer(0, {v["name"]: states[0][v["param"]] for v in manifest["weights"]})

        def plan(e, b, args):
            p = e.dump_plan(b, args)
            check(p)
            return p["leases"]

        for (r, b), job in jobs.items():
            d = tensor(job["data"])
            ca, _, args = bindings(a, d, job["layers"])
            cz = bindings(z, d, job["layers"])[0]
            first = plan(a, b, args)
            second = plan(z, b, args)
            original = plan(native, b, args)
            keys = (
                "id projection expert begin end count width token_rows "
                "page stop part blocks offset strategy"
            ).split()
            changed = 0
            shared = [set(), set()]
            for v, u, old in zip(first, second, original, strict=True):
                assert all(v[k] == u[k] == old[k] for k in keys)
                assert v["owner"] == old["owner"] and v["cost"] == old["cost"]
                if v["expert"] == s["limits"]["experts"]:
                    assert (
                        v["width"] == shared_width
                        and v["owner"] == u["owner"]
                        and v["strategy"] == 0
                    )
                    shared[v["projection"]].add((v["cost"], u["cost"]))
                else:
                    changed += int(v["owner"] != u["owner"])
            for i, (f, g) in enumerate(zip(ca, cz, strict=True)):
                left, right = f(), g()
                admit(a, d, left, ds, states[i])
                if mode == "external":
                    assert torch.equal(left, right)
                else:
                    assert all(torch.equal(x, y) for x, y in zip(left, right, strict=True))
            attempts = []
            for _ in range(2):
                before = clocks()
                runs = [time_calls(x * 2, raw=True)["samples_us"] for x in [ca, cz, cz, ca]]
                after = clocks()
                from statistics import median

                drift = max(abs(median(runs[3 - j]) / median(runs[j]) - 1) for j in range(2))
                attempts.append(dict(before=before, after=after, runs=runs, drift=drift))
                if drift <= 0.03:
                    break
            print(
                json.dumps(
                    dict(
                        stamp=stamp,
                        w="W5",
                        r=r,
                        b=b,
                        layers=len(ca),
                        kernel=kernel,
                        cubin=hashlib.sha256((dst / "kernel.cubin").read_bytes()).hexdigest(),
                        first=service(charged),
                        second=service(actual),
                        shared=[sorted(x) for x in shared],
                        owner_changes=changed,
                        leases=len(first),
                        attempts=attempts,
                    )
                ),
                flush=True,
            )


env.require_idle(0)
stamp = env.stamp()
stamp.update(uuid=str(torch.cuda.get_device_properties(0).uuid), seed=7301)
assert not stamp["dirty"] and stamp["commit"].startswith("20b3dfd")
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    for mode, dist in [
        ("internal", ["natural"]),
        ("external", ["uniform", "zipf:1.2", "hot:8"]),
    ]:
        compare(mode, [(r, b) for r in dist for b in [1, 4, 16, 64, 256, 1024]])
        torch.cuda.empty_cache()
