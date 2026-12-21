"""Perturb inactive vectors, retired frame metadata and tail timing in disposable cubins."""

import gzip
import json
import shutil
from concurrent.futures import ThreadPoolExecutor

import jacquard as jq
import jacquard.driver as driver
import torch
from collect import bindings, env
from compare.workloads import SPECS
from jacquard.runtime import weights_from_block
from jqbench import engines
from measure_core import admit

from build import ROOT, load, path


def build(case):
    w, layout = case
    base = path(w, "external", layout)
    target = path(w, "external", layout, "poison")
    shutil.copytree(base, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("OK"))
    shutil.copytree("lib", target / "lib", dirs_exist_ok=True)

    def patch(name, before, after):
        p = target / "lib/jq/l2" / name
        text = p.read_text()
        assert text.count(before) == 1
        p.write_text(text.replace(before, after))

    pattern = """unsigned bits = page & 1 ? 0x7fc17fc1u : 0x3f803f80u;
               uint4 value = {bits,bits,bits,bits};"""
    patch(
        "mem/tma_rows.cuh",
        "reinterpret_cast<uint4 *>(dst)[i] = {};",
        "{"
        + pattern.replace("page &", "(col / PageK) &")
        + "reinterpret_cast<uint4 *>(dst)[i] = value;}",
    )
    patch(
        "mem/gather_rows.cuh",
        "        l0::cp_async_16_zfill(",
        """        if (!valid) {"""
        + pattern
        + """
          *reinterpret_cast<uint4 *>(slot + panel * N * swizzleSpanBytes
                                    + sw128_offset(n,chunk)) = value;
          continue;
        }
        l0::cp_async_16_zfill(""",
    )
    patch(
        "ctrl/dispatch.cuh",
        "      pool.template release<Depth>(windows[first % Capacity], f.pages);",
        """      pool.template release<Depth>(windows[first % Capacity], f.pages);
      f.lease.id = f.lease.count = f.lease.expert = f.lease.offset = UINT_MAX;""",
    )
    patch(
        "ctrl/expert.cuh",
        "    unsigned count = item.target & 0xffff;",
        """    if ((item.key & 7) == 0)
      for (int i=0; i<32; ++i) __nanosleep(512);
    unsigned count = item.target & 0xffff;""",
    )
    manifest = load(base).manifest
    cmd = driver._toolchain(manifest["target"]["nvcc_arch"], [])
    cmd.insert(1, "-I" + str(target / "lib"))
    output = driver._run([*cmd, "-o", str(target / "kernel.cubin"), str(target / "kernel.cu")])
    driver._resources(manifest, output)
    (target / "manifest.json").write_text(json.dumps(manifest))
    (target / "OK").touch()


def stress(w, layout, stamp):
    spec = engines.routed(jq.MoESpec.from_json(SPECS[w]), "external")
    block = jq.JqMoEBlock.random(spec, "cuda", seed=stamp["seed"])
    base, probe = [jq.Engine(load(path(w, "external", layout, k))) for k in ("prod", "poison")]
    weights = weights_from_block(block, base.artifact.manifest)
    for engine in (base, probe):
        engine.set_layer(0, weights)
    generator = torch.Generator(device="cuda").manual_seed(stamp["seed"] + 1)
    k = spec.routing.top_k
    for b in (1, 2, 3, 4, 5, 8, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257):
        x = torch.randn((b, spec.hidden), device="cuda", dtype=torch.bfloat16, generator=generator)
        ids = torch.arange(k, dtype=torch.int32, device="cuda").expand(b, -1).contiguous()
        scores = torch.randn((b, k), device="cuda", generator=generator).softmax(-1)
        data = dict(x=x, ids=ids, weights=scores)
        calls, _, args = bindings(base, data, 1)
        ref, error = admit(base, data, calls[0](), block, block.state_dict())
        call = bindings(probe, data, 1)[0][0]
        assert torch.equal(call(), ref)
        plan = probe.dump_plan(b, args)
        assert torch.equal(plan["output"], ref)
        assert all(v["issues"] == 1 and v["end_ns"] >= v["issue_ns"] for v in plan["leases"])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = call()
        for _ in range(10):
            graph.replay()
            assert torch.equal(result, ref)
        print(w, layout, b, len(plan["leases"]), error)
        yield dict(
            stamp=stamp,
            w=w,
            b=b,
            layout=layout,
            replays=10,
            bitwise=True,
            max_abs=error,
            leases=len(plan["leases"]),
            moves=len(plan["migrations"]),
            splits=sum(v["first_parts"] > 1 for v in plan["leases"]),
            modes=len(plan["mode_changes"]),
            resources=probe.artifact.manifest["kernels"][0]["resources"],
        )


cases = [("W1", k) for k in ("L0", "mixed", "wide", "pair32", "parts4")] + [("W5", "L0")]
with ThreadPoolExecutor(4) as pool:
    list(pool.map(build, cases))
env.require_idle(0)
stamp = env.stamp()
stamp.update(seed=2127, uuid=str(torch.cuda.get_device_properties(0).uuid))
assert not stamp["dirty"]
with (
    torch.no_grad(),
    torch.cuda.stream(torch.cuda.Stream()),
    gzip.open(ROOT / "poison.jsonl.gz", "wt") as f,
):
    for case in cases:
        for observation in stress(*case, stamp):
            print(json.dumps(observation), file=f, flush=True)
        torch.cuda.empty_cache()
