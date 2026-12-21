"""Build controls from an installed, clean 835eef4 and keep artifacts outside git."""

import json
import os
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jacquard as jq
import jacquard.driver as driver
from compare.workloads import SPECS
from jqbench import engines, env

ROOT = Path(os.environ["JQ_DIAG"])
HERE = Path(__file__).resolve().parent
lock = threading.Lock()


def path(w, m, n, kind="prod"):
    return ROOT / "art" / w / m / n / kind


def load(p):
    return jq.Artifact(p, json.loads((p / "manifest.json").read_text()))


def schedule(w, m, n):
    code, _, parts = n.partition("_")
    c = {"controllers": 1}
    if code in ("L2", "L4"):
        c["kernel"] = {"warpgroups": 3}
        if code == "L4":
            c["fragments"] = {"capacity": 1}
    if code in ("L5", "L6", "L6-full", "pair", "pair32", "pair16", "pair64", "pairwide"):
        s = load(path(w, m, "L0")).schedule
        a = s["compile"]
        t = s["runtime"]["tables"]
        a["pool"].update(window=2, page_k=[64, 64], slot_bytes=16384)
        f = a["modes"][0]
        f.update(reserved_slots=2, reserved_activation=2, slots=4, activation_bytes=4 * 8192)
        s["runtime"]["pool"]["preissue"]["depth"] = 2
        if code.startswith("pair"):
            N = 64 if code == "pairwide" else int(code[4:] or 8)
            if code == "pairwide":
                f.update(slots=3, activation_bytes=3 * 128 * 64 * 2)
            elif N >= 32:
                a["variants"].insert(4, dict(family="row", N=2 * N, S=1))
                a["entries"][0]["widths"].append(2 * N)
                for name in ["page_cost", "merge_cost", "chain_fixed"]:
                    t[name][8:8] = t[name][6:8]
                t["mode"].insert(4, 0)
                t["feed"].insert(4, "self")
                if N == 64:
                    f["activation_bytes"] = 4 * 128 * 64 * 2
            a["modes"].append(dict(f, executors=["pair", "pair"]))
            a["variants"].append(dict(family="share_weight", N=N, S=1))
            for name in ["page_cost", "merge_cost", "chain_fixed"]:
                t[name].extend(t[name][:2])
            t["mode"].append(0)
            t["feed"].append("self")
            t["strategy"] = [
                dict(
                    end=s["limits"]["max_tokens"],
                    width=2 * N,
                    S=1,
                    kind="stream",
                    resident_width=8,
                    outer_width=8,
                    sharing="weight",
                )
            ]
        else:
            a["fragments"].update(capacity=2, scan_limit=2)
            s["runtime"]["fragments"]["scan_limit"] = 2
            s["runtime"]["pool"]["preissue"]["fragments"] = 2
            if code == "L5":
                row = load(path(w, m, "L2")).schedule
                a["kernel"] = row["compile"]["kernel"]
                for k in ["caps", "executors"]:
                    f[k] = row["compile"]["modes"][0][k]
                s["runtime"]["ablation"]["capability_masks"] = row["runtime"]["ablation"][
                    "capability_masks"
                ]
            else:
                t["feed"] = ["self"] * len(a["variants"])
        if code == "L6" and w == "W5" and m == "internal":
            a["entries"][0]["widths"].remove(16)
            a["variants"].pop(2)
            for name in ["page_cost", "merge_cost", "chain_fixed"]:
                del t[name][4:6]
            for name in ["mode", "feed"]:
                t[name].pop(2)
        if parts:
            a["kernel"]["max_parts"] = int(parts)
        return s
    if parts:
        c.setdefault("kernel", {})["max_parts"] = int(parts)
    if code.startswith(("gemv", "mma")):
        form = code.rstrip("0123456789")
        c["route"] = dict(form=form, splits=int(code[len(form) :]))
    return {"compile": c}


def build(job):
    w, m, n, kind = job
    p = path(*job)
    if (p / "OK").exists():
        return
    p.mkdir(parents=True, exist_ok=True)
    try:
        spec = engines.routed(jq.MoESpec.from_json(SPECS[w]), m)
        s = schedule(w, m, n)
        if kind == "trace":
            s["compile"]["trace_records"] = 16384
        a = jq.compile(spec, schedule=s, trace=kind == "trace", out_dir=str(p))
        print(
            *job,
            a.schedule["compile"]["fragments"],
            a.manifest["kernels"][0]["resources"],
            flush=True,
        )
        (p / "OK").touch()
    except Exception:
        (p / "error").write_text(traceback.format_exc())
        print(*job, "FAIL", traceback.format_exc().splitlines()[-2:], flush=True)


def main():
    assert not env.git_state()["dirty"]
    jobs = []
    for w in sys.argv[1].split(","):
        for m in sys.argv[2].split(","):
            for n in sys.argv[3].split(","):
                for kind in sys.argv[4].split(","):
                    jobs.append((w, m, n, kind))
    # torch.export modifies process-global dispatcher state.
    export = driver.export

    def serial(*args, **kw):
        with lock:
            return export(*args, **kw)

    driver.export = serial
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(build, jobs))


if __name__ == "__main__":
    main()
