"""Compute the allowed release methods from independent native Graph admission."""

import argparse
import gzip
import hashlib
import lzma
from pathlib import Path

from archive import serial, strict, write_once
from evidence import require
from matrix import WORKLOADS
from qualification import BACKENDS, check_result, domain


def identities(info: dict) -> dict:
    return {
        name: info[name]
        for name in ("interpreter", "torch", "version", "distribution", "extension", "commit")
        if name in info
    }


def classify(raw: bytes) -> dict:
    doc = strict(lzma.decompress(raw))
    require(doc.keys() == BACKENDS.keys(), "peer inventory")
    revisions = set()
    hardware = set()
    bindings = {}
    result = {w: {} for w in WORKLOADS}
    captures = set()
    # The seed, input weights and rotation zero must agree for every
    # successful invocation, including a failed replay of a native backend.
    inputs = {}
    for method in BACKENDS:
        rows = doc[method]
        keys = [key for w in WORKLOADS for key in domain(w, method)]
        require(len(rows) == len(keys), "qualification count " + method)
        stamp = rows[0]["stamp"]
        revisions.add(stamp["commit"])
        hardware.add((stamp["gpu"]["name"], stamp["gpu"]["driver_version"]))
        require(not stamp["gpu"]["other_processes"] and stamp["command"], "qualification context")
        accepted = {w: [] for w in WORKLOADS}
        for key, row in zip(keys, rows, strict=True):
            ok = check_result(row, key, method, stamp)
            w = key[0]
            if not ok:
                accepted[w].append(list(key[1:]))
            run = row["run"]
            if "error" in run:
                continue
            info = run["identity"]
            cap = run["capture"]
            require(cap and cap not in captures, "qualification capture reuse")
            captures.add(cap)
            binding = identities(info)
            require(
                bindings.setdefault(method, binding) == binding
                and info["interpreter"] == stamp["native"],
                "qualification library changed",
            )
            tensors = (info["inputs"], info["weights"])
            require(inputs.setdefault(key, tensors) == tensors, "qualification input changed")
        for w in WORKLOADS:
            result[w][method] = accepted[w]
    require(len(revisions) == len(hardware) == 1, "mixed qualification builds")
    required = ("jq-r53", "jq-default", "sglang-triton")
    for w in WORKLOADS:
        require(all(not result[w][m] for m in required), "required admission " + w)
    return dict(
        commit=revisions.pop(),
        hardware=hardware.pop(),
        digest=hashlib.sha256(raw).hexdigest(),
        rejected=result,
        bindings=bindings,
    )


def methods(catalog: dict, workload: str) -> tuple:
    order = ("jq-r53", "jq-default", *(m for m in BACKENDS if not m.startswith("jq-")))
    return tuple(m for m in order if not catalog["rejected"][workload][m])


def verify_run(catalog: dict, point: dict, run: dict) -> None:
    from qualification import graph_nodes, tuning

    method = run["method"]
    require(
        point["qualification"] == catalog["digest"]
        and point["commit"] == catalog["commit"]
        and (point["gpu"]["name"], point["gpu"]["driver_version"]) == catalog["hardware"],
        "unrelated qualification",
    )
    require(
        identities(run["identity"]) == catalog["bindings"][method],
        "qualified interpreter or library changed",
    )
    graph_nodes(run, method, point["key"][2])
    if method == "torch-grouped":
        require(
            run["autotune"] is True
            and (
                run.get("router_output") == "torch.bfloat16"
                if point["key"][1] == "natural"
                else "router_output" not in run
            ),
            "grouped router precision",
        )
    if method.endswith("-triton"):
        require(tuning(run, point["key"], method, point), "untuned release")
    elif not method.startswith("jq-"):
        require(run["source"] == "native" and "config" not in run, "native provenance")
    if not method.startswith("jq-") and WORKLOADS[point["key"][0]][-1]:
        require(run["shared"] == "sequential torch MLP", "missing shared peer work")


def build(lab: Path, out: Path) -> None:
    data = {}
    for method in BACKENDS:
        root = lab / method
        names = [f"{w}-{i}.json.gz" for w in WORKLOADS for i, _ in enumerate(domain(w, method))]
        require({p.name for p in root.glob("*.json.gz")} == set(names), "peer cases " + method)
        data[method] = [strict(gzip.decompress((root / name).read_bytes())) for name in names]
    raw = lzma.compress(serial(data))
    qualified = classify(raw)
    for w in WORKLOADS:
        print(w, methods(qualified, w))
    write_once(out, raw)


def faults(archive: Path) -> None:
    """Reseal one change to each qualification input class."""
    from copy import deepcopy

    from evidence import Reject

    raw = archive.read_bytes()
    good = strict(lzma.decompress(raw))
    classify(raw)
    for reason in (
        "peer inventory",
        "qualification count vllm-triton",
        "qualification identity",
        "qualification capture reuse",
        "tuning mismatch",
        "unexpected kernel, copy, memset or launch shape",
    ):
        table = deepcopy(good)
        rows = table["vllm-triton"]
        if reason == "peer inventory":
            del table["deepgemm"]
        elif reason.startswith("qualification count"):
            rows.pop()
        elif reason == "qualification identity":
            rows[0]["key"][2] += 1
        elif reason == "qualification capture reuse":
            rows[1]["run"]["capture"] = rows[0]["run"]["capture"]
        elif reason == "tuning mismatch":
            rows[0]["run"]["config"] = {}
        else:
            table["jq-default"][0]["run"]["nodes"][0].append({"type": 2})
        try:
            classify(lzma.compress(serial(table), preset=0))
        except Reject as exc:
            require(str(exc) == reason, "unrelated catalog rejection " + str(exc))
        else:
            raise Reject("accepted damaged qualification " + reason)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    build(args.lab, args.out)
