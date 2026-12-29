"""Recheck the qualification domain, tuning provenance and actual captured nodes."""

import gzip
import json
import lzma
from pathlib import Path

from archive import strict
from evidence import check_schedule, replay_changes, require
from matrix import R53, WORKLOADS

BACKENDS = {
    "jq-default": None,
    "jq-r53": "R53_PYTHON",
    "sglang-triton": "SGLANG_PYTHON",
    "vllm-triton": "VLLM_PYTHON",
    "sglang-triton-kernels": "SGLANG_PYTHON",
    "torch-grouped": None,
    "flashinfer": "SGLANG_PYTHON",
    "trtllm-cutlass": "TRTLLM_PYTHON",
    "trtllm-vanilla": "TRTLLM_PYTHON",
    "torch-eager": None,
    "deepgemm": "DEEPGEMM_PYTHON",
}


def domain(w: str, method: str) -> list:
    sizes = (8, 64, 1, 1024) if method == "jq-default" else (8, 64)
    return [(w, route, b) for b in sizes for route in ("uniform", "natural")]


def tuning(run: dict, key: tuple, method: str, stamp: dict) -> bool:
    w, _, b = key
    _, i, e, _, _ = WORKLOADS[w]
    info = run["identity"]
    require(
        info["version"] and run["source"] in ("tuned", "bundled", "untuned"),
        "unknown tuning source",
    )
    folder = (
        Path(__file__).resolve().parents[3] / "bench" / "compare" / "configs" / method.split("-")[0]
    )
    filename = f"E={e},N={i},device_name={stamp['gpu']['name'].replace(' ', '_')}.json"
    path = folder / filename
    config = json.loads(path.read_text()).get(str(b)) if path.exists() else None
    if config or run["source"] == "tuned":
        require(config and run["source"] == "tuned" and run["config"] == config, "tuning mismatch")
    if run["source"] == "untuned":
        return False
    return True


def graph_nodes(run: dict, method: str, b: int) -> None:
    calls = run["nodes"]
    require(
        len(calls) == run["calls"] > 0
        and all(
            any(n["type"] == 0 and n["name"] and min(n["grid"] + n["block"]) > 0 for n in call)
            for call in calls
        ),
        "graph node coverage",
    )
    if method.startswith("jq-"):
        rows = [
            r for r in run["artifact"]["resources"] if r["interval"][0] <= b <= r["interval"][1]
        ]
        require(len(rows) == 1, "ambiguous entry")
        kernel = rows[0]
        expected = dict(
            type=0,
            name=kernel["name"],
            grid=[kernel["grid"], 1, 1],
            block=[kernel["threads"], 1, 1],
            dynamic=kernel["smem_bytes"],
        )
        require(
            calls == [[expected]] * run["calls"], "unexpected kernel, copy, memset or launch shape"
        )


def check_result(row: dict, key: tuple, method: str, stamp: dict, *, pilot: bool = False) -> bool:
    require(
        tuple(row["key"]) == key
        and row["method"] == method
        and row["stamp"] == stamp
        and stamp["seed"] == 919
        and (pilot or not stamp["dirty"]),
        "qualification identity",
    )
    run = row["run"]
    if "failure" in row and row["failure"]["stage"] != "repeatability":
        failure = row["failure"]
        require(
            bool(failure["message"])
            and "errors" not in row
            and (
                (failure["stage"] == "native graph" and run["error"] == failure["message"])
                or (failure["stage"] == "reference" and run["graph"] and "error" not in run)
            ),
            "unexplained qualification failure",
        )
        return False
    w, route, b = key
    info = run["identity"]
    h, *_ = WORKLOADS[w]
    require(
        run["graph"]
        and run["calls"] == 2
        and run["method"] == method
        and info["uuid"] == stamp["uuid"]
        and info["interpreter"] == stamp["native"]
        and info["valid"] == b
        and len(info["weights"]) == 1,
        "qualification invocation",
    )
    require(
        info["inputs"]["x"]["shape"] == [b, h]
        and (("ids" in info["inputs"]) == (route != "natural")),
        "qualification input",
    )
    changes = replay_changes(row["errors"], info, key)
    rejection = dict(stage="repeatability", message="replay mismatch", changes=changes)
    require(
        row.get("failure") == (rejection if changes else None), "qualification replay disposition"
    )
    graph_nodes(run, method, b)
    if method.startswith("jq-"):
        require(
            info["commit"] == (R53 if method == "jq-r53" else stamp["commit"])
            and (pilot or not info["dirty"]),
            "native revision",
        )
        check_schedule(run, method)
    elif method.endswith("-triton"):
        if not tuning(run, key, method, stamp):
            return False
    return not changes


def verify(root: Path, method: str, workload: str | None = None, *, pilot: bool = False) -> dict:
    keys = {
        f"{w}-{idx}.json.gz": key
        for w in ((workload,) if workload else WORKLOADS)
        for idx, key in enumerate(domain(w, method))
    }
    if root.is_file():
        bundle = strict(lzma.decompress(root.read_bytes()))
        require(set(bundle) == set(keys), "compressed qualification set")
    else:
        bundle = None
        require({f.name for f in root.glob("*.json.gz")} == set(keys), "qualification set")
    stamp = None
    result = {}
    for name, key in keys.items():
        row = (
            bundle[name]
            if bundle is not None
            else strict(gzip.decompress((root / name).read_bytes()))
        )
        if stamp is None:
            stamp = row["stamp"]
        result[key] = check_result(row, key, method, stamp, pilot=pilot)
    return result
