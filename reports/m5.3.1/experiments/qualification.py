"""Recheck the qualification domain, tuning provenance and actual captured nodes."""

import gzip
import json
from pathlib import Path

from archive import strict
from evidence import check_replays, check_schedule, require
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
    if "failure" in row:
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
    h, i, e, k, shared = WORKLOADS[w]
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
    check_replays(row["errors"], info, key)
    calls = run["nodes"]
    require(
        len(calls) == 2
        and all(
            any(n["type"] == 0 and n["name"] and min(n["grid"] + n["block"]) > 0 for n in call)
            for call in calls
        ),
        "graph node coverage",
    )
    if method.startswith("jq-"):
        require(
            info["commit"] == (R53 if method == "jq-r53" else stamp["commit"])
            and (pilot or not info["dirty"]),
            "native revision",
        )
        check_schedule(run, method)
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
            calls == [[expected], [expected]], "unexpected kernel, copy, memset or launch shape"
        )
    elif method.endswith("-triton"):
        require(
            info["version"] and run["source"] in ("tuned", "bundled", "untuned"),
            "unknown tuning source",
        )
        folder = (
            Path(__file__).resolve().parents[3]
            / "bench"
            / "compare"
            / "configs"
            / method.split("-")[0]
        )
        filename = f"E={e},N={i},device_name={stamp['gpu']['name'].replace(' ', '_')}.json"
        path = folder / filename
        config = json.loads(path.read_text()).get(str(b)) if path.exists() else None
        if config or run["source"] == "tuned":
            require(
                config and run["source"] == "tuned" and run["config"] == config, "tuning mismatch"
            )
        if run["source"] == "untuned":
            return False
    return True


def verify(root: Path, method: str, workload: str | None = None, *, pilot: bool = False) -> dict:
    keys = {
        f"{w}-{idx}.json.gz": key
        for w in ((workload,) if workload else WORKLOADS)
        for idx, key in enumerate(domain(w, method))
    }
    require({f.name for f in root.glob("*.json.gz")} == set(keys), "qualification set")
    stamp = None
    result = {}
    for name, key in keys.items():
        row = strict(gzip.decompress((root / name).read_bytes()))
        if stamp is None:
            stamp = row["stamp"]
        result[key] = check_result(row, key, method, stamp, pilot=pilot)
    return result
