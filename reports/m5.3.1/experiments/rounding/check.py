"""Compare route probabilities at the two logit boundaries without a GPU."""

import hashlib
import lzma
from pathlib import Path

import numpy as np
from archive import strict
from evidence import check_replays, require
from qualification import graph_nodes


def residual(row: dict) -> dict:
    x = np.asarray(row["logits"], dtype="<f4")
    ids = np.asarray(row["ids"], dtype="<i4")
    weights = np.asarray(row["weights"], dtype="<f4")
    require(
        x.shape == (1, 128)
        and ids.shape == weights.shape == (1, 8)
        and len(np.unique(ids)) == 8
        and 0 <= ids.min() <= ids.max() < x.size
        and np.isfinite(x).all()
        and np.isfinite(weights).all(),
        "rounding tensor",
    )
    bits = x.view("<u4")
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view("<f4")

    def maximum(logits):
        values = logits.ravel()[ids].astype("f8")
        relative = np.exp(values - values.max())
        return float(np.max(np.abs(relative / relative.sum() - weights)))

    return dict(fp32=maximum(x), bf16=maximum(rounded))


def read(path: Path, *, original: bool) -> tuple:
    doc = strict(lzma.decompress(path.read_bytes()))
    run = doc["run"]
    stamp = doc["stamp"]
    info = run["identity"]
    require(
        not stamp["dirty"]
        and stamp["seed"] == 7301
        and stamp["uuid"] == info["uuid"]
        and run["calls"] == 6
        and run["method"] == "torch-grouped"
        and run["graph"]
        and info["valid"] == 1
        and len(info["weights"]) == 3,
        "rounding provenance",
    )
    graph_nodes(run, run["method"], 1)
    records = doc["comparisons"]
    index = {tuple(r["index"]): r for r in records}
    keys = {(r, t, i) for r in range(2) for t in range(2) for i in range(3)} | {
        (2, 1, 2),
        (3, 1, 2),
    }
    require(index.keys() == keys and len(records) == len(keys), "rounding rotation")
    sample = index[0, 0, 2]
    errors = residual(sample)
    require(sample["valid"] and sample["score"] != original, "rounding disposition")
    if original:
        require(
            "errors" not in doc
            and doc["failure"] == "router admission failed for (0, 0, 2)"
            and errors["bf16"] > errors["fp32"],
            "missing original counterexample",
        )
    else:
        require(
            run["router_output"] == "torch.bfloat16"
            and "failure" not in doc
            and errors["bf16"] < errors["fp32"],
            "missing BF16 boundary",
        )
        check_replays(doc["errors"], info, ("W1", "natural", 1))
        for record in doc["errors"]:
            detail = index[tuple(record["index"])]
            require(detail["valid"] and detail["score"], "rounding legality")
            for field, dtype in (("ids", "<i4"), ("weights", "<f4")):
                data = np.asarray(detail[field], dtype=dtype).tobytes()
                require(hashlib.sha256(data).hexdigest() == record[field], "rounding route changed")
    return (
        (
            info["uuid"],
            info["version"],
            info["inputs"],
            info["weights"],
            {k: v["logits"] for k, v in index.items()},
        ),
        stamp["commit"],
        errors,
    )


def verify(before: Path, after: Path) -> dict:
    first, old, old_metrics = read(before, original=True)
    last, new, new_metrics = read(after, original=False)
    require(first == last and new != old, "changed input or repeated original")
    return {old: old_metrics, new: new_metrics}
