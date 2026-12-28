"""Check the synthetic checkpoint replay separately from release measurements."""

import itertools
import lzma
from collections import Counter
from pathlib import Path

import numpy as np
from archive import strict
from evidence import check_error, digest, require


def check_route(row: dict, n: int, experts: int) -> None:
    ids, logits, weights = (np.asarray(row[k]) for k in ("ids", "logits", "weights"))
    require(
        ids.shape == weights.shape == (n, 2)
        and logits.shape == (n, experts)
        and ids.dtype.kind in "iu"
        and np.all((ids >= 0) & (ids < experts))
        and np.all(ids[:, 0] != ids[:, 1]),
        "service route domain",
    )
    selected = np.take_along_axis(logits, ids, axis=1)
    require(np.array_equal(np.sort(logits)[:, -2:], np.sort(selected)), "service top-k")
    p = np.exp(selected - selected.max(1, keepdims=True))
    require(
        np.allclose(p / p.sum(1, keepdims=True), weights, rtol=2e-6, atol=0), "service probability"
    )


def check_vocab(s: dict, n: int) -> None:
    scores = np.asarray(s["vocab"])
    require(scores.shape == (3, n) and len(s["top"]) == len(s["tokens"]) == 3, "service vocabulary")
    for values, top, seq in zip(scores, s["top"], s["tokens"], strict=True):
        require(len(top) == 5 and seq[-1] == int(values.argmax()), "service selected token")
        ids = np.asarray([int(k) for k in top])
        require(
            np.all((ids >= 0) & (ids < n))
            and len(set(ids)) == 5
            and np.array_equal(np.sort(values[ids]), np.sort(values)[-5:]),
            "service top scores",
        )
        z = np.logaddexp.reduce(values)
        require(
            np.allclose(values[ids] - z, list(top.values()), rtol=0, atol=2e-6),
            "service log probabilities",
        )


def check_sample(s: dict, cfg: dict, step: str, mode: str, plugin: int, n: int) -> None:
    require(
        len(s["layers"]) == cfg["num_hidden_layers"] == 2 and digest(s["raw"]),
        "service layer count",
    )
    check_vocab(s, cfg["vocab_size"])
    for i, layer in enumerate(s["layers"]):
        require(
            layer["name"] == f"model.layers.{i}.mlp.experts"
            and layer["method"] == ("JacquardExperts" if plugin else "UnquantizedFusedMoEMethod")
            and layer["count"] == (4 if step == "dec" else 1)
            and layer["replay"] == int(mode == "graph" and step == "dec")
            and n <= layer["rows"] <= 64,
            "service execution path",
        )
        for k in ("x", "y", "reference"):
            t = layer[k]
            require(
                t["shape"] == [n, cfg["hidden_size"]]
                and t["dtype"] == "torch.bfloat16"
                and digest(t["sha256"]),
                "service tensor identity",
            )
        check_route(layer, n, cfg["num_experts"])
        check_error(layer, n, cfg["hidden_size"])


def compare(a: dict, b: dict, delta: list) -> list:
    result = []
    for i, (left, right, change) in enumerate(zip(a["layers"], b["layers"], delta, strict=True)):
        require(change.keys() == {"x", "y", "weights", "ids", "logits"}, "service comparisons")
        for field in ("x", "logits", "ids", "weights", "y"):
            s = change[field]
            same = left[field] == right[field]
            require(
                (s["changed"] == 0) == same
                and 0 <= s["last_changed"] <= s["changed"]
                and 0 <= s["last_abs"] <= s["max_abs"]
                and (s["max_abs"] == 0) == same
                and (s["last_abs"] == 0) == (s["last_changed"] == 0),
                "service difference identity",
            )
            if field in ("ids", "logits", "weights"):
                d = np.abs(np.asarray(left[field]) - np.asarray(right[field]))
                require(
                    np.count_nonzero(d) == s["changed"]
                    and np.count_nonzero(d[-1]) == s["last_changed"]
                    and d.max() == s["max_abs"]
                    and d[-1].max() == s["last_abs"],
                    "service route change",
                )
            if not same:
                result.append([i, field])
    return result


def verify(path: Path, revision: str) -> dict:
    d = strict(lzma.decompress(path.read_bytes()))
    svc = d["service"]
    cfg = d["config"]
    require(
        d["command"] == "bash reports/m5.3.1/experiments/service/run.sh"
        and digest(d["checkpoint"])
        and cfg["num_experts_per_tok"] == 2
        and cfg["norm_topk_prob"]
        and svc["versions"]["vllm"] == "0.11.0",
        "service configuration",
    )
    for row in (d, svc, *d["prefixes"]):
        require(
            row["commit"] == revision and row["dirty"] is False and row["uuid"] == svc["uuid"],
            "service source",
        )
    runs = svc["runs"]
    require(
        runs.keys() == {"worker", "eager", "run0", "run1"} and runs["eager"] == runs["worker"],
        "service read-only worker",
    )
    for name, rows in runs.items():
        require([r["batch"] for r in rows] == [1, 3, 2, 1], "service batch")
        for row in rows:
            require(
                row["plugin"] == str(int(name != "run0"))
                and len(row["tokens"]) == row["batch"]
                and all(len(r) == 6 for r in row["tokens"]),
                "service output",
            )
            if not name.startswith("run"):
                continue
            events = row["expert_events_ns"]
            count = Counter(e[0] for e in events)
            require(
                all(e[1] >= 0 and e[2] > 0 for e in events)
                and count["topkGatingSoftmax"] == 12
                and all(
                    row["kernel_counts"].get(k, 0) == count[k]
                    for k in ("topkGatingSoftmax", "jq_moe", "fused_moe_kernel")
                )
                and (count["jq_moe"], count["fused_moe_kernel"])
                == ((12, 0) if name == "run1" else (0, 24))
                and any(
                    e[3] and e[0] == ("jq_moe" if name == "run1" else "fused_moe_kernel")
                    for e in events
                ),
                "service kernel trace",
            )
    require(
        {(r["layer"], r["b"]) for r in svc["oracle"][0]}
        == set(itertools.product(range(2), (1, 3, 17, 64)))
        and len(svc["oracle"]) == 1
        and len(svc["oracle"][0]) == 8
        and all(0 <= r["max_abs"] <= 0.02 * r["ref_max"] for r in svc["oracle"][0]),
        "service synthetic oracle",
    )
    first, second = d["prefixes"]
    forced = first["forced"]
    require(
        forced == second["forced"]
        and len(forced) == 3
        and forced[2]["prompt_token_ids"][-3:] == [125, 9, 0],
        "service common prefix",
    )
    domains = list(itertools.product(("pref", "dec"), ("graph", "eager")))
    samples = d["samples"]
    require(
        samples.keys() == {f"{a}-{b}-{i}" for a, b in domains for i in (0, 1)}
        and d["changes"].keys() == {f"{a}-{b}" for a, b in domains},
        "service sample matrix",
    )
    result = {}
    for step, mode in domains:
        k = f"{step}-{mode}"
        for plugin in (0, 1):
            s = samples[f"{k}-{plugin}"]
            check_sample(
                s,
                cfg,
                step,
                mode,
                plugin,
                3 if step == "dec" else sum(len(p["prompt_token_ids"]) for p in forced),
            )
            prefix = d["prefixes"][plugin]
            generated = runs[f"run{plugin}"][1]["tokens"]
            require(
                prefix["plugin"] == str(plugin)
                and generated == [r["tokens"] for r in prefix["rows"][1]],
                "service ordinary generation",
            )
            for i, p in enumerate(forced):
                history = list(range(4, 12 + i)) + generated[i][:3]
                require(
                    history == p["prompt_token_ids"]
                    and len(s["tokens"][i]) == (4 if step == "dec" else 1),
                    "service prefix identity",
                )
                if step == "dec":
                    require(s["tokens"][i][:3] == history[-3:], "service decode history")
                if mode == "graph":
                    observed = (
                        prefix["prefill_top"][i]
                        if step == "pref"
                        else prefix["rows"][1][i]["top"][3]
                    )
                    require(
                        observed == s["top"][i]
                        and (step == "pref" or generated[i][3] == s["tokens"][i][-1]),
                        "diagnostic changed decision",
                    )
                elif plugin and step == "dec":
                    require(
                        s["tokens"][i] == runs["eager"][1]["tokens"][i][:4], "service eager history"
                    )
        a, b = (samples[f"{k}-{i}"] for i in (0, 1))
        fields = compare(a, b, d["changes"][k])
        result[k] = dict(
            first=fields[:1],
            methods=[
                dict(
                    winner=s["tokens"][2][-1],
                    top2=sorted(s["vocab"][2], reverse=True)[:2],
                    ids=[t["ids"][-1] for t in s["layers"]],
                )
                for s in (a, b)
            ],
        )
    return result


def faults() -> None:
    from evidence import Reject

    def rejected(call, reason):
        try:
            call()
        except Reject as exc:
            if str(exc) != reason:
                raise
        else:
            raise Reject(f"accepted {reason}")

    row = dict(ids=[[0, 1]], logits=[[3, 3, 1]], weights=[[0.5, 0.5]])
    check_route(row, 1, 3)
    for field, value, reason in [
        ("ids", [[0, 0]], "service route domain"),
        ("ids", [[0, 2]], "service top-k"),
        ("weights", [[0.45, 0.55]], "service probability"),
    ]:
        rejected(lambda data={**row, field: value}: check_route(data, 1, 3), reason)
    scores = [1, 3, 3, 2, 0]
    z = float(np.logaddexp.reduce(scores))
    s = dict(
        vocab=[scores] * 3,
        top=[{str(i): v - z for i, v in enumerate(scores)}] * 3,
        tokens=[[1]] * 3,
    )
    check_vocab(s, 5)
    rejected(lambda: check_vocab(dict(s, tokens=[[2]] * 3), 5), "service selected token")
    rejected(
        lambda: check_vocab(dict(s, top=[dict(s["top"][0], **{"1": 0})] * 3), 5),
        "service log probabilities",
    )
