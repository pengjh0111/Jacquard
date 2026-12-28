"""Check observed expert operands and outputs against original checkpoint weights."""

import hashlib
import json
import lzma
import sys
from pathlib import Path

import torch
from compare.admission import error_record
from compare.observations import tensor
from jacquard import DType, reference
from safetensors import safe_open


def diff(a: torch.Tensor, b: torch.Tensor) -> dict:
    d = (a.float() - b.float()).abs()
    return dict(
        changed=int((d != 0).sum()),
        max_abs=float(d.max()),
        last_changed=int((d[-1] != 0).sum()),
        last_abs=float(d[-1].max()),
    )


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def audit(root: Path) -> dict:
    source = json.loads((root / "vllm.json").read_bytes())
    prefixes = [json.loads((root / f"prefix-{i}.json").read_bytes()) for i in (0, 1)]
    checkpoint = root / "model/model.safetensors"
    cfg = json.loads((root / "model/config.json").read_bytes())
    doc = dict(
        command="bash reports/m5.3.1/experiments/service/run.sh",
        commit=source["commit"],
        dirty=source["dirty"],
        uuid=source["uuid"],
        checkpoint=digest(checkpoint),
        config=cfg,
        service=source,
        prefixes=prefixes,
        samples={},
        changes={},
    )
    if doc["uuid"] != str(torch.cuda.get_device_properties(0).uuid):
        raise ValueError("wrong service device")
    with safe_open(checkpoint, framework="pt", device=0) as weights:
        for step in ("pref", "dec"):
            for mode in ("eager", "graph"):
                pair = []
                for plugin in (0, 1):
                    tag = f"{step}-{mode}-{plugin}"
                    path = root / f"{tag}.pt"
                    d = torch.load(path, weights_only=True)
                    if (
                        d["gpu"] != doc["uuid"]
                        or d["commit"] != doc["commit"]
                        or d["forced"] != prefixes[0]["forced"]
                        or mode != d["mode"]
                        or d["decode"] != (step == "dec")
                    ):
                        raise ValueError(f"{tag} session identity")
                    typ = d["vocab"]
                    sample = dict(
                        raw=digest(path),
                        tokens=d["tokens"],
                        top=d["top"],
                        vocab=typ.tolist(),
                        layers=[],
                    )
                    pair.append(d)
                    for i, name in enumerate(d["names"]):
                        rec = d["records"][name]

                        def read(kind, i=i):
                            return torch.stack(
                                [
                                    weights.get_tensor(
                                        f"model.layers.{i}.mlp.experts.{e}.{kind}_proj.weight"
                                    )
                                    for e in range(cfg["num_experts"])
                                ]
                            )

                        up = torch.cat((read("gate"), read("up")), 1)
                        down = read("down")
                        router = weights.get_tensor(f"model.layers.{i}.mlp.gate.weight")
                        x, ids, w, y = [rec[k].cuda() for k in ("x", "ids", "weights", "y")]
                        legal, prob = reference.router_validity(ids, w, x, router, DType.bf16, True)
                        ref = reference.moe_experts(x, ids, w, up, down)
                        err = error_record(y, ref)
                        print(
                            tag,
                            i,
                            rec["replay"],
                            int(legal.sum()),
                            int(prob.sum()),
                            len(x),
                            err["metrics"]["max_abs"],
                            err["metrics"]["normalized"],
                            flush=True,
                        )
                        sample["layers"].append(
                            dict(
                                name=name,
                                **{k: rec[k] for k in ("count", "method", "rows", "replay")},
                                x=tensor(x),
                                y=tensor(y),
                                reference=tensor(ref),
                                ids=ids.tolist(),
                                weights=w.tolist(),
                                logits=rec["logits"].tolist(),
                                valid=len(x),
                                legal=int(legal.sum()),
                                illegal=torch.where(~legal)[0].tolist(),
                                invalid_score=int((~prob).sum()),
                                **err,
                            )
                        )
                    doc["samples"][tag] = sample
                a, b = pair
                doc["changes"][f"{step}-{mode}"] = [
                    {
                        k: diff(a["records"][name][k], b["records"][name][k])
                        for k in ("x", "y", "ids", "weights", "logits")
                    }
                    for name in a["names"]
                ]
    return doc


if __name__ == "__main__":
    data = audit(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("xb") as f:
        f.write(
            lzma.compress(
                json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
            )
        )
