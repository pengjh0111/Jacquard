"""Run typed subrange interventions with a separate, per-slot activation oracle."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import jacquard as jq
import torch
from checks import assert_close_to_reference, assert_routing_valid
from compare.workloads import SPECS
from jacquard import driver, reference
from jacquard.runtime import weights_from_block
from jacquard.tools.plancheck import check
from jqbench import env


def digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def require(test: bool, detail: object) -> None:
    if not test:
        raise ValueError(f"typed access: {detail}")


def observe(
    folder: Path, mode: str, block, x, external, parts: int, shift: int, pad: int, segmented: bool
) -> tuple:
    spec = block.spec
    i, k = spec.intermediate, spec.routing.top_k
    manifest = json.loads((folder / "manifest.json").read_text())
    artifact = driver.Artifact(folder, manifest)
    engine = jq.Engine(artifact)
    engine.set_layer(0, weights_from_block(block, manifest))
    state = block.state_dict()
    valid = torch.tensor(len(x), dtype=torch.int32, device=x.device)
    args = dict(hidden=x, valid_tokens=valid)
    if mode == "internal":
        _, ids, probs = engine.forward(0, x, valid)
        assert_routing_valid(ids, probs, x, state["jq_w_router"], spec, len(x))
    else:
        ids, probs = external
        args.update(topk_ids=ids, topk_weights=probs)
    plan = engine.dump_plan(len(x), args)
    y = plan.pop("output")
    check(plan)
    require(plan["ids"] == ids.tolist(), "route replay differs")
    ref = reference.moe_experts(
        x, ids, probs, state["jq_w13"], state["jq_w2"], state.get("jq_ws13"), state.get("jq_ws2")
    )
    assert_close_to_reference(y, ref, spec.dtype)
    # Inspect the actual workspace of the same dump. No graph timing here.
    storage = manifest["workspace"]["buffers"]

    def read(start, n):
        return jq._C.read_trace(engine._handle, start, n)

    root = storage["hidden"][0]
    address, capacity, pitch, _, _ = manifest["activation_maps"][0]
    require(
        pitch == i + pad and storage["hidden"][1] == 2 * (shift + capacity * pitch),
        "descriptor row extent",
    )
    guards = []
    segments = []
    require(address == root + shift * 2, "descriptor offset")
    if shift:
        require(not read(root, 2 * shift).any(), "written prefix guard")
    stride = artifact.schedule["limits"]["record_stride"]
    seen = set()
    records = []
    width = plan["hidden_stride"]
    grouped = 0
    for e in sorted(set(ids.flatten().tolist()) - {-1}):
        count = int((ids == e).sum())
        slots = read(storage["pairs"][0] + 4 * stride * e, 4 * count).view(torch.int32).tolist()
        for q, slot in enumerate(slots):
            t, j = divmod(slot, k)
            require(slot not in seen and int(ids[t, j]) == e, (e, slot))
            seen.add(slot)
            position = address + (grouped + q) * (i + pad) * 2
            if pad:
                gap_at = position + 2 * (i - 64 if segmented else i)
                gap = read(gap_at, 2 * pad)
                require(not gap.any(), "written inter-row padding")
                guards.append([gap_at, 2 * pad, digest(gap)])
            physical = read(position, 2 * pitch).view(torch.bfloat16)
            if segmented:
                # Independently index each logical column of the two-piece view.
                cols = [i + c if c < 64 else c - 64 for c in range(i)]
                actual = physical[cols]
                require(
                    not torch.equal(actual, physical[:i]), "identity read was indistinguishable"
                )
            else:
                actual = physical[:i]
            if pad:
                segments.append(
                    [
                        position + (2 * i if segmented else 0),
                        digest(actual[:64]),
                        position + (0 if segmented else 128),
                        digest(actual[64:]),
                    ]
                )
            gate, up = (x[t].double() @ state["jq_w13"][e].double().T).chunk(2)
            expected = (torch.nn.functional.silu(gate) * up).to(x.dtype).cpu()
            assert_close_to_reference(actual, expected, spec.dtype)
            if shift:
                # Perturb only the base. Reading contiguous columns as well
                # can accidentally restore the first panel from a duplicate slot.
                wrong = read(position - 2 * shift, 2 * pitch).view(torch.bfloat16)
                wrong = wrong[cols] if segmented else wrong[:i]
                require(not torch.equal(wrong, actual), "wrong base was indistinguishable")
            records.append([e, q, t, j, float(probs[t, j]), position, digest(actual)])
        up_leases = [
            entry for entry in plan["leases"] if not entry["projection"] and entry["expert"] == e
        ]
        span = i // up_leases[0]["rows"]
        for lease in plan["leases"]:
            if lease["expert"] != e or not lease["projection"]:
                continue
            require(lease["first_parts"] == parts, "read partition")
            lo, hi = (lease[key] * plan["page_k"][1] for key in ("page", "stop"))
            require(
                (lo, hi) == (i * lease["part"] // parts, i * (lease["part"] + 1) // parts),
                "K domain",
            )
            # Enumerate element intersections, independently of the page-ratio formula.
            bands = sorted({col // span for col in range(lo, hi)})
            require(lease["blocks"] == 1, "this small fixture expects one token block")
            marks = [plan["hidden_ns"][grouped * width + b] for b in bands]
            require(
                min(marks) > 0 and max(marks) == lease["ready_ns"] <= lease["issue_ns"],
                "wait union",
            )
            lease["expected_bands"] = bands
            lease["earlier_than_full"] = lease["issue_ns"] < max(
                plan["hidden_ns"][grouped * width : grouped * width + i // span]
            )
        grouped += count
    require(seen == {p for p, e in enumerate(ids.flatten().tolist()) if e >= 0}, "slot domain")
    require(not read(address + 2 * grouped * pitch, 2 * pitch).any(), "written suffix guard")
    plan["hidden_ns"] = {idx: v for idx, v in enumerate(plan["hidden_ns"]) if v}
    return (y, ids, probs), dict(
        parts=parts,
        offset=shift,
        row_padding=guards,
        physical_segments=segments,
        layout=manifest["activation_maps"],
        records=records,
        plan=plan,
        x=digest(x),
        output=digest(y),
        reference=digest(ref),
        max_abs=float((y.float() - ref.float()).abs().max()),
        artifacts=json.loads((folder / "hashes.json").read_text()),
    )


def main(root: Path) -> None:
    env.require_idle(0)
    stamp = env.stamp() | dict(uuid=str(torch.cuda.get_device_properties(0).uuid), seed=919)
    for w in ("W1", "W5"):
        spec = jq.MoESpec.from_json(SPECS[w])
        block = jq.JqMoEBlock.random(spec, torch.device("cuda:0"), seed=919)
        gen = torch.Generator(device="cuda").manual_seed(920)
        x = torch.randn((2, spec.hidden), device="cuda", dtype=torch.bfloat16, generator=gen)
        k = spec.routing.top_k
        ids = torch.arange(k, device="cuda", dtype=torch.int32).repeat(2, 1)
        ids[0, 1] = ids[0, 0]
        ids[1, 2] = -1
        probs = torch.arange(1, 2 * k + 1, device="cuda", dtype=torch.float32).reshape(2, k)
        probs[ids < 0] = 0
        probs /= probs.sum(-1, keepdim=True)
        native = {}
        for mode in ("internal", "external"):
            cases = (
                [("native", None)]
                if mode == "internal"
                else [("replay", None), ("duplicates", (ids, probs))]
            )
            for label, route in cases:
                for variant, parts, shift, pad in [
                    ("cut1", 1, 0, 0),
                    ("cut2", 2, 0, 0),
                    ("shifted", 2, 64, 0),
                    ("padded", 2, 64, 64),
                    ("segmented", 2, 64, 64),
                ]:
                    path = root / f"{w}-{mode}" / variant
                    if label == "replay":
                        route = native[variant][1:]
                    result, evidence = observe(
                        path, mode, block, x, route, parts, shift, pad, variant == "segmented"
                    )
                    if mode == "internal":
                        native[variant] = result
                    if label == "replay":
                        require(torch.equal(result[0], native[variant][0]), "gate boundary")
                    if variant == "cut2":
                        unshifted = result[0]
                    if shift:
                        require(torch.equal(result[0], unshifted), "address change altered output")
                    with gzip.open(path / f"{label}.json.gz", "xt") as f:
                        json.dump(
                            dict(stamp=stamp, w=w, mode=mode, case=label, **evidence),
                            f,
                            allow_nan=False,
                        )
                    print(w, mode, label, variant, evidence["max_abs"], flush=True)
        del block


if __name__ == "__main__":
    with torch.no_grad():
        main(Path(sys.argv[1]))
