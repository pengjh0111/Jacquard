"""Check causal witnesses against the exact lowering and generated address."""

import hashlib
import importlib.util
import re
from pathlib import Path

from archive import strict
from bundle import read
from evidence import digest, require
from matrix import WORKLOADS

HERE = Path(__file__).resolve().parent


def verify_views(path: Path, *, padded: bool = False, segmented: bool = False) -> tuple:
    spec = importlib.util.spec_from_file_location(
        "checker", HERE.parents[2] / "python/jacquard/tools/plancheck.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    files = read(path)
    commits = set()
    count = early = down = 0
    outputs = {}
    content_by_slot = {}
    devices = set()
    expected = set()
    variants = [("cut1", 1, 0, 0), ("cut2", 2, 0, 0), ("shifted", 2, 64, 0)]
    panels = {}
    padded = padded or segmented
    if padded:
        variants.append(("padded", 2, 64, 64))
    if segmented:
        variants.append(("segmented", 2, 64, 64))
    for w in ("W1", "W5"):
        _, inner, experts, k, shared = WORKLOADS[w]
        for mode, case in (
            ("internal", "native"),
            ("external", "replay"),
            ("external", "duplicates"),
        ):
            for name, parts, shift, pad in variants:
                pitch = inner + pad
                directory = path / f"{w}-{mode}" / name
                record = directory / (case + ".json.gz")
                expected.add(record)
                require(record in files, "missing typed trace " + str(record))
                data = strict(files[record])
                stamp = data["stamp"]
                commits.add(stamp["commit"])
                devices.add(stamp["uuid"])
                require(
                    not stamp["dirty"]
                    and stamp["uuid"]
                    and stamp["seed"] == 919
                    and (w, mode, case, parts, shift)
                    == tuple(data[f] for f in ("w", "mode", "case", "parts", "offset")),
                    "typed trace identity",
                )

                def load(file, directory=directory, data=data):
                    raw = files[directory / (file + ".gz")]
                    require(
                        hashlib.sha256(raw).hexdigest() == data["artifacts"][file],
                        "typed file " + file,
                    )
                    return raw.decode()

                tiles = load("input.mlir")
                final = load("plan.mlir")
                source = load("kernel.cu")
                bounds = ", ".join(
                    str(i * inner // parts) for j in range(parts) for i in (j, j + 1)
                )
                ranges = f"read_ranges = array<i64: {bounds}>"
                require(
                    tiles.count(ranges) == 1
                    and final.count(ranges) == 2
                    and f"read_parts = {parts}" in final
                    and f"int readParts={parts};" in source,
                    "D1 range lowering",
                )
                require(
                    all(
                        f"grouped, {effect}, 1, {shift}, {pitch}, 16>" in tiles
                        and f"grouped, {effect}, 1, {shift}, {pitch}, 16>" in final
                        for effect in ("exclusive", "read")
                    ),
                    "D2 views",
                )
                moved = name == "segmented"
                if segmented:
                    bounds = f"64, {inner}, {inner}, 0" if moved else ""
                    relation = f"hidden_segments = array<i64: {bounds}>"
                    for code in (tiles, final):
                        require(
                            code.count("hidden_segments") == code.count(relation) == 2 * moved,
                            "D2 segmented view",
                        )
                    require(
                        source.count(f"using HiddenColumns = jq::ColumnMap<{bounds}>;") == 1,
                        "D2 segmented lowering",
                    )
                address = data["layout"][0][0]
                require(data["layout"][0][2] == pitch, "D2 descriptor pitch")
                if padded:
                    require(
                        f"int hiddenPitch={pitch};" in source
                        and f"int intermediate={inner};" in source,
                        "D2 writer pitch",
                    )
                    expected_guards = [
                        [
                            address + 2 * (j * pitch + inner - 64 * moved),
                            2 * pad,
                            hashlib.sha256(bytes(2 * pad)).hexdigest(),
                        ]
                        for j in range(len(data["records"]))
                        if pad
                    ]
                    require(data["row_padding"] == expected_guards, "D2 padding coverage")
                require(
                    f"int h={address};" in source and re.search(r"int h=\d+;", source),
                    "D2 descriptor base",
                )
                plan = data["plan"]
                size = plan["plan_tokens"] * (k + int(bool(shared))) * plan["hidden_stride"]
                marks = [0] * size
                for idx, t in plan["hidden_ns"].items():
                    require(0 <= int(idx) < size, "hidden log capacity")
                    marks[int(idx)] = t
                plan["hidden_ns"] = marks
                plan["publications"] = {int(idx): v for idx, v in plan["publications"].items()}
                module.check(plan)
                records = data["records"]
                ids = plan["ids"]
                slots = {
                    (t, j, e) for t, row in enumerate(ids) for j, e in enumerate(row) if e >= 0
                }
                require(
                    len(records) == len(slots) > 0
                    and {(t, j, e) for e, q, t, j, *_ in records} == slots,
                    "D2 association",
                )
                # q may change when a different lane groups the same slot.
                # Match on the actual inverse map, including duplicate expert IDs.
                key = (w, "native" if case == "replay" else case)
                signature = (
                    data["x"],
                    data["reference"],
                    sorted((t, j, e, weight, value) for e, _, t, j, weight, _, value in records),
                )
                require(
                    content_by_slot.setdefault(key, signature) == signature,
                    "D2 changed logical slot, probability or hidden value",
                )
                if segmented and pad:
                    slices = data["physical_segments"]
                    require(len(records) == len(slices), "D2 segment population")
                    for row, span in zip(records, slices, strict=True):
                        expert, _, token, slot, _, pos, _ = row
                        first, left, second, right = span
                        require(
                            first == pos + (2 * inner if moved else 0)
                            and second == pos + (0 if moved else 128)
                            and digest(left)
                            and digest(right)
                            and left != right,
                            "D2 segment coordinates",
                        )
                        identity = key, token, slot, expert
                        require(
                            panels.setdefault(identity, (left, right)) == (left, right),
                            "D2 segment contents",
                        )
                base = {}
                for i, (e, q, _t, _j, _weight, location, content) in enumerate(records):
                    first = base.setdefault(e, i)
                    require(
                        i - first == q and location == address + 2 * i * pitch and digest(content),
                        "D2 grouped position",
                    )
                for r in plan["leases"]:
                    e = r["expert"]
                    if not r["projection"] or e == experts:
                        continue
                    a, b = (r[key] * plan["page_k"][1] for key in ("page", "stop"))
                    require(
                        (a, b) == (r["part"] * inner // parts, (r["part"] + 1) * inner // parts)
                        and r["first_parts"] == parts,
                        "D1 K interval",
                    )
                    bands = sorted({i // 64 for i in range(a, b)})
                    start = base[e] * plan["hidden_stride"]
                    times = marks[start : start + inner // 64]
                    require(
                        bands == r["expected_bands"]
                        and min(times) > 0
                        and max(times[i] for i in bands) == r["ready_ns"] <= r["issue_ns"],
                        "D1 dependency",
                    )
                    require(r["earlier_than_full"] == (r["issue_ns"] < max(times)), "D1 order")
                    early += int(r["earlier_than_full"])
                    down += 1
                if case == "replay":
                    require(
                        outputs[w, "native", name][:2] == (data["output"], data["x"]),
                        "internal bridge",
                    )
                if shift:
                    y, x, origin, table = outputs[w, case, "cut2"]
                    require(
                        address == origin + 2 * shift
                        and (data["output"], data["x"], data["artifacts"]["runtime.bin"])
                        == (y, x, table),
                        "D2 isolation",
                    )
                if pad:
                    require(outputs[w, case, "shifted"][2] == address, "D2 mixed interventions")
                outputs[w, case, name] = (
                    data["output"],
                    data["x"],
                    address,
                    data["artifacts"]["runtime.bin"],
                )
                count += 1
    require(
        expected == {p for p in files if p.name.endswith(".json.gz")}
        and len(commits) == len(devices) == 1
        and down > 0,
        "typed trace set",
    )
    return count, early, down, next(iter(commits))


def segment_faults(path: Path) -> None:
    """Corrupt an observed panel and renew its payload digest, leaving the IR unchanged."""
    import json
    import lzma
    import tempfile

    from archive import serial
    from bundle import NAME, member
    from evidence import Reject

    rows = strict(lzma.decompress((path / NAME).read_bytes()))
    name = "W1-internal/segmented/native.json.gz"
    observed = read(path)[path / name]
    for field, cause in ((0, "D2 segment coordinates"), (1, "D2 segment contents")):
        obj = strict(observed)
        segment = obj["physical_segments"][0]
        if field == 0:
            segment[field] += 128
        else:
            segment[field] = hashlib.sha256(segment[field].encode()).hexdigest()
        rows[name] = member(json.dumps(obj).encode())
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / NAME).write_bytes(lzma.compress(serial(rows), preset=1))
            try:
                verify_views(root, segmented=True)
            except Reject as exc:
                require(str(exc) == cause, "unrelated segment rejection")
            else:
                raise Reject("accepted altered physical segment")
