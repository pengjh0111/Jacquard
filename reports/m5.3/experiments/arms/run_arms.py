"""Independent captures build the read-only schedule suffix for replay."""

import json
import os
import struct
import sys
from pathlib import Path

import torch
from baseline import cases
from collect import ROOT, Dataset, abba, bindings, env, setup, tensor
from compare.run import clocks
from jacquard.tools.plancheck import check
from measure_core import admit

import build


def equal(a, b):
    if isinstance(a, tuple):
        return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    return torch.equal(a, b)


def canonical(plan):
    check(plan)
    assert not plan["migrations"] and not plan["mode_changes"]
    keys = (
        "id owner executor projection expert block begin end rows pages count offset width "
        "first_parts last_parts issues states strategy mode page stop blocks part token_rows"
    ).split()
    return [[lease[k] for k in keys] for lease in plan["leases"]]


def arm(ds, m, jobs, stamp, folder="arms"):
    n = max(j["layers"] for j in jobs.values())
    art = build.path(ds.key, m, "F0")
    a = build.load(art)
    cfg = a.manifest
    grid = cfg["kernels"][0]["grid"]
    # Set aside an upper bound for every lease and the prefix storage.
    size = 128 * cfg["plan_capacity"] + 65536
    base = (build.path(ds.key, m, "F1") / "runtime.bin").read_bytes()
    cfg["runtime_bytes"] = len(base) + size * n + 4 * n
    (art / "manifest.json").write_text(json.dumps(cfg))
    with open(art / "runtime.bin", "wb") as f:
        f.write(base)
        f.truncate(cfg["runtime_bytes"])
    engines = [setup(ds, m, k, "prod", n) for k in ("F0", "F1", "F2", "capture")]
    stats = [e.artifact.manifest["kernels"][0] for e in engines]
    buf = torch.empty(grid * 9 + size // 8, dtype=torch.int64, device="cuda")
    ts = buf[: grid * 9].view(grid, 9)
    hdr = buf[grid * 9 :].view(torch.int32)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for (r, b), job in jobs.items():
        path = ROOT / folder / f"{ds.key}-{r}-{b}.json"
        if path.exists():
            continue
        layers = job["layers"]
        data = tensor(job["data"])
        packages = [bindings(e, data, layers) for e in engines]
        calls = [p[0] for p in packages]
        args = packages[1][2]
        blobs = []
        pre = []
        offsets = []
        offset = len(base) + 4 * n
        for i in range(layers):
            raw = calls[1][i]()
            ref, err = admit(engines[1], data, raw, ds, tensor(ds.state(i)))
            start.record()
            captured = engines[3].observe(i, timestamps=ts, **args)
            end.record()
            assert equal(raw, captured if m == "internal" else captured[0])
            length, total = hdr[:2].tolist()
            assert 0 < length < size - 8 and total > 0
            pre.append(1000 * start.elapsed_time(end))
            blobs.append(hdr[2:].view(torch.uint8)[:length].cpu().numpy().tobytes())
            offsets.append(offset // 4)
            offset += length
        suffix = struct.pack(f"<{n}I", *(offsets + [0] * (n - layers))) + b"".join(blobs)
        host = torch.frombuffer(bytearray(suffix), dtype=torch.uint8).pin_memory()
        start.record()
        engines[0]._table[len(base) : len(base) + len(suffix)].copy_(host, non_blocking=True)
        end.record()
        end.synchronize()
        upload = 1000 * start.elapsed_time(end)
        for i in range(layers):
            expected = calls[1][i]()
            assert equal(calls[0][i](), expected) and equal(calls[2][i](), expected)
        plans = [e.dump_plan(b, args) for e in engines[:3]]
        logical = [canonical(p) for p in plans]
        assert logical[0] == logical[1] == logical[2]
        assert plans[0]["ids"] == plans[1]["ids"] == plans[2]["ids"]
        before = clocks()
        a = abba(calls[0], calls[1])
        c = abba(calls[1], calls[2])
        after = clocks()
        entry = dict(
            stamp=stamp,
            w=ds.key,
            r=r,
            b=b,
            layers=layers,
            before=before,
            after=after,
            capture_layer_us=pre,
            upload_us=upload,
            suffix_bytes=len(suffix),
            kernels=stats,
            leases=len(logical[0]),
            units=sum(lease["end"] - lease["begin"] for lease in plans[0]["leases"]),
            f0_f1=a,
            f1_f2=c,
        )
        path.write_text(json.dumps(entry, allow_nan=False))
        print(ds.key, r, b, a[-1]["A"][1], a[-1]["B"][1], c[-1]["A"][1], c[-1]["B"][1], flush=True)


if __name__ == "__main__":
    env.require_idle(0)
    stamp = env.stamp()
    stamp.update(seed=919, uuid=str(torch.cuda.get_device_properties(0).uuid))
    (ROOT / "arms").mkdir(exist_ok=True)
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for group in [cases()[:6], cases()[6:]][: int(sys.argv[1])]:
            for w, m in dict.fromkeys(
                (w, "internal" if r == "natural" else "external") for w, r, _ in group
            ):
                ds = Dataset(w, Path(os.environ["JQ_CACHE"]), 919)
                jobs = {
                    (r, b): ds.job(b, r)[0]
                    for k, r, b in group
                    if w == k and (r == "natural") == (m == "internal")
                }
                arm(ds, m, jobs, stamp)
                torch.cuda.empty_cache()
