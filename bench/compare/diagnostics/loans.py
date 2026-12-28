"""Keep the observed opportunity, decision, dispatch and return on each physical warp."""

import tempfile
from pathlib import Path

import numpy as np
from compare.diagnostics.timeline import Recorder
from compare.observations import sha, tensor


def observe(engine, artifact, data: dict, valid, layers: int) -> dict:
    (kernel,) = artifact.manifest["kernels"]
    recorder = Recorder(kernel)
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(layers):
            y, ids, *_ = engine.observe(
                i, data["x"], valid, recorder.stamps, data.get("ids"), data.get("weights")
            )
            file = Path(tmp) / f"{i}.npz"
            counts, _, rows = recorder.save(file)
            keep = np.isin(rows["code"], [96, 97, 120, 121, 122, 123])
            selected = rows[keep]
            warp = np.repeat(np.arange(len(counts)), counts)[keep]
            packet = np.column_stack((warp, selected["code"], selected["value"])).astype("<u4")
            out.append(
                dict(
                    layer=i,
                    ids=tensor(ids)["sha256"],
                    output=tensor(y)["sha256"],
                    digest=sha(file.read_bytes()),
                    events=len(rows),
                    maximum=int(counts.max()),
                    packets=packet.tobytes().hex(),
                )
            )
    return dict(
        layers=out,
        capacity=recorder.capacity,
        warps=recorder.warps,
        grid=recorder.grid,
        image=sha((artifact.dir / "kernel.cubin").read_bytes()),
    )
