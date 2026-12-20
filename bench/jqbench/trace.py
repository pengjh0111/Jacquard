"""Summarize traced work on each SM and report the completion tail."""

from statistics import median

import numpy as np
from jacquard.tools.trace import NAMES


def summarize(records: np.ndarray, manifest: dict) -> dict:
    kinds = {name: records[records["kind"] == i] for i, name in enumerate(NAMES) if name}
    origin = int(kinds["entry"]["t_begin"].min())
    span = int(kinds["exit"]["t_end"].max()) - origin
    by_sm = []
    for sm in range(manifest["kernels"][0]["grid"]):
        local = records[records["sm"] == sm]
        # The last useful item is this worker's finish. Exit includes
        # waiting for global completion and would erase the tail.
        work = local[local["kind"] < 8]
        ready = int(local["t_end"][local["kind"] == NAMES.index("bootstrap_done")][0])
        finish = int(work["t_end"].max()) if len(work) else ready
        waits = {
            key: int((local[key].astype(np.uint64) * local["executors"]).sum())
            for key in ("page_wait", "first_wait", "event", "idle")
        }
        chains = work[work["kind"] == NAMES.index("chain")]
        phases = {}
        for phase, name in enumerate(("w13", "w2")):
            segment = chains[chains["phase"] == phase]
            phases[name] = dict(
                fragments=len(segment),
                delegated=int(segment["delegated"].sum()),
                pages=int(segment["pages"].sum()),
                begin_ns=int(segment["t_begin"].min()) - origin if len(segment) else None,
                end_ns=int(segment["t_end"].max()) - origin if len(segment) else None,
                first_page_cycles=int(segment["first_wait"].sum()),
                all_page_cycles=int(segment["page_wait"].sum()),
            )
        counts = np.bincount(work["kind"], minlength=8)
        by_sm.append(
            dict(
                sm=sm,
                finish_ns=max(finish, ready) - origin,
                wait_cycles=waits,
                items={name: int(counts[i]) for i, name in enumerate(NAMES[:8]) if name},
                phases=phases,
            )
        )
    ends = [s["finish_ns"] for s in by_sm[: manifest["kernels"][0]["workers"]]]
    tail = max(ends) - median(ends)
    milestones = {
        name: int(part["t_begin"].min()) - origin for name, part in kinds.items() if len(part)
    }
    return dict(
        duration_ns=span,
        transfers=[
            dict(
                kind=name,
                lease=int(r["lease"]),
                source=int(r["row"]),
                destination=int(r["page"]),
                time_ns=int(r["t_begin"]) - origin,
            )
            for name in ("migration", "grant")
            for r in kinds[name]
        ],
        tail_ns=tail,
        tail_fraction=tail / span,
        by_sm=by_sm,
        first_ns=milestones,
        dispatch_cycles={
            name: float(part["dispatch_cycles"].mean())
            for name, part in kinds.items()
            if len(part) and name in NAMES[:8]
        },
    )
