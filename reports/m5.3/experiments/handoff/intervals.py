"""Join CTA-local frame keys. Co-occurrences share one uncovered interval."""

from collections import Counter

import numpy as np


def stats(values):
    return [len(values), *np.percentile(values, [10, 50, 90]).tolist()] if len(values) else [0]


def decode(stamps, events, k, experts):
    origin = int(stamps[:, 0].min())
    events[:, 1] -= origin
    events[:, 3] &= 0xFFFFFFFF
    warps = k["threads"] // 32

    def event(code):
        return events[events[:, 2] == code]

    def keys(x):
        return (x[:, 0] // warps << 32) | x[:, 3]

    def keyed(code):
        v = event(code)
        order = np.argsort(keys(v))
        return v[order]

    def time(code, last=False):
        x = event(code)
        return int(x[:, 1].max() if last else x[:, 1].min()) if len(x) else None

    epoch = np.unique(event(135)[:, 3])
    assert len(epoch) == 1
    full = event(74)
    order = np.argsort(keys(full))
    indexes = keys(full)[order]
    assert len(np.unique(indexes)) == len(indexes)
    group = full[order, 0]
    cta = group // warps
    key = full[order, 3]

    def same(code):
        x = event(code)
        assert np.array_equal(x[:, 0], full[:, 0]), code
        return x[order, 3]

    def at(code, delta=0):
        x = keyed(code)
        assert np.array_equal(keys(x) + delta, indexes), code
        return x[:, 1]

    lease, meta, unit, part, variant = map(same, [77, 78, 132, 133, 134])
    expert = (meta >> 16) & 0x3FFF
    shared = expert == experts
    alloc, claim, ready, begin, issued, end, epi, release = (
        at(53, -1),
        at(95),
        at(74),
        at(75),
        at(131),
        at(76),
        at(73),
        at(130),
    )
    stages = [alloc, claim, ready, begin, issued, end, epi, release]
    for j, (a, b) in enumerate(zip(stages[:-1], stages[1:], strict=True)):
        assert np.all(a <= b), (j, np.sum(a > b))
    assert np.all((cta[1:] != cta[:-1]) | (key[1:] == key[:-1] + 1))
    assert np.all((cta[2:] != cta[:-2]) | (release[:-2] <= alloc[2:]))
    window = np.isin(events[:, 2], [108, 109])
    denied = events[window]
    left = np.searchsorted(indexes, keys(denied))
    assert np.array_equal(indexes[left], keys(denied))
    start = alloc.copy()
    np.minimum.at(start, left, denied[:, 1])
    pending = start < alloc
    same_cta = cta[:-1] == cta[1:]
    has_prior = key > 0
    short = (alloc[1:] < release[:-1]) & same_cta
    group_order = np.lexsort((begin, group))
    a, b = group_order[:-1], group_order[1:]
    stay = group[a] == group[b]
    a, b = a[stay], b[stay]
    assert np.all(end[a] <= begin[b])
    # Complete union of per-CTA [first math, drain) regions. Sample the
    # complement once per CTA. Failure observations are points, not durations.
    idx = np.lexsort((begin, cta))
    gaps = []
    covered = 0
    for local in np.split(idx, np.flatnonzero(np.diff(cta[idx])) + 1):
        stop = np.maximum.accumulate(end[local])
        gap = begin[local[1:]] - stop[:-1]
        gaps.extend((cta[local[0]], stop[i], begin[local[i + 1]]) for i in np.flatnonzero(gap > 0))
        covered += int(stop[-1] - begin[local[0]] - np.maximum(0, gap).sum())
    reasons = [56, 101, 102, 104, 105, 108, 109]
    mask_counts = Counter()
    if gaps:
        lower = np.array([c * 2**40 + s for c, s, t in gaps])
        upper = np.array([c * 2**40 + t for c, s, t in gaps])
        codes = np.zeros(len(lower), dtype=np.int64)
        for j, code in enumerate(reasons):
            x = event(code)
            pos = np.sort((x[:, 0] // warps) * 2**40 + x[:, 1])
            codes |= (np.searchsorted(pos, upper) > np.searchsorted(pos, lower)).astype(
                np.int64
            ) << j
        for mask, duration in zip(codes, upper - lower, strict=True):
            mask_counts[int(mask)] += int(duration)
    winner = event(82)
    winner = winner[winner[:, 3] > 0]
    assert len(winner)
    pages = meta & 65535
    ids = np.unique(np.r_[0, np.argmin(begin), np.argmax(epi), np.argmax(alloc - start)])
    sample = np.stack(
        [
            cta,
            group % warps,
            key,
            lease,
            unit,
            part >> 16,
            part & 65535,
            pages,
            meta >> 31,
            expert,
            variant & 255,
            (variant >> 8) & 255,
            variant >> 16,
            *stages,
        ],
        axis=1,
    )[ids].tolist()
    t0, t1 = int(begin.min()), int(end.max())
    count = int(pages.sum())
    return dict(
        epoch=int(epoch[0]),
        units=len(key),
        overlap=int(short.sum()),
        edges=int(has_prior.sum()),
        pages=count,
        pages_per_us=count * 1000 / (t1 - t0),
        stamp_ns=dict(
            valid=time(136),
            logits=time(21),
            counts=time(23),
            bootstrap=time(1),
            placement=time(13),
            first_claim=time(95),
            prime_done=time(62),
            first_routed_full=int(ready[~shared].min()),
            routed=int(begin[~shared].min()),
            shared=int(begin[shared].min()) if shared.any() else None,
            last_issue=int(issued.max()),
            drain=t1,
            last_epi=int(epi.max()),
            last_epi_shared=bool(shared[epi.argmax()]),
            last_sum=int(winner[:, 1].max()),
            last_reclaim=int(release.max()),
            notify=time(47, True),
            controller=int(event(18)[event(18)[:, 0] // warps == k["workers"], 1].max()),
            exit=time(19, True),
        ),
        failures=len(denied),
        blocked_frames=int(pending.sum()),
        window_wait_ns=stats((alloc - start)[pending]),
        claim_ns=stats(claim - alloc),
        to_full_ns=stats(ready - claim),
        drain_ns=stats(end - issued),
        gap_ns=stats(begin[b] - end[a]),
        math_span_ns=covered,
        uncovered_ns=sum(mask_counts.values()),
        masks_ns=dict(mask_counts),
        max_records=int(np.bincount(events[:, 0]).max()),
        sample=sample,
    )
