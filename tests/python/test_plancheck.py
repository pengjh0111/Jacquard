"""Deterministic plan-log counterexamples. Also runnable without CUDA or torch."""

import copy
import runpy
from pathlib import Path

import numpy as np

pc = runpy.run_path(str(Path(__file__).resolve().parents[2] / "python/jacquard/tools/plancheck.py"))
check = pc["check"]


def fixture() -> dict:
    leases = []
    for p, (rows, pages, issue) in enumerate(((12, 32, 100), (16, 12, 300))):
        leases.append(
            dict(
                dict.fromkeys(pc["FIELDS"], 0),
                id=p,
                owner=p,
                executor=p,
                projection=p,
                end=rows,
                rows=rows,
                pages=pages,
                count=1,
                cost=100,
                width=64,
                issue_ns=issue,
                start_ns=issue + 1,
                end_ns=issue + 90,
                first_parts=1,
                last_parts=1,
                publish_ns=0 if p else 180,
                issues=1,
                states=1,
                strategy=0 if p else 3,
                stop=pages,
                blocks=1,
                selection_ns=issue - 2,
                token_rows=128,
                issued=1,
                completed=1,
                done_cost=100,
                idle=1,
            )
        )
    return dict(
        layer=dict(hidden=2048, intermediate=768, shared_intermediate=0, experts=128, top_k=1),
        workers=2,
        generation=1,
        plan_tokens=1,
        ids=[[0]],
        leases=leases,
        migrations=[],
        page_k=[64, 64],
        hidden_stride=24,
        hidden_ns=list(range(169, 181)) + [0] * 12,
        pack_ns=[50] + [0] * 127,
        publications={i: dict(epoch=1, lease=0, mark_ns=i + 169) for i in range(12)},
        forecasts=[dict(bootstrap_ns=10, predicted_end_ns=110) for _ in range(2)],
    )


def test_plan_causality() -> None:
    original = fixture()
    check(original)
    for name, diagnostic, path, update in [
        (
            "P01",
            "precedes contributor",
            ("leases", 0),
            dict(selection_ns=398, issue_ns=400, start_ns=401, publish_ns=480, end_ns=490),
        ),
        ("P02", "lease publication maximum", ("leases", 0), dict(publish_ns=0)),
        ("P03", "unknown strategy", ("leases", 0), dict(strategy=99)),
        ("late_hidden", "hidden dependency", ("hidden_ns",), {1: 301}),
        ("missing_hidden", "hidden dependency", ("hidden_ns",), {7: 0}),
        ("page_gap", "partial multi-unit lease", ("leases", 1), dict(page=1)),
        ("unknown_id", "invalid expert", ("ids", 0), {0: 128}),
        ("negative_id", "invalid expert", ("ids", 0), {0: -2}),
        ("early_pack", "packed activation", ("pack_ns",), {0: 105}),
        ("stale", "stale publication epoch", ("publications", 1), dict(epoch=0xFFFFFFFF)),
        ("wrong_winner", "wrong publishing part", ("publications", 0), dict(lease=1)),
        ("source", "Down source", ("leases", 1), dict(strategy=3)),
        ("retired", "after retirement", ("publications", 0), dict(mark_ns=191)),
        ("missing", "publication domain", (), dict(publications={})),
    ]:
        damaged = copy.deepcopy(original)
        obj = damaged
        for key in path:
            obj = obj[key]
        for key, value in update.items():
            obj[key] = value
        try:
            check(damaged)
        except ValueError as exc:
            if diagnostic not in str(exc):
                raise
            print(name, path, update, str(exc))
        else:
            raise AssertionError(f"{name} was accepted")


def test_log_bounds() -> None:
    for length, error in [(1, "unaligned"), (8, "truncated")]:
        try:
            pc["decode"](np.zeros(length, dtype=np.uint8), {"plan_header_words": 3})
        except ValueError as exc:
            if error not in str(exc):
                raise
        else:
            raise AssertionError(f"invalid log length {length} was accepted")


if __name__ == "__main__":
    test_plan_causality()
    test_log_bounds()
