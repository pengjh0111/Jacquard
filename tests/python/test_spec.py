from dataclasses import replace
from pathlib import Path

import pytest
from jacquard.spec import DType, MoESpec, Routing, RoutingMode, SharedExpert, SpecError, load_policy

SPEC = MoESpec(256, 128, 16, Routing(RoutingMode.internal, 4), DType.bf16)
POLICY = Path(__file__).resolve().parents[2] / "compiler" / "config" / "policy.yaml"


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"hidden": 0}, "hidden"),
        ({"intermediate": 3.5}, "intermediate"),
        ({"num_experts": True}, "num_experts"),
        ({"shared": SharedExpert(-1)}, r"shared\.intermediate"),
        ({"dtype": DType.f32}, "dtype"),
        ({"routing": replace(SPEC.routing, top_k=0)}, r"routing\.top_k"),
        ({"routing": replace(SPEC.routing, top_k=17)}, r"routing\.top_k"),
        ({"routing": replace(SPEC.routing, logits_dtype=DType.f16)}, r"routing\.logits_dtype"),
        ({"buckets": ()}, "buckets"),
        ({"buckets": (0, 1)}, "buckets"),
        ({"buckets": (1, 4, 4)}, "buckets"),
    ],
)
def test_spec_validation(changes, field):
    with pytest.raises(SpecError, match=field):
        replace(SPEC, **changes).validate()


@pytest.mark.parametrize("shared", [None, SharedExpert(256)])
def test_json_roundtrip(shared):
    spec = replace(SPEC, shared=shared)
    assert MoESpec.from_json(spec.to_json()) == spec


def test_policy_override():
    policy = load_policy(POLICY, {"select.replicate_max_tokens": 16, "warps.compute_wgs": 1})
    assert policy["select"]["replicate_max_tokens"] == 16
    assert policy["warps"]["compute_wgs"] == 1
    assert policy["select"]["task_tokens"] == 16
    assert load_policy(POLICY)["select"]["replicate_max_tokens"] == 4


@pytest.mark.parametrize(
    "key", ["missing.task_tokens", "select.missing", "select", "select.replicate_max_tokens.x"]
)
def test_unknown_override(key):
    with pytest.raises(SpecError, match="unknown override"):
        load_policy(POLICY, {key: 16})


def test_unknown_json_field(tmp_path):
    path = tmp_path / "layer.json"
    path.write_text('{"unknown": 1,' + SPEC.to_json()[1:])
    with pytest.raises(SpecError, match="unknown"):
        MoESpec.from_json(path)
