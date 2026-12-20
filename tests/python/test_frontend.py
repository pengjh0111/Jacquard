import subprocess
from pathlib import Path

import jacquard as jq
import pytest
import torch
from jacquard.driver import package_dir
from jacquard.frontend import export
from jacquard.frontend.importer import FrontendError, to_graph_ir
from torch import nn


@pytest.mark.parametrize(
    "spec",
    [
        jq.MoESpec(256, 128, 16, jq.Routing(jq.RoutingMode.internal, 4), jq.DType.bf16),
        jq.MoESpec(
            128,
            64,
            8,
            jq.Routing(jq.RoutingMode.external, 2),
            jq.DType.bf16,
            shared=jq.SharedExpert(64),
            buckets=(1,),
        ),
        jq.MoESpec(704, 448, 24, jq.Routing(jq.RoutingMode.internal, 4), jq.DType.f16),
    ],
)
def test_import_parses(spec):
    ir = to_graph_ir(export(jq.JqMoEBlock.meta(spec)), spec.buckets)
    subprocess.run(
        [package_dir() / "bin" / "jq-opt"], input=ir, text=True, check=True, capture_output=True
    )


def test_qwen3_graph_text():
    route = jq.Routing(jq.RoutingMode.internal, 8, renorm=True, logits_dtype=jq.DType.bf16)
    spec = jq.MoESpec(2048, 768, 128, route, jq.DType.bf16)
    expected = Path(__file__).resolve().parents[1] / "lit" / "Inputs" / "internal.mlir"
    assert to_graph_ir(export(jq.JqMoEBlock.meta(spec)), spec.buckets) == expected.read_text()


def test_extra_aten_rejected():
    class Unsupported(nn.Module):
        def forward(self, x):
            return x + 2

    graph = torch.export.export(Unsupported(), (torch.empty(2, 128),), strict=False)
    with pytest.raises(FrontendError, match="aten.add.Tensor"):
        to_graph_ir(graph, (1, 2))


def test_missing_calibration(monkeypatch, tmp_path):
    import os

    from jacquard import driver

    package = driver.package_dir()
    (tmp_path / "targets").symlink_to(package / "targets", target_is_directory=True)
    (tmp_path / "include").symlink_to(package / "include", target_is_directory=True)
    (tmp_path / "bin").symlink_to(package / "bin", target_is_directory=True)
    (tmp_path / "data").mkdir()
    for name in ("ops.json", "policy.yaml"):
        (tmp_path / "data" / name).symlink_to(package / "data" / name)
    monkeypatch.setattr(driver, "package_dir", lambda: tmp_path)
    with pytest.raises(
        jq.CompileError, match=r"calibration .*unavailable .*python -m jqcalibrate .*--out"
    ):
        spec = jq.MoESpec.from_json(Path(__file__).parents[2] / "specs" / "synthetic.json")
        jq.compile(spec, device=int(os.getenv("JQ_TEST_DEVICE", "0").split(":")[-1]))
