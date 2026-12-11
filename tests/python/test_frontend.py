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
