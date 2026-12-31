"""Check both warp schedules against the same restored checkpoint and routes."""

import os
from dataclasses import replace
from pathlib import Path

import jacquard as jq
import pytest
import torch
from checks import assert_close_to_reference
from jacquard import reference
from torch import Tensor


def restore(tensors: dict[str, Tensor], block: tuple[int, int]) -> dict[str, Tensor]:
    rows, cols = block
    result = {}
    for key in ("w13", "w2"):
        value = tensors[key].cuda()
        experts, m, n = value.shape
        scale = tensors[key + "_scale"].cuda()
        tiles = value.view(experts, m // rows, rows, n // cols, cols)
        result[key] = (tiles.float() * scale[:, :, None, :, None]).reshape(value.shape).bfloat16()
    return result


def test_layer(checkpoint: Path) -> None:
    torch.manual_seed(17)
    source, load = jq.from_checkpoint(checkpoint, layer=0, ranks=1)
    bf16 = jq.Encoding(jq.DType.bf16)
    spec = replace(source, act=bf16, weight=bf16)
    weights = restore(load(rank=0), source.weight.scale)
    engines = []
    for schedule in (
        None,
        Path(__file__).with_name("split.mlir"),
        Path(__file__).with_name("steady.mlir"),
    ):
        artifact = jq.compile(spec, gpu="sm90", schedule=schedule)
        engine = jq.Engine(artifact)
        engine.set_layer(0, weights)
        engines.append(engine)
    for tokens in (1, 64, 1024):
        x = torch.randn(tokens, spec.hidden, dtype=torch.bfloat16, device="cuda")
        scores = torch.randn(tokens, spec.num_experts, device="cuda")
        logits, ids = scores.topk(spec.top_k)
        args = x, ids.int(), logits.softmax(1)
        expected = reference.moe_experts(spec, *args, weights)
        for engine in engines:
            assert_close_to_reference(engine.forward(0, *args), expected, jq.DType.bf16)


LINEAR = """
func.func @layer(%x: !dynamic_graph.rows<token, 256xbf16>, %ids: tensor<?x2xi32>,
                 %tw: tensor<?x2xf32>, %matrix: !dynamic_graph.weight<expert, 256x256xbf16>)
    -> !dynamic_graph.rows<token, 256xbf16>
    attributes {jq.ranks = 1 : i64, jq.placement = [[0], [0], [0]], jq.max_tokens = 1024 : i64} {
  %r = dynamic_graph.exchange %x by %ids : (!dynamic_graph.rows<token, 256xbf16>, tensor<?x2xi32>)
      -> !dynamic_graph.rows<routed, 256xbf16>
  %a = dynamic_graph.contract %r, %matrix : (!dynamic_graph.rows<routed, 256xbf16>,
      !dynamic_graph.weight<expert, 256x256xbf16>) -> !dynamic_graph.rows<routed, 256xf32>
  %o = dynamic_graph.encode %a : (!dynamic_graph.rows<routed, 256xf32>)
      -> !dynamic_graph.rows<routed, 256xbf16>
  %y = dynamic_graph.reduce %o by %ids weights %tw : (!dynamic_graph.rows<routed, 256xbf16>,
      tensor<?x2xi32>, tensor<?x2xf32>) -> !dynamic_graph.rows<token, 256xbf16>
  return %y : !dynamic_graph.rows<token, 256xbf16>
}
"""


@pytest.mark.parametrize("structure", ["linear", "unary", "shared"])
def test_structure(structure: str) -> None:
    torch.manual_seed(13)
    enc = jq.Encoding(jq.DType.bf16)

    def matrix(n: int, h: int) -> Tensor:
        return torch.randn(n, h, 256, device="cuda", dtype=torch.bfloat16) / 16

    if structure == "linear":
        graph = LINEAR
        weights = {"matrix": matrix(3, 256)}
    else:
        shared = structure == "shared"
        expr = jq.ScalarExpr.trace(
            (lambda x, y: torch.sigmoid(x) * y) if shared else (lambda x: torch.sigmoid(x))
        )
        graph = jq.MoESpec(
            256, 256, 3, 2, expr, enc, enc, 256 if shared else None, 1, ((0,),) * 3, 1024
        )
        weights = {"w13": matrix(3, 256 * expr.arity), "w2": matrix(3, 256)}
        if shared:
            weights.update(sw13=matrix(1, 512), sw2=matrix(1, 256))
    engine = jq.Engine(jq.compile(graph, gpu="sm90"))
    engine.set_layer(0, weights)
    for n in (1, 64, 1024):
        x = matrix(1, n)[0]
        logits, ids = torch.rand(n, 3, device="cuda").topk(2)
        ids = ids.int()
        tw = logits.softmax(-1)
        if structure == "linear":
            raw = (x.float() @ weights["matrix"].float().transpose(1, 2)).bfloat16()
            slots = raw[ids, torch.arange(n, device="cuda")[:, None]]
            expected = (slots.float() * tw[..., None]).sum(1).bfloat16()
        else:
            expected = reference.moe_experts(graph, x, ids, tw, weights)
        assert_close_to_reference(engine.forward(0, x, ids, tw), expected, jq.DType.bf16)

@pytest.mark.parametrize("key,layer",[("JQ_QWEN3_30B_A3B_PATH",0),("JQ_GLM_4_5_AIR_PATH",1)])
def test_fp8(key:str,layer:int)->None:
    torch.manual_seed(101)
    spec,load=jq.from_checkpoint(os.environ[key],layer=layer,ranks=1)
    weights={k:t.cuda() for k,t in load(rank=0).items()}
    engines=[]
    for tile,stages in [("64x256",4),("128x256",3)]:
        artifact=jq.compile(spec,gpu="sm90",tile=tile)
        assert artifact.layout["stages"]==stages
        engine=jq.Engine(artifact)
        engine.set_layer(layer,weights)
        engines.append(engine)
    for n in (1,64,1024):
        x=torch.randn(n,spec.hidden,dtype=torch.bfloat16,device="cuda")
        logits,ids=torch.randn(n,spec.num_experts,device="cuda").topk(spec.top_k)
        args=x,ids.int(),logits.softmax(-1)
        expected=reference.moe_experts(spec,*args,weights)
        for engine in engines:
            assert_close_to_reference(engine.forward(layer,*args),expected,jq.DType.bf16)
