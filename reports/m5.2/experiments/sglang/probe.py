"""Synthetic local runner probe. No server or model loading."""

import argparse
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from sglang.srt.plugins import load_plugins


def main():
    load_plugins()
    load_plugins()
    import jacquard as jq
    from jacquard import reference
    from sglang.srt.arg_groups.choices import MOE_RUNNER_BACKEND_CHOICES
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardCombineInput,
        StandardDispatchOutput,
        StandardTopKOutput,
    )
    from sglang.srt.layers.moe.utils import resolve_moe_runner_backend
    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
    from sglang.srt.runtime_context import get_flags

    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tests"))
    from checks import assert_close_to_reference

    parser = argparse.ArgumentParser()
    parser.add_argument("--moe-runner-backend", choices=MOE_RUNNER_BACKEND_CHOICES)
    args = parser.parse_args()
    get_flags().moe.runner_backend = resolve_moe_runner_backend(args.moe_runner_backend)
    layer = torch.nn.Module()
    layer.moe_tp_size = layer.moe_ep_size = 1
    c = MoeRunnerConfig(
        num_experts=8,
        num_local_experts=8,
        top_k=2,
        layer=layer,
        hidden_size=2048,
        intermediate_size_per_partition=768,
        params_dtype=torch.bfloat16,
        gate_up_interleaved=False,
    )
    method = UnquantizedFusedMoEMethod()
    method.create_moe_runner(layer, c)
    assert method.get_moe_runner_backend(layer).value == "jacquard"
    spec = jq.MoESpec(
        c.hidden_size,
        c.intermediate_size_per_partition,
        c.num_experts,
        jq.Routing(jq.RoutingMode.external, c.top_k),
        jq.DType.bf16,
        buckets=(64,),
    )
    layer.engine = jq.Engine(jq.prepare(spec))
    torch.manual_seed(318)

    def weight(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda") * 0.02

    layer.w13_weight = weight(8, 1536, 2048)
    layer.w2_weight = weight(8, 2048, 768)
    layer.engine.set_layer(0, {"w13": layer.w13_weight, "w2": layer.w2_weight})
    layer.valid = torch.tensor([17], dtype=torch.int32, device="cuda")
    x = weight(17, 2048)
    logits = torch.randn(17, 8, device="cuda")
    w, ids = logits.topk(2)
    ids = ids.int()
    w = w.softmax(dim=-1)
    dispatch = StandardDispatchOutput(x, None, StandardTopKOutput(w, ids, logits))

    def run():
        result = method.forward_cuda(layer, dispatch)
        assert isinstance(result, StandardCombineInput) and result.route_index is None
        return result.hidden_states

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        first = run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run()
        ref = reference.moe_experts(x, ids, w, layer.w13_weight, layer.w2_weight)
        assert_close_to_reference(first, ref, jq.DType.bf16)
        for _ in range(10):
            graph.replay()
            assert torch.equal(first, out)
        print(
            json.dumps(
                dict(
                    command="bash reports/m5.2/experiments/sglang/run.sh",
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])),
                    torch=str(torch.__version__),
                    dependencies={
                        name: version(name)
                        for name in [
                            "transformers",
                            "flashinfer-python",
                            "nvidia-cutlass-dsl",
                            "meteorjson",
                            "apache-tvm-ffi",
                        ]
                    },
                    shape=list(out.shape),
                    max_abs=(out.float() - ref.float()).abs().max().item(),
                    replays=10,
                    backend=method.runner.runner_backend.value,
                    gpu=str(torch.cuda.get_device_properties(0).uuid),
                )
            )
        )


if __name__ == "__main__":
    main()
