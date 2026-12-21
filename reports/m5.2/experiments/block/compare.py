"""Graph timing on the installed model worker for equal inputs at each layer."""

import json
import os
import sys
from pathlib import Path
from time import perf_counter

import torch
from jacquard import DType, reference
from safetensors import safe_open
from vllm import LLM
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.layer import FusedMoE
from vllm.plugins import load_general_plugins

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tests"))
from checks import assert_close_to_reference  # noqa: E402


def replay(work):
    for _ in range(3):
        work()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    start = perf_counter()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        work()
        work()
    compile_s = perf_counter() - start
    for _ in range(5):
        graph.replay()
    pairs = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(50)
    ]
    for a, b in pairs:
        a.record()
        graph.replay()
        b.record()
    torch.cuda.synchronize()
    return dict(capture_s=compile_s, us=[a.elapsed_time(b) * 1000 / 4 for a, b in pairs])


@torch.inference_mode()
def measure(model):
    layers = [layer.mlp for layer in model.model.layers]
    enabled = os.environ["JQ_VLLM"] == "1"
    methods = [type(m.experts.quant_method).__name__ for m in layers]
    assert len(methods) == 2 and all((m == "JacquardExperts") == enabled for m in methods)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    rows = []
    with (
        torch.cuda.stream(stream),
        safe_open("model/model.safetensors", framework="pt", device=0) as tensors,
    ):
        for b in (1, 3, 17, 64):
            torch.manual_seed(380 + b)
            inputs = torch.randn((2, b, 2048), device="cuda", dtype=torch.bfloat16)
            live = torch.empty_like(inputs)
            routed = []
            max_error = []
            for i, mlp in enumerate(layers):

                def read(kind, i=i):
                    return torch.stack(
                        [
                            tensors.get_tensor(
                                f"model.layers.{i}.mlp.experts.{e}.{kind}_proj.weight"
                            )
                            for e in range(8)
                        ]
                    )

                x = inputs[i]
                logits = mlp.gate(x)[0]
                w, ids, _ = FusedMoE.select_experts(
                    hidden_states=x,
                    router_logits=logits,
                    top_k=2,
                    use_grouped_topk=False,
                    renormalize=True,
                    indices_type=torch.int32,
                )
                routed.append((w, ids))
                ref = reference.moe_experts(
                    x, ids, w, torch.cat((read("gate"), read("up")), 1), read("down")
                )
                out = mlp(x.clone())
                assert_close_to_reference(out, ref, DType.bf16)
                max_error.append(float((out.float() - ref.float()).abs().max()))
                assert torch.equal(out, mlp(x.clone()))

            def block(live=live, inputs=inputs):
                live.copy_(inputs)
                for i, mlp in enumerate(layers):
                    mlp(live[i])

            def route(inputs=inputs):
                for i, mlp in enumerate(layers):
                    FusedMoE.select_experts(
                        hidden_states=inputs[i],
                        router_logits=mlp.gate(inputs[i])[0],
                        top_k=2,
                        use_grouped_topk=False,
                        renormalize=True,
                        indices_type=torch.int32,
                    )

            def expert(routed=routed, inputs=inputs, b=b):
                for i, mlp in enumerate(layers):
                    m = mlp.experts.quant_method
                    w, ids = routed[i]
                    m.domain.engine.forward_routed(
                        m.slot,
                        inputs[i],
                        topk_ids=ids,
                        topk_weights=w,
                        valid_tokens=m.domain.counts[b],
                    )

            def copy(live=live, inputs=inputs):
                live.copy_(inputs)

            samples = dict(copy=replay(copy), route=replay(route), block=replay(block))
            if enabled:
                samples.update(expert=replay(expert))
            rows.append(dict(b=b, ids=[v[1].tolist() for v in routed], errors=max_error, **samples))
    return dict(methods=methods, rows=rows)


if __name__ == "__main__":
    load_general_plugins()
    arm = sys.argv[1]
    start = perf_counter()
    llm = LLM(
        model=str(Path("model").resolve()),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=64,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        gpu_memory_utilization=0.2,
        enforce_eager=True,
        seed=731,
        disable_log_stats=True,
        enable_prefix_caching=False,
    )
    try:
        record = dict(
            command="bash reports/m5.2/experiments/block/run.sh",
            commit=Path("commit").read_text().strip(),
            dirty=False,
            arm=arm,
            uuid=str(torch.cuda.get_device_properties(0).uuid),
            startup_s=perf_counter() - start,
        )
        with set_forward_context(None, llm.llm_engine.vllm_config):
            record.update(llm.apply_model(measure)[0])
        Path(f"block-{arm}.json").write_text(json.dumps(record) + "\n")
    finally:
        llm.llm_engine.engine_core.shutdown()
