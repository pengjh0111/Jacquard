"""Check the installed worker against original logical checkpoint weights."""

import json
import sys
from pathlib import Path

import torch
from jacquard import DType, reference
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tests"))
from checks import assert_close_to_reference  # noqa: E402


@torch.inference_mode()
def verify(model):
    from jacquard_vllm.method import JacquardExperts
    from vllm.model_executor.layers.fused_moe.layer import FusedMoE

    torch.manual_seed(281)
    results = []
    with safe_open("model/model.safetensors", framework="pt", device=0) as weights:
        for i, layer in enumerate(model.model.layers):
            method = layer.mlp.experts.quant_method
            assert isinstance(method, JacquardExperts) and method.domain.bound == 2
            assert layer.mlp.experts.w13_weight is None

            def read(name, i=i):
                return torch.stack(
                    [
                        weights.get_tensor(f"model.layers.{i}.mlp.experts.{e}.{name}_proj.weight")
                        for e in range(8)
                    ]
                )

            up = torch.cat((read("gate"), read("up")), dim=1)
            down = read("down")
            for b in (1, 3, 17, 64):
                x = torch.randn((b, 2048), dtype=torch.bfloat16, device="cuda")
                logits = layer.mlp.gate(x)[0]
                w, ids, _ = FusedMoE.select_experts(
                    hidden_states=x,
                    router_logits=logits,
                    top_k=2,
                    use_grouped_topk=False,
                    renormalize=True,
                    indices_type=torch.int32,
                )
                ref = reference.moe_experts(x, ids, w, up, down)
                actual = method.apply(layer.mlp.experts, x, logits, 2, True)
                assert_close_to_reference(actual, ref, DType.bf16)
                assert torch.equal(actual, method.apply(layer.mlp.experts, x, logits, 2, True))
                results.append(
                    dict(
                        layer=i,
                        b=b,
                        max_abs=(actual.float() - ref.float()).abs().max().item(),
                        ref_max=ref.float().abs().max().item(),
                    )
                )
    return results


if __name__ == "__main__":
    from vllm import LLM
    from vllm.plugins import load_general_plugins

    load_general_plugins()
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
    )
    try:
        checks = llm.apply_model(verify)
        info = json.loads(Path("vllm.json").read_text())
        info["oracle"] = checks
        Path("vllm.json").write_text(json.dumps(info, indent=2) + "\n")
    finally:
        llm.llm_engine.engine_core.shutdown()
