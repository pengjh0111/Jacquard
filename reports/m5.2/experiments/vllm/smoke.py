"""Generate a local random checkpoint and exercise the real vLLM loader."""

import json
import os
import sys
from pathlib import Path

import torch


def main() -> None:
    path = Path(sys.argv[1])

    if sys.argv[2] == "create":
        from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

        torch.manual_seed(381)
        cfg = Qwen3MoeConfig(
            vocab_size=256,
            hidden_size=2048,
            intermediate_size=768,
            moe_intermediate_size=768,
            num_hidden_layers=2,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=128,
            num_experts=8,
            num_experts_per_tok=2,
            norm_topk_prob=True,
            max_position_embeddings=128,
            bos_token_id=1,
            eos_token_id=2,
            tie_word_embeddings=False,
        )
        torch.set_default_dtype(torch.bfloat16)
        model = Qwen3MoeForCausalLM(cfg)
        model.save_pretrained(path)
        sys.exit(0)

    from vllm import LLM, SamplingParams
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    load_general_plugins()
    llm = LLM(
        model=str(path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=64,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        gpu_memory_utilization=0.2,
        enforce_eager=sys.argv[2] == "eager",
        seed=731,
        disable_log_stats=True,
    )
    params = SamplingParams(temperature=0, max_tokens=6, ignore_eos=True, detokenize=False)
    for n in (1, 3, 2, 1):
        requests = [{"prompt_token_ids": list(range(4, 12 + i))} for i in range(n)]
        torch.cuda.nvtx.range_push(f"batch-{n}")
        results = llm.generate(requests, params, use_tqdm=False)
        torch.cuda.nvtx.range_pop()
        assert all(len(r.outputs[0].token_ids) == 6 for r in results)
        print(
            "GENERATED",
            json.dumps(
                dict(
                    plugin=os.environ.get("JQ_VLLM"),
                    batch=n,
                    tokens=[list(r.outputs[0].token_ids) for r in results],
                )
            ),
            flush=True,
        )
    llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
