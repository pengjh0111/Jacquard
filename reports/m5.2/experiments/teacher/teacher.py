"""Teacher force the same prefixes through both installed vLLM paths in fresh processes."""

import json
import os
from pathlib import Path
from time import monotonic

import torch
from vllm import LLM, SamplingParams
from vllm.plugins import load_general_plugins


def instrument(model):
    def record(name):
        def capture(module, args, y):
            model.observed[name] = (y[0] if isinstance(y, tuple) else y).detach().clone()

        return capture

    model.observed = {}
    for i, layer in enumerate(model.model.layers):
        layer.mlp.register_forward_hook(record(f"mlp{i}"))
    model.model.norm.register_forward_hook(record("hidden"))
    return [type(layer.mlp.experts.quant_method).__name__ for layer in model.model.layers]


@torch.inference_mode()
def collect(model):
    model.observed["logits"] = model.compute_logits(model.observed["hidden"])
    return {k: v.cpu() for k, v in model.observed.items()}


def main():
    load_general_plugins()
    enabled = os.environ["JQ_VLLM"] == "1"
    start = monotonic()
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
        torch.cuda.synchronize()
        methods = llm.apply_model(instrument)[0]
        record = dict(
            commit=Path("commit").read_text().strip(),
            dirty=False,
            command="bash reports/m5.2/experiments/teacher/run.sh",
            uuid=str(torch.cuda.get_device_properties(0).uuid),
            enabled=enabled,
            methods=methods,
            startup_s=monotonic() - start,
            allocated=torch.cuda.memory_allocated(),
            peak=torch.cuda.max_memory_allocated(),
            free=torch.cuda.mem_get_info()[0],
            rows=[],
        )
        assert len(methods) == 2 and all((m == "JacquardExperts") == enabled for m in methods)
        params = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, detokenize=False)
        prefix = list(range(4, 14)) + [125, 9, 0, 238, 125]
        for length in (1, 3, 10, 11, 12, 13, 14, 15):
            ids = prefix[:length]
            out = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
            observed = llm.apply_model(collect)[0]
            assert set(observed) == {"mlp0", "mlp1", "hidden", "logits"}
            assert observed["logits"].shape == (length, 256)
            row = dict(ids=ids, next=out[0].outputs[0].token_ids[0])
            scratch = Path(f"teacher-{length}.pt")
            if enabled:
                ref = torch.load(scratch, weights_only=True)
                for key, actual in observed.items():
                    gap = (actual.float() - ref[key].float()).abs()
                    row[key] = dict(
                        max_abs=float(gap.max()),
                        mae=float(gap.mean()),
                        max_ref=float(ref[key].float().abs().max()),
                        mismatch=int((gap != 0).sum()),
                        elements=gap.numel(),
                    )
                logits = observed["logits"]
                row["changed"] = int((logits.argmax(-1) != ref["logits"].argmax(-1)).sum())
                row["native_top2"] = ref["logits"][-1].float().topk(2).values.tolist()
                row["jq_top2"] = logits[-1].float().topk(2).values.tolist()
            else:
                torch.save(observed, scratch)
            record["rows"].append(row)
        if enabled:
            reference = json.loads(Path("native.json").read_text())
            assert all(record[k] == reference[k] for k in ("commit", "uuid"))
            record["native"] = reference
        Path("teacher.json" if enabled else "native.json").write_text(
            json.dumps(record, indent=2) + "\n"
        )
    finally:
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
