"""Collect physical expert calls at one fixed prefix in an isolated diagnostic worker."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from vllm import LLM, SamplingParams
from vllm.model_executor.layers.fused_moe.layer import FusedMoE, UnquantizedFusedMoEMethod
from vllm.plugins import load_general_plugins


class Observer:
    """Keep the snapshots alive outside the graph pool, including the in-place input."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.active = None
        self.layers = {}

    def save(self, key: str, value: torch.Tensor) -> None:
        record = self.layers[self.active]
        if key not in record:
            if torch.cuda.is_current_stream_capturing():
                raise ValueError(f"missing warmup for {self.active} {key}")
            record[key] = value.new_empty((self.capacity, *value.shape[1:]))
        record[key][: len(value)].copy_(value)

    def route(self, *args, **kw):
        result = self.select(*args, **kw)
        if self.active is not None:
            self.save("weights", result[0])
            self.save("ids", result[1])
        return result

    def observe(self, stack: ExitStack, cls: type) -> None:
        self.select = FusedMoE.select_experts
        apply = cls.apply

        def call(method, layer, x, router_logits, *args, **kw):
            if self.active is not None:
                raise ValueError("overlapping diagnostic calls")
            self.active = layer.layer_name
            if self.active not in self.layers:
                self.layers[self.active] = dict(
                    counts=x.new_zeros(3, dtype=torch.int32), method=type(method).__name__
                )
            counts = self.layers[self.active]["counts"]
            counts[0].add_(1)
            counts[1].fill_(len(x))
            counts[2].fill_(int(torch.cuda.is_current_stream_capturing()))
            self.save("x", x)
            self.save("logits", router_logits)
            try:
                y = apply(method, layer, x, router_logits, *args, **kw)
                self.save("y", y)
                return y
            finally:
                self.active = None

        stack.enter_context(patch.object(FusedMoE, "select_experts", staticmethod(self.route)))
        stack.enter_context(patch.object(cls, "apply", call))

    @torch.inference_mode()
    def reset(self) -> None:
        for layer in self.layers.values():
            for value in layer.values():
                if isinstance(value, torch.Tensor):
                    value.zero_()

    def read(self, n: int, steps: int) -> dict:
        result = {}
        for name, layer in self.layers.items():
            count, rows, replay = layer["counts"].tolist()
            if count != steps or not n <= rows <= self.capacity:
                raise ValueError(f"{name} calls {count}, rows {rows}, expected {n}")
            result[name] = dict(
                method=layer["method"],
                rows=rows,
                replay=replay,
                count=count,
                **{key: layer[key][:n].cpu() for key in ("x", "logits", "weights", "ids", "y")},
            )
        return result


def hook(model) -> list:
    model.observed_vocab = []

    def save(module, args, out):
        model.observed_vocab.append(out.detach().clone())

    model.vocab_handle = model.logits_processor.register_forward_hook(save)
    return [layer.mlp.experts.layer_name for layer in model.model.layers]


def scores(model) -> torch.Tensor:
    model.vocab_handle.remove()
    return torch.stack(model.observed_vocab).cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("graph", "eager"), required=True)
    parser.add_argument("--decode", action="store_true")
    args = parser.parse_args()
    load_general_plugins()
    root = args.root
    control = json.loads((root / "prefix-0.json").read_bytes())
    forced = control["forced"]
    if forced[2]["prompt_token_ids"][-3:] != [125, 9, 0]:
        raise ValueError("disputed prefix absent")
    cls = UnquantizedFusedMoEMethod
    if os.environ["JQ_VLLM"] == "1":
        from jacquard_vllm.method import JacquardExperts

        cls = JacquardExperts
    with ExitStack() as stack:
        observer = Observer(64)
        observer.observe(stack, cls)
        llm = LLM(
            model=str(root / "model"),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=64,
            max_num_seqs=4,
            max_num_batched_tokens=observer.capacity,
            gpu_memory_utilization=0.2,
            enforce_eager=args.mode == "eager",
            seed=731,
            disable_log_stats=True,
        )
        stack.callback(llm.llm_engine.engine_core.shutdown)
        (names,) = llm.apply_model(hook)
        observer.reset()
        steps = 4 if args.decode else 1
        requests = (
            [{"prompt_token_ids": r["prompt_token_ids"][:-3]} for r in forced]
            if args.decode
            else forced
        )
        results = llm.generate(
            requests,
            SamplingParams(
                temperature=0, max_tokens=steps, ignore_eos=True, detokenize=False, logprobs=5
            ),
            use_tqdm=False,
        )
        (vocab,) = llm.apply_model(scores)
        n = len(forced) if args.decode else sum(len(r["prompt_token_ids"]) for r in forced)
        records = observer.read(n, steps)
        if args.decode and any(
            list(r.outputs[0].token_ids[:3]) != f["prompt_token_ids"][-3:]
            for r, f in zip(results, forced, strict=True)
        ):
            raise ValueError("decode did not reach common prefix")
        if len(vocab) != steps:
            raise ValueError("missing vocabulary projection")
        vocab = vocab[-1]
        if set(records) != set(names) or len(names) != 2 or vocab.shape[0] != len(forced):
            raise ValueError(f"incomplete observations {names} {list(records)} {vocab.shape}")
        record = dict(
            names=names,
            mode=args.mode,
            decode=args.decode,
            forced=forced,
            records=records,
            vocab=vocab,
            gpu=str(torch.cuda.get_device_properties(0).uuid),
            commit=(root / "commit").read_text().strip(),
            tokens=[list(r.outputs[0].token_ids) for r in results],
            top=[{k: v.logprob for k, v in r.outputs[0].logprobs[-1].items()} for r in results],
        )
        with args.out.open("xb") as f:
            torch.save(record, f)


if __name__ == "__main__":
    main()
