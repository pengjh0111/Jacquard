"""Bind the installed backend once per layer. Convert gate/up order outside timing."""

import json
from functools import cache
from pathlib import Path

import torch
from torch.nn import functional as F


@cache
def triton_ops(framework):
    if framework == "vllm":
        from vllm.model_executor.layers.fused_moe import override_config
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            fused_experts,
            fused_topk,
            get_config_file_name,
            get_moe_configs,
        )

        def experts(x, ids, weights, w13, w2):
            return fused_experts(x, w13, w2, weights, ids)
    else:
        from sglang.srt.layers.moe.fused_moe_triton import override_config
        from sglang.srt.layers.moe.fused_moe_triton.fused_moe import fused_experts
        from sglang.srt.layers.moe.fused_moe_triton.fused_moe_triton_config import (
            get_config_file_name,
            get_moe_configs,
        )
        from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
        from sglang.srt.layers.moe.topk import StandardTopKOutput, fused_topk
        from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

        # Read the server defaults without launching a model or tokenizer.
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", load_format="dummy"))

        def experts(x, ids, weights, w13, w2):
            cfg = MoeRunnerConfig(
                num_experts=len(w13), num_local_experts=len(w13), top_k=ids.size(1), inplace=False
            )
            return fused_experts(x, w13, w2, StandardTopKOutput(weights, ids, None), cfg)

    return experts, fused_topk, override_config, get_moe_configs, get_config_file_name


def config_for(framework, w2, b):
    _, _, _, get_configs, filename = triton_ops(framework)
    e, _, n = w2.shape
    path = Path(__file__).resolve().parents[1] / "configs" / framework / filename(e, n, None)
    if path.exists():
        grid = json.loads(path.read_text())
        if str(b) in grid:
            return "tuned", grid[str(b)]
    bundled = get_configs(e, n, None)
    if bundled:
        return "bundled", bundled[min(bundled, key=lambda m: abs(m - b))]
    return "untuned", None


def prepare(method, x, ids, weights, state, routing, meta):
    w13, w2 = state["jq_w13"], state["jq_w2"]
    full = ids is None
    k, renorm = routing["top_k"], routing["renorm"]
    shared = state.get("jq_ws13")
    if shared is not None:
        meta["shared"] = "sequential torch MLP"

    def logits():
        return F.linear(x, state["jq_w_router"])

    def route(scores):
        probs = scores.float().softmax(-1)
        p, i = probs.topk(k)
        if renorm:
            p = p / p.sum(1, keepdim=True)
        return i.int(), p

    if method.endswith("-triton"):
        name = method.split("-")[0]
        op, select, override, *_ = triton_ops(name)
        meta["source"], config = config_for(name, w2, len(x))
        meta["config"] = config

        def route(scores):
            p, i, *_ = select(x, scores, k, renorm)
            return i, p

        def experts(x, i, p, w13, w2):
            with override(config):
                return op(x, i, p, w13, w2)
    elif method == "sglang-triton-kernels":
        from sglang.srt.layers.moe.fused_moe_triton.triton_kernels_moe import (
            triton_kernel_fused_experts,
        )
        from triton_kernels.routing import routing_from_bitmatrix
        from triton_kernels.topk import topk

        w13, w2 = w13.transpose(1, 2).contiguous(), w2.transpose(1, 2).contiguous()

        def experts(x, i, p, w13, w2):
            # Generate the routing bitmap for the supplied int32 ids. Use the
            # original gate probabilities to preserve the external inputs.
            scratch = torch.zeros((len(x), len(w2)), device=x.device)
            _, indices, bits = topk(scratch, k, apply_softmax=False, y_indx=i.int())
            args = routing_from_bitmatrix(bits, p, indices, len(w2), k)
            return triton_kernel_fused_experts(x, w13, w2, *args)
    elif method == "torch-eager":
        from .torch_eager import experts
    elif method == "torch-grouped":
        from .torch_grouped import experts
    elif method == "deepgemm":
        from .deepgemm import experts

        meta["api"] = "m_grouped_bf16_gemm_nt_masked"
    elif method == "flashinfer":
        from flashinfer.fused_moe import cutlass_fused_moe

        w13 = torch.cat(w13.chunk(2, 1)[::-1], 1)
        meta["autotune"] = False

        def experts(x, i, p, w13, w2):
            return cutlass_fused_moe(x, i, p, w13, w2, x.dtype, [])[0]
    elif method.startswith("trtllm-"):
        from tensorrt_llm._torch.modules.fused_moe import (
            CutlassFusedMoE,
            DefaultMoeRoutingMethod,
            RenormalizeMoeRoutingMethod,
            StaticMoeRoutingMethod,
            VanillaMoE,
        )

        native = (
            (RenormalizeMoeRoutingMethod if renorm else DefaultMoeRoutingMethod)
            if full
            else StaticMoeRoutingMethod
        )

        class ObservedRouter(native):
            # Preserve the actual native choice from this invocation. The
            # same tensors feed the installed layer and the diagnostic graph.
            def apply(self, router_logits):
                self.selected = super().apply(router_logits)
                return self.selected

        router = ObservedRouter(k) if full else ObservedRouter(ids, weights)
        cls = VanillaMoE if method == "trtllm-vanilla" else CutlassFusedMoE
        layer = cls(
            routing_method=router,
            num_experts=len(w2),
            hidden_size=x.shape[1],
            intermediate_size=w2.shape[2],
            dtype=x.dtype,
        ).cuda()
        if method == "trtllm-vanilla":
            for idx in range(len(w13)):
                mlp = layer[idx]
                mlp.gate_up_proj.weight.copy_(w13[idx])
                mlp.down_proj.weight.copy_(w2[idx])
        else:
            layer.w3_w1_weight.copy_(torch.cat(w13.chunk(2, 1)[::-1], 1))
            layer.w2_weight.copy_(w2)

    else:
        raise ValueError(method)

    def call(scores=None):
        if method.startswith("trtllm-"):
            y = layer(x, logits() if full else weights)
            i, p = router.selected
            del router.selected
        else:
            i, p = route(logits() if scores is None else scores) if full else (ids, weights)
            y = experts(x, i, p, w13, w2)
        if shared is not None:
            g, u = F.linear(x, shared).chunk(2, -1)
            y = y + F.linear(F.silu(g) * u, state["jq_ws2"])
        return y, i, p

    if method == "torch-grouped":
        meta["autotune"] = True
        compiled = torch.compile(call, mode="max-autotune-no-cudagraphs", fullgraph=True)
        if full:
            # Keep the router inside the measured graph. Passing a tensor across
            # the Inductor boundary preserves the declared logit rounding before
            # the FP32 softmax even when Inductor would fuse both operations.
            meta["router_output"] = str(x.dtype)

            def grouped():
                return compiled(logits())

            return grouped, grouped
        return compiled, compiled

    return call, call
