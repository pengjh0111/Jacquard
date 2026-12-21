"""Adapter for the unquantized vLLM 0.11.0 expert method."""

import logging
import os
from weakref import WeakValueDictionary

import jacquard as jq
import torch
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe.layer import FusedMoE, UnquantizedFusedMoEMethod

_log = logging.getLogger(__name__)
_domains = WeakValueDictionary()


class _Domain:
    def __init__(self, config, device, spec):
        self.spec = spec
        self.config = config
        self.layers = config.model_config.hf_text_config.num_hidden_layers
        artifact = jq.prepare(spec, device, read_only=os.getenv("JQ_READ_ONLY") == "1")
        self.engine = jq.Engine(artifact, device, self.layers)
        self.counts = torch.arange(spec.buckets[-1] + 1, device=device, dtype=torch.int32)
        self.bound = 0


class JacquardExperts(UnquantizedFusedMoEMethod):
    def __init__(self, moe):
        super().__init__(moe)
        cfg = self.cfg = get_current_vllm_config()
        model = cfg.model_config
        parallel = cfg.parallel_config
        for field, actual, required in [
            ("model_type", model.hf_text_config.model_type, "qwen3_moe"),
            ("dtype", model.dtype, torch.bfloat16),
            ("quantization", model.quantization, None),
            ("enable_sleep_mode", model.enable_sleep_mode, False),
            ("tensor_parallel_size", parallel.tensor_parallel_size, 1),
            ("pipeline_parallel_size", parallel.pipeline_parallel_size, 1),
            ("data_parallel_size", parallel.data_parallel_size, 1),
            ("enable_expert_parallel", parallel.enable_expert_parallel, False),
            ("enable_eplb", parallel.enable_eplb, False),
            ("enable_dbo", parallel.enable_dbo, False),
            ("has_bias", moe.has_bias, False),
            ("cpu_offload_gb", cfg.cache_config.cpu_offload_gb, 0),
        ]:
            if actual != required:
                raise ValueError(f"Jacquard requires {field}={required}, got {actual}")
        self.domain = None

    def process_weights_after_loading(self, layer: FusedMoE) -> None:
        if self.domain is not None:
            raise RuntimeError("Jacquard weight reload requires a new worker and graph capture")
        for field, required in [
            ("expert_map", None),
            ("shared_experts", None),
            ("activation", "silu"),
            ("custom_routing_function", None),
            ("scoring_func", "softmax"),
            ("routed_scaling_factor", 1.0),
            ("apply_router_weight_on_input", False),
            ("use_grouped_topk", False),
            ("e_score_correction_bias", None),
        ]:
            actual = getattr(layer, field)
            if actual != required:
                raise ValueError(f"Jacquard requires {field}={required}, got {actual}")
        if layer.zero_expert_num:
            raise ValueError("Jacquard does not support zero_expert_num")
        w13, w2 = layer.w13_weight, layer.w2_weight
        if not w13.is_cuda or w2.device != w13.device or not w2.is_contiguous():
            raise ValueError("Jacquard requires co-located CUDA weights and contiguous w2")
        capacity = self.cfg.scheduler_config.max_num_batched_tokens
        spec = jq.MoESpec(
            layer.hidden_size,
            layer.intermediate_size_per_partition,
            layer.global_num_experts,
            jq.Routing(jq.RoutingMode.external, layer.top_k),
            jq.DType.bf16,
            buckets=(capacity,),
        )
        key = (id(self.cfg), w13.device)
        domain = _domains.get(key)
        if domain is None:
            domain = _domains[key] = _Domain(self.cfg, w13.device.index, spec)
        if domain.spec != spec or domain.bound >= domain.layers:
            raise ValueError(f"Jacquard incompatible expert layer {layer.layer_name}")
        self.slot = domain.bound
        domain.engine.set_layer(self.slot, {"w13": w13, "w2": w2})
        # set_layer retains the packed data. Release the original gate/up
        # parameter before the next layer is packed. Down stays zero-copy.
        layer.register_parameter("w13_weight", None)
        self.domain = domain
        domain.bound += 1
        _log.info("Jacquard bound %s (%d/%d)", layer.layer_name, domain.bound, domain.layers)

    def apply(
        self,
        layer: FusedMoE,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        top_k: int,
        renormalize: bool,
        **kwargs,
    ) -> torch.Tensor:
        domain = self.domain
        if domain is None or domain.bound != domain.layers:
            raise RuntimeError("Jacquard requires every expert layer bound before execution")
        n = x.shape[0]
        if n > domain.spec.buckets[-1]:
            raise ValueError(f"Jacquard batch {n} exceeds max_num_batched_tokens")
        if not n:
            return torch.empty_like(x)
        weights, ids, _ = FusedMoE.select_experts(
            hidden_states=x,
            router_logits=router_logits,
            top_k=top_k,
            use_grouped_topk=False,
            renormalize=renormalize,
            indices_type=torch.int32,
        )
        return domain.engine.forward_routed(
            self.slot, x, topk_ids=ids, topk_weights=weights, valid_tokens=domain.counts[n]
        )


def install() -> None:
    UnquantizedFusedMoEMethod.register_oot(JacquardExperts)
