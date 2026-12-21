"""Registration experiment for the pinned SGLang dispatch interface."""


def register():
    from sglang.srt.arg_groups.choices import add_moe_runner_backend_choices
    from sglang.srt.layers.moe.moe_runner.base import DispatchMoeRunnerCore
    from sglang.srt.layers.moe.moe_runner.runner import MoeRunner, register_moe_runner_core
    from sglang.srt.layers.moe.utils import get_moe_runner_backend, resolve_moe_runner_backend
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    class Core(DispatchMoeRunnerCore):
        @property
        def runner_backend(self):
            return resolve_moe_runner_backend("jacquard")

        def run_from_dispatch(self, dispatch_output, quant_info, runner_config, hooks=None):
            from sglang.srt.layers.moe.token_dispatcher.standard import (
                StandardCombineInput,
                StandardDispatchOutput,
                StandardTopKOutput,
            )

            c = runner_config
            if (
                not isinstance(dispatch_output, StandardDispatchOutput)
                or dispatch_output.hidden_states_scale is not None
                or dispatch_output.hidden_states_pre_quant is not None
                or not isinstance(dispatch_output.topk_output, StandardTopKOutput)
                or c.no_combine
                or c.apply_router_weight_on_input
                or c.num_fused_shared_experts
                or not c.is_gated
                or c.activation != "silu"
                or c.routed_scaling_factor not in (None, 1)
                or hooks
                or c.moe_tp_size != 1
                or c.moe_ep_size != 1
            ):
                raise ValueError("Jacquard probe requires standard local unquantized dispatch")
            x = dispatch_output.hidden_states
            top = dispatch_output.topk_output
            layer = c.layer
            if (
                quant_info.w2_weight is not layer.w2_weight
                or quant_info.w13_weight is not layer.w13_weight
            ):
                raise ValueError("Jacquard probe expects the bound logical weights")
            y = layer.engine.forward_routed(
                0, x, topk_ids=top.topk_ids, topk_weights=top.topk_weights, valid_tokens=layer.valid
            )
            return StandardCombineInput(y)

    def create(original, method, layer, moe_runner_config):
        backend = get_moe_runner_backend()
        if backend.value != "jacquard":
            return original(method, layer, moe_runner_config)
        method.moe_runner_config = moe_runner_config
        method._aiter_runner = None
        method.runner = MoeRunner(backend, moe_runner_config)
        if not isinstance(method.runner.runner_core, Core) or method.runner.fused_func is not None:
            raise RuntimeError("Jacquard runner not selected")

    add_moe_runner_backend_choices(["jacquard"])
    register_moe_runner_core("jacquard", Core)
    HookRegistry.register(
        "sglang.srt.layers.quantization.unquant.UnquantizedFusedMoEMethod.create_moe_runner",
        create,
        HookType.AROUND,
    )
