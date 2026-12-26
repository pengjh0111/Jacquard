"""Import the captured operators into textual dynamic_graph IR."""

import itertools
import json
import operator
from collections.abc import Sequence

import torch
from torch.export import ExportedProgram
from torch.export.graph_signature import InputKind
from torch.fx import Node

from ..reference import TORCH_DTYPES


class FrontendError(ValueError):
    """An exported graph does not match the supported MoE operators."""


_INPUTS = {"x": "x", "topk_ids": "ids", "topk_weights": "tw"}
_TYPES = {value: key.value for key, value in TORCH_DTYPES.items()}
_TYPES[torch.int32] = "i32"
_RESULT_NAMES = ("out", "topk_ids", "topk_weights")


def _type(value: torch.Tensor, weight: bool = False) -> str:
    if value.dtype not in _TYPES:
        raise FrontendError(f"dynamic_graph importer unsupported tensor dtype {value.dtype}")
    if weight:
        shape = "x".join(str(i) for i in value.shape)
        return f"!dynamic_graph.weight<{shape}x{_TYPES[value.dtype]}>"
    if value.ndim != 2:
        raise FrontendError(f"dynamic_graph importer expected rank-2 tensor, got {value.shape}")
    return f"tensor<?x{value.shape[1]}x{_TYPES[value.dtype]}>"


def to_graph_ir(ep: ExportedProgram, buckets: Sequence[int]) -> str:
    """Translate a single exported Jacquard MoE block into import-form IR."""
    signature = {item.arg.name: item for item in ep.graph_signature.input_specs}
    values = {}
    parameters = {}
    inputs = {}
    result_lines = []
    lines = []
    name_seq = itertools.count()

    def value(node):
        try:
            result = values[node]
        except KeyError as exc:
            raise FrontendError(f"dynamic_graph importer unsupported operand {node}") from exc
        if not isinstance(result[0], str):
            raise FrontendError(f"dynamic_graph importer expected a tensor operand, got {node}")
        return result

    router = torch.ops.jq.router_topk.default
    experts = torch.ops.jq.moe_experts.default
    for node in ep.graph.nodes:
        if node.op == "placeholder":
            item = signature[node.name]
            tensor = node.meta.get("val")
            if not isinstance(tensor, torch.Tensor):
                raise FrontendError(f"dynamic_graph importer unsupported placeholder {node.target}")
            if item.kind == InputKind.PARAMETER:
                fqn = item.target
                name = fqn.removeprefix("jq_")
                if name not in {"w_router", "w13", "w2", "ws13", "ws2"}:
                    name = f"weight{next(name_seq)}"
                attr = f"jq.param = {json.dumps(fqn)}"
                ty = _type(tensor, weight=True)
            elif item.kind == InputKind.USER_INPUT and node.name in _INPUTS:
                name = _INPUTS[node.name]
                attr = f'jq.input = "{node.name}"'
                ty = _type(tensor)
            else:
                raise FrontendError(f"dynamic_graph importer unsupported input {node.target}")
            values[node] = (f"%{name}", ty)
            parameters[node] = f"%{name}: {ty} {{{attr}}}"
        elif node.op == "call_function" and node.target is router:
            x, w, top_k, score, renorm, logits = node.args
            inputs.update(x=x, w_router=w)
            x_name, x_type = value(x)
            w_name, w_type = value(w)
            ids_type, weights_type = (_type(t) for t in node.meta["val"])
            lines += [
                f"    %ids, %tw = dynamic_graph.router_topk {x_name}, {w_name}",
                f"        {{top_k = {top_k} : i64, score = #dynamic_graph.score<{score}>, "
                f"renorm = {str(renorm).lower()}, logits_type = {logits}}}",
                f"        : ({x_type}, {w_type})",
                f"        -> ({ids_type}, {weights_type})",
            ]
            values[node] = (("%ids", ids_type), ("%tw", weights_type))
        elif node.op == "call_function" and node.target is operator.getitem:
            source, index = node.args
            if not isinstance(source, Node) or source.target is not router or index not in (0, 1):
                raise FrontendError(f"dynamic_graph importer unsupported target {node.target}")
            values[node] = values[source][index]
        elif node.op == "call_function" and node.target is experts:
            x, ids, weights, w13, w2, ws13, ws2, act = node.args
            inputs.update(x=x, ids=ids, tw=weights, w13=w13, w2=w2, ws13=ws13, ws2=ws2)
            names, types = map(
                list, zip(*(value(arg) for arg in (x, ids, weights, w13, w2)), strict=True)
            )
            shared = ""
            if (ws13 is None) != (ws2 is None):
                raise FrontendError("dynamic_graph importer expected both shared expert weights")
            if ws13 is not None:
                extras, extra_types = zip(value(ws13), value(ws2), strict=True)
                shared = f" shared({', '.join(extras)})"
                types.extend(extra_types)
            ty = _type(node.meta["val"])
            arg_types = ", ".join(types[:3]) + ",\n           " + ", ".join(types[3:])
            lines += [
                f"    %y = dynamic_graph.moe_experts {', '.join(names)}{shared} "
                f"{{activation = #dynamic_graph.act<{act}>}}",
                f"        : ({arg_types})",
                f"        -> {ty}",
            ]
            values[node] = ("%y", ty)
        elif node.op == "output":
            outputs = [value(n) for n in node.args[0]]
            result_lines = [
                f'{ty} {{jq.output = "{name}"}}'
                for (_, ty), name in zip(outputs, _RESULT_NAMES[: len(outputs)], strict=True)
            ]
            names, types = zip(*outputs, strict=True)
            lines.append(f"    return {', '.join(names)} : {', '.join(types)}")
        else:
            raise FrontendError(f"dynamic_graph importer unsupported target {node.target}")
    arg_order = ("x", "w_router", "w13", "w2", "ws13", "ws2")
    if "w_router" not in inputs:
        arg_order = ("x", "ids", "tw", "w13", "w2", "ws13", "ws2")
    arg_nodes = [inputs.get(key) for key in arg_order if inputs.get(key) is not None]
    if set(arg_nodes) != set(parameters):
        raise FrontendError("dynamic_graph importer unsupported layer inputs")
    args_text = ",\n                   ".join(parameters[node] for node in arg_nodes)
    outputs_text = ",\n          ".join(result_lines)
    bucket_text = ", ".join(str(i) for i in buckets)
    lines = [
        f"module attributes {{jq.buckets = array<i64: {bucket_text}>}} {{",
        f"  func.func @layer({args_text})",
        f"      -> ({outputs_text}) {{",
        *lines,
        "  }",
        "}",
    ]
    return "\n".join(lines) + "\n"
