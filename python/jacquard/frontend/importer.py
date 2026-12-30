"""Lower a layer boundary and its traced scalar function to MLIR."""

from ..spec import DType, Encoding, MoESpec, ScalarExpr


def _region(expr: ScalarExpr) -> str:
    values = [f"%v{i}" for i in range(expr.arity)]
    block = ", ".join(f"{v}: f32" for v in values)
    lines = ["{", f"^bb0({block}):"]

    def emit(code: str) -> str:
        name = f"%v{len(lines)}"
        lines.append(f"    {name} = {code} : f32")
        return name

    for op, args in expr.instructions:
        a = values[args[0]]
        if op in ("silu", "sigmoid"):
            one = emit("arith.constant 1.0")
            neg = emit(f"arith.negf {a}")
            exp = emit(f"math.exp {neg}")
            den = emit(f"arith.addf {one}, {exp}")
            numerator = a if op == "silu" else one
            values.append(emit(f"arith.divf {numerator}, {den}"))
        elif op in ("mul", "add"):
            values.append(emit(f"arith.{op}f {a}, {values[args[1]]}"))
        else:
            raise ValueError(f"importer: unsupported scalar op {op}")
    return "\n".join([*lines, f"    dynamic_graph.yield {values[-1]}", "  }"])


def import_layer(spec: MoESpec) -> str:
    args = {}
    types = {}
    lines = []

    def matrix(
        domain: str, width: int, enc: Encoding | None = None, cols: int | None = None
    ) -> str:
        kind = "rows" if cols is None else "weight"
        shape = str(width) if cols is None else f"{width}x{cols}"
        ty = "f32" if enc is None else ("bf16" if enc.dtype == DType.bf16 else "f8E4M3FN")
        scale = ""
        if enc and enc.scale:
            r, c = enc.scale
            scale = f", scale = [{r}, {min(c, cols or width)}]"
        return f"!dynamic_graph.{kind}<{domain}, {shape}x{ty}{scale}>"

    def arg(name: str, ty: str) -> str:
        args[name] = types[name] = ty
        return name

    def emit(name: str, code: str, inputs: list[str], ty: str) -> str:
        ins = ", ".join(types[v] for v in inputs)
        lines.append(f"  %{name} = dynamic_graph.{code} : ({ins}) -> {ty}")
        types[name] = ty
        return name

    def encode(x: str, domain: str, width: int) -> str:
        ty = matrix(domain, width, spec.act)
        return x if ty == types[x] else emit(x + "q", f"encode %{x}", [x], ty)

    h = spec.hidden
    x = arg("x", matrix("token", h, Encoding(DType.bf16)))
    arg("ids", f"tensor<?x{spec.top_k}xi32>")
    arg("tw", f"tensor<?x{spec.top_k}xf32>")
    q = encode(x, "token", h)
    routed = emit("r", f"exchange %{q} by %ids", [q, "ids"], matrix("routed", h, spec.act))

    def projections(src: str, mid: int, shared: bool) -> str:
        p, domain, kind = ("s", "token", "shared") if shared else ("", "routed", "expert")
        split = spec.activation.arity
        w13 = arg(p + "w13", matrix(kind, split * mid, spec.weight, h))
        w2 = arg(p + "w2", matrix(kind, h, spec.weight, mid))
        a = emit(p + "a", f"contract %{src}, %{w13}", [src, w13], matrix(domain, split * mid))
        b = emit(
            p + "h", f"map %{a} split {split} " + _region(spec.activation), [a], matrix(domain, mid)
        )
        b = encode(b, domain, mid)
        raw = emit(p + "o", f"contract %{b}, %{w2}", [b, w2], matrix(domain, h))
        return emit(p + "ret", f"encode %{raw}", [raw], matrix(domain, h, Encoding(DType.bf16)))

    out = projections(routed, spec.intermediate, False)
    inputs = [out, "ids", "tw"]
    code = f"reduce %{out} by %ids weights %tw"
    if spec.shared_intermediate:
        shared = projections(q, spec.shared_intermediate, True)
        inputs.append(shared)
        code += f" shared %{shared}"
    emit("y", code, inputs, types[x])
    params = ", ".join(f"%{k}: {v}" for k, v in args.items())
    placement = [list(hosts) for hosts in spec.placement]
    attrs = f"jq.ranks = {spec.ranks} : i64, jq.placement = {placement},"
    attrs += f" jq.max_tokens = {spec.max_tokens} : i64"
    attrs += ", jq.names = [" + ", ".join(f'"{key}"' for key in args) + "]"
    return "\n".join(
        [
            f"func.func @layer({params}) -> {types[x]} attributes {{{attrs}}} {{",
            *lines,
            f"  return %y : {types[x]}",
            "}",
            "",
        ]
    )
