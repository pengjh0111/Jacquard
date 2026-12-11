#ifndef JQ_DIALECT_GRAPH_TD
#define JQ_DIALECT_GRAPH_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def JqGraph_Dialect : Dialect {
  let name = "jq_graph";
  let cppNamespace = "::jq::graph";
  let summary = "Semantics of a mixture-of-experts layer";
  let useDefaultAttributePrinterParser = 1;
  let useDefaultTypePrinterParser = 1;
}

class JqGraph_Enum<string name, string summary, list<I32EnumAttrCase> cases>
  : I32EnumAttr<name, summary, cases> {
  let cppNamespace = "::jq::graph";
  let genSpecializedAttr = 0;
}

def JqGraph_Mode : JqGraph_Enum<"Mode", "routing mode", [
  I32EnumAttrCase<"internal", 0>, I32EnumAttrCase<"external", 1>]>;
def JqGraph_Score : JqGraph_Enum<"Score", "routing score", [I32EnumAttrCase<"softmax", 0>]>;
def JqGraph_Activation : JqGraph_Enum<"Activation", "expert activation", [I32EnumAttrCase<"silu_mul", 0>]>;
def JqGraph_LayoutKind : JqGraph_Enum<"LayoutKind", "packed weight layout", [
  I32EnumAttrCase<"row_major", 0>, I32EnumAttrCase<"gate_up_interleave", 1>]>;

class JqGraph_EnumAttr<EnumInfo info, string mnemonic> : EnumAttr<JqGraph_Dialect, info, mnemonic> {
  let assemblyFormat = "`<` $value `>`";
}

def JqGraph_ModeAttr : JqGraph_EnumAttr<JqGraph_Mode, "mode">;
def JqGraph_ScoreAttr : JqGraph_EnumAttr<JqGraph_Score, "score">;
def JqGraph_ActivationAttr : JqGraph_EnumAttr<JqGraph_Activation, "act">;

def JqGraph_LayoutAttr : AttrDef<JqGraph_Dialect, "Layout"> {
  let mnemonic = "layout";
  let parameters = (ins EnumParameter<JqGraph_LayoutKind>:$kind, OptionalParameter<"std::optional<int64_t>">:$group);
  let assemblyFormat = "`<` $kind (`,` $group^)? `>`";
  let genVerifyDecl = 1;
}

def JqGraph_RoutingAttr : AttrDef<JqGraph_Dialect, "Routing"> {
  let mnemonic = "routing";
  let parameters = (ins EnumParameter<JqGraph_Mode>:$mode, "int64_t":$topK,
    OptionalParameter<"std::optional<::jq::graph::Score>">:$score, OptionalParameter<"std::optional<bool>">:$renorm,
    OptionalParameter<"::mlir::Type">:$logits);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

def JqGraph_Weight : TypeDef<JqGraph_Dialect, "Weight"> {
  let mnemonic = "weight";
  let parameters = (ins ArrayRefParameter<"int64_t">:$shape, "::mlir::Type":$elementType,
                        OptionalParameter<"::jq::graph::LayoutAttr">:$layout);
  let assemblyFormat = "`<` custom<WeightShape>($shape, $elementType) (`,` qualified($layout)^)? `>`";
  let genVerifyDecl = 1;
}

class JqGraph_Op<string mnemonic, list<Trait> traits = []>
  : Op<JqGraph_Dialect, mnemonic, !listconcat([Pure], traits)> {
  let hasVerifier = 1;
}

def JqGraph_RouterTopk : JqGraph_Op<"router_topk"> {
  let arguments = (ins AnyRankedTensor:$x, JqGraph_Weight:$router,
                       I64Attr:$top_k, JqGraph_ScoreAttr:$score, BoolAttr:$renorm, TypeAttr:$logits_type);
  let results = (outs AnyRankedTensor:$ids, AnyRankedTensor:$weights);
  let assemblyFormat = "$x `,` $router attr-dict `:` functional-type(operands, results)";
}

def JqGraph_MoeExperts : JqGraph_Op<"moe_experts", [AttrSizedOperandSegments]> {
  let arguments = (ins AnyRankedTensor:$x, AnyRankedTensor:$ids, AnyRankedTensor:$weights,
    JqGraph_Weight:$w13, JqGraph_Weight:$w2, Optional<JqGraph_Weight>:$ws13,
    Optional<JqGraph_Weight>:$ws2, JqGraph_ActivationAttr:$activation);
  let results = (outs AnyRankedTensor:$out);
  let assemblyFormat = [{
    $x `,` $ids `,` $weights `,` $w13 `,` $w2 (`shared` `(` $ws13^ `,` $ws2 `)`)?
    attr-dict `:` functional-type(operands, results)
  }];
}

def JqGraph_MoeLayer : JqGraph_Op<"moe_layer", [AttrSizedOperandSegments]> {
  let arguments = (ins AnyRankedTensor:$x, Optional<JqGraph_Weight>:$router,
    Optional<AnyRankedTensor>:$ids, Optional<AnyRankedTensor>:$weights,
    JqGraph_Weight:$w13, JqGraph_Weight:$w2, Optional<JqGraph_Weight>:$ws13,
    Optional<JqGraph_Weight>:$ws2, JqGraph_RoutingAttr:$routing, JqGraph_ActivationAttr:$activation);
  let results = (outs Variadic<AnyRankedTensor>:$outputs);
  let assemblyFormat = [{
    $x (`router` `(` $router^ `)`)? (`routed` `(` $ids^ `,` $weights `)`)?
    `experts` `(` $w13 `,` $w2 `)` (`shared` `(` $ws13^ `,` $ws2 `)`)?
    attr-dict `:` functional-type(operands, results)
  }];
}

#endif
