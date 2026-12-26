#ifndef JQ_DIALECT_GRAPH_TD
#define JQ_DIALECT_GRAPH_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def DynamicGraph_Dialect : Dialect {
  let name = "dynamic_graph";
  let cppNamespace = "::heddle::dynamic_graph";
  let summary = "Semantics of a mixture-of-experts layer";
  let useDefaultAttributePrinterParser = 1;
  let useDefaultTypePrinterParser = 1;
}

class DynamicGraph_Enum<string name, string summary, list<I32EnumAttrCase> cases>
  : I32EnumAttr<name, summary, cases> {
  let cppNamespace = "::heddle::dynamic_graph";
  let genSpecializedAttr = 0;
}

def DynamicGraph_Mode : DynamicGraph_Enum<"Mode", "routing mode", [
  I32EnumAttrCase<"internal", 0>, I32EnumAttrCase<"external", 1>]>;
def DynamicGraph_Score : DynamicGraph_Enum<"Score", "routing score", [I32EnumAttrCase<"softmax", 0>]>;
def DynamicGraph_Activation : DynamicGraph_Enum<"Activation", "expert activation", [I32EnumAttrCase<"silu_mul", 0>]>;
def DynamicGraph_LayoutKind : DynamicGraph_Enum<"LayoutKind", "packed weight layout", [
  I32EnumAttrCase<"row_major", 0>, I32EnumAttrCase<"gate_up_interleave", 1>]>;

class DynamicGraph_EnumAttr<EnumInfo info, string mnemonic> : EnumAttr<DynamicGraph_Dialect, info, mnemonic> {
  let assemblyFormat = "`<` $value `>`";
}

def DynamicGraph_ModeAttr : DynamicGraph_EnumAttr<DynamicGraph_Mode, "mode">;
def DynamicGraph_ScoreAttr : DynamicGraph_EnumAttr<DynamicGraph_Score, "score">;
def DynamicGraph_ActivationAttr : DynamicGraph_EnumAttr<DynamicGraph_Activation, "act">;

def DynamicGraph_LayoutAttr : AttrDef<DynamicGraph_Dialect, "Layout"> {
  let mnemonic = "layout";
  let parameters = (ins EnumParameter<DynamicGraph_LayoutKind>:$kind, OptionalParameter<"std::optional<int64_t>">:$group);
  let assemblyFormat = "`<` $kind (`,` $group^)? `>`";
  let genVerifyDecl = 1;
}

def DynamicGraph_RoutingAttr : AttrDef<DynamicGraph_Dialect, "Routing"> {
  let mnemonic = "routing";
  let parameters = (ins EnumParameter<DynamicGraph_Mode>:$mode, "int64_t":$topK,
    OptionalParameter<"std::optional<::heddle::dynamic_graph::Score>">:$score, OptionalParameter<"std::optional<bool>">:$renorm,
    OptionalParameter<"::mlir::Type">:$logits);
  // External records preserve slot identity even for equal group keys.
  let extraClassDeclaration = [{
    int64_t maxOccurrencesPerToken() const {
      return getMode() == Mode::internal ? 1 : getTopK();
    }
  }];
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

def DynamicGraph_Weight : TypeDef<DynamicGraph_Dialect, "Weight"> {
  let mnemonic = "weight";
  let parameters = (ins ArrayRefParameter<"int64_t">:$shape, "::mlir::Type":$elementType,
                        OptionalParameter<"::heddle::dynamic_graph::LayoutAttr">:$layout);
  let assemblyFormat = "`<` custom<WeightShape>($shape, $elementType) (`,` qualified($layout)^)? `>`";
  let genVerifyDecl = 1;
}

class DynamicGraph_Op<string mnemonic, list<Trait> traits = []>
  : Op<DynamicGraph_Dialect, mnemonic, !listconcat([Pure], traits)> {
  let hasVerifier = 1;
}

def DynamicGraph_RouterTopk : DynamicGraph_Op<"router_topk"> {
  let arguments = (ins AnyRankedTensor:$x, DynamicGraph_Weight:$router,
                       I64Attr:$top_k, DynamicGraph_ScoreAttr:$score, BoolAttr:$renorm, TypeAttr:$logits_type);
  let results = (outs AnyRankedTensor:$ids, AnyRankedTensor:$weights);
  let assemblyFormat = "$x `,` $router attr-dict `:` functional-type(operands, results)";
}

def DynamicGraph_MoeExperts : DynamicGraph_Op<"moe_experts", [AttrSizedOperandSegments]> {
  let arguments = (ins AnyRankedTensor:$x, AnyRankedTensor:$ids, AnyRankedTensor:$weights,
    DynamicGraph_Weight:$w13, DynamicGraph_Weight:$w2, Optional<DynamicGraph_Weight>:$ws13,
    Optional<DynamicGraph_Weight>:$ws2, DynamicGraph_ActivationAttr:$activation);
  let results = (outs AnyRankedTensor:$out);
  let assemblyFormat = [{
    $x `,` $ids `,` $weights `,` $w13 `,` $w2 (`shared` `(` $ws13^ `,` $ws2 `)`)?
    attr-dict `:` functional-type(operands, results)
  }];
}

def DynamicGraph_MoeLayer : DynamicGraph_Op<"moe_layer", [AttrSizedOperandSegments]> {
  let arguments = (ins AnyRankedTensor:$x, Optional<DynamicGraph_Weight>:$router,
    Optional<AnyRankedTensor>:$ids, Optional<AnyRankedTensor>:$weights,
    DynamicGraph_Weight:$w13, DynamicGraph_Weight:$w2, Optional<DynamicGraph_Weight>:$ws13,
    Optional<DynamicGraph_Weight>:$ws2, DynamicGraph_RoutingAttr:$routing, DynamicGraph_ActivationAttr:$activation);
  let results = (outs Variadic<AnyRankedTensor>:$outputs);
  let assemblyFormat = [{
    $x (`router` `(` $router^ `)`)? (`routed` `(` $ids^ `,` $weights `)`)?
    `experts` `(` $w13 `,` $w2 `)` (`shared` `(` $ws13^ `,` $ws2 `)`)?
    attr-dict `:` functional-type(operands, results)
  }];
}

#endif
