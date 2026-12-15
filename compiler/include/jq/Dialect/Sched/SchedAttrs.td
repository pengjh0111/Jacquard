#ifndef JQ_DIALECT_SCHED_ATTRS_TD
#define JQ_DIALECT_SCHED_ATTRS_TD

include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"

def JqSched_Dialect : Dialect {
  let name = "jq_sched";
  let cppNamespace = "::jq::sched";
  let summary = "Persistent kernel placement and memory layout";
  let useDefaultAttributePrinterParser = 1;
}

class JqSched_Enum<string name, list<I32EnumAttrCase> cases> : I32EnumAttr<name, name, cases> {
  let cppNamespace = "::jq::sched";
  let genSpecializedAttr = 0;
}

def Sched_StaticPlacement : JqSched_Enum<"StaticPlacement", [
  I32EnumAttrCase<"round_robin", 0>, I32EnumAttrCase<"packed", 1>, I32EnumAttrCase<"lpt", 2>, I32EnumAttrCase<"explicit_", 3>]>;
def Sched_StaticPlacementAttr : EnumAttr<JqSched_Dialect, Sched_StaticPlacement, "static_placement">;

#endif
