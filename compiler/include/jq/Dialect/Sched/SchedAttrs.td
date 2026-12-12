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
  I32EnumAttrCase<"round_robin", 0>]>;
def Sched_StaticPlacementAttr : EnumAttr<JqSched_Dialect, Sched_StaticPlacement, "static_placement">;

def Sched_Placement : JqSched_Enum<"Placement", [
  I32EnumAttrCase<"static_", 0, "static">,
  I32EnumAttrCase<"tile_rr", 1>]>;
def Sched_PlacementAttr : EnumAttr<JqSched_Dialect, Sched_Placement, "placement">;

#endif
