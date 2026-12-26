#ifndef JQ_DIALECT_SCHED_ATTRS_TD
#define JQ_DIALECT_SCHED_ATTRS_TD

include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"

def ExecPlan_Dialect : Dialect {
  let name = "execplan";
  let cppNamespace = "::heddle::execplan";
  let summary = "Persistent kernel placement and memory layout";
  let useDefaultAttributePrinterParser = 1;
}

class ExecPlan_Enum<string name, list<I32EnumAttrCase> cases> : I32EnumAttr<name, name, cases> {
  let cppNamespace = "::heddle::execplan";
  let genSpecializedAttr = 0;
}

def Sched_StaticPlacement : ExecPlan_Enum<"StaticPlacement", [
  I32EnumAttrCase<"round_robin", 0>, I32EnumAttrCase<"packed", 1>, I32EnumAttrCase<"lpt", 2>, I32EnumAttrCase<"explicit_", 3>]>;
def Sched_StaticPlacementAttr : EnumAttr<ExecPlan_Dialect, Sched_StaticPlacement, "static_placement">;

def Sched_Dispatch : ExecPlan_Enum<"Dispatch", [
  I32EnumAttrCase<"queue", 0>, I32EnumAttrCase<"direct", 1>]>;
def Sched_DispatchAttr : EnumAttr<ExecPlan_Dialect, Sched_Dispatch, "dispatch">;

#endif
