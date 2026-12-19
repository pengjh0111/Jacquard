#ifndef JQ_DIALECT_WARP_ATTRS_TD
#define JQ_DIALECT_WARP_ATTRS_TD

include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"

def JqWarp_Dialect : Dialect {
  let name = "jq_warp";
  let cppNamespace = "::jq::warp";
  let summary = "Work types, execution capabilities and ordered leases";
  let useDefaultAttributePrinterParser = 1;
}

class JqWarp_Enum<string name, list<I32EnumAttrCase> cases> : I32EnumAttr<name, name, cases> {
  let cppNamespace = "::jq::warp";
  let genSpecializedAttr = 0;
}

def Warp_WorkKind : JqWarp_Enum<"WorkKind", [
  I32EnumAttrCase<"route", 0>, I32EnumAttrCase<"select", 1>,
  I32EnumAttrCase<"wload", 2>, I32EnumAttrCase<"aload", 3>,
  I32EnumAttrCase<"permute", 4>, I32EnumAttrCase<"chain", 5>,
  I32EnumAttrCase<"combine", 6>, I32EnumAttrCase<"control", 7>]>;
def Warp_WorkKindAttr : EnumAttr<JqWarp_Dialect, Warp_WorkKind, "work_kind">;

def Warp_Executor : JqWarp_Enum<"Executor", [
  I32EnumAttrCase<"thread", 0>, I32EnumAttrCase<"warp", 1>,
  I32EnumAttrCase<"warpgroup", 2>]>;
def Warp_ExecutorAttr : EnumAttr<JqWarp_Dialect, Warp_Executor, "executor">;

def Warp_Projection : JqWarp_Enum<"Projection", [
  I32EnumAttrCase<"w13", 0>, I32EnumAttrCase<"w2", 1>]>;
def Warp_ProjectionAttr : EnumAttr<JqWarp_Dialect, Warp_Projection, "projection">;

#endif
