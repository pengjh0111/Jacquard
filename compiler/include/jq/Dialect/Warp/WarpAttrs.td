#ifndef JQ_DIALECT_WARP_ATTRS_TD
#define JQ_DIALECT_WARP_ATTRS_TD

include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"

def Warp_Dialect : Dialect {
  let name = "warp";
  let cppNamespace = "::heddle::warp";
  let summary = "Work types, execution capabilities and ordered leases";
  let useDefaultAttributePrinterParser = 1;
}

class Warp_Enum<string name, list<I32EnumAttrCase> cases> : I32EnumAttr<name, name, cases> {
  let cppNamespace = "::heddle::warp";
  let genSpecializedAttr = 0;
}

def Warp_WorkKind : Warp_Enum<"WorkKind", [
  I32EnumAttrCase<"feed", 4>, I32EnumAttrCase<"chain", 5>,
  I32EnumAttrCase<"combine", 6>, I32EnumAttrCase<"control", 7>]>;
def Warp_WorkKindAttr : EnumAttr<Warp_Dialect, Warp_WorkKind, "work_kind">;

def Warp_Executor : Warp_Enum<"Executor", [
  I32EnumAttrCase<"thread", 0>, I32EnumAttrCase<"warp", 1>,
  I32EnumAttrCase<"warpgroup", 2>,I32EnumAttrCase<"pair", 3>]>;
def Warp_ExecutorAttr : EnumAttr<Warp_Dialect, Warp_Executor, "executor">;

def Warp_ChainShape : Warp_Enum<"ChainShape", [
  I32EnumAttrCase<"row", 0>, I32EnumAttrCase<"token", 1>,
  I32EnumAttrCase<"share_weight", 2>, I32EnumAttrCase<"share_activation", 3>]>;
def Warp_ChainShapeAttr : EnumAttr<Warp_Dialect, Warp_ChainShape, "shape">;
def Warp_Supply : Warp_Enum<"Supply", [
  I32EnumAttrCase<"self", 0>, I32EnumAttrCase<"delegate", 1>]>;
def Warp_SupplyAttr : EnumAttr<Warp_Dialect, Warp_Supply, "supply">;

def Warp_Projection : Warp_Enum<"Projection", [
  I32EnumAttrCase<"w13", 0>, I32EnumAttrCase<"w2", 1>]>;
def Warp_ProjectionAttr : EnumAttr<Warp_Dialect, Warp_Projection, "projection">;

#endif
