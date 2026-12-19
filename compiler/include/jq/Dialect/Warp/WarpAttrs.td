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

def Warp_RoleKind : JqWarp_Enum<"RoleKind", [
  I32EnumAttrCase<"control", 0>, I32EnumAttrCase<"weight", 1>,
  I32EnumAttrCase<"act", 2>, I32EnumAttrCase<"aux", 3>, I32EnumAttrCase<"compute", 4>]>;
def Warp_RoleKindAttr : EnumAttr<JqWarp_Dialect, Warp_RoleKind, "role_kind">;

def Warp_Scope : JqWarp_Enum<"Scope", [
  I32EnumAttrCase<"wg", 0>,
  I32EnumAttrCase<"cta", 1>,
  I32EnumAttrCase<"cluster", 2>,
  I32EnumAttrCase<"gpu", 3>]>;
def Warp_ScopeAttr : EnumAttr<JqWarp_Dialect, Warp_Scope, "scope">;

def Warp_Operand : JqWarp_Enum<"Operand", [
  I32EnumAttrCase<"weight", 0>,
  I32EnumAttrCase<"act", 1>]>;
def Warp_OperandAttr : EnumAttr<JqWarp_Dialect, Warp_Operand, "operand">;

def Warp_QueueKind : JqWarp_Enum<"QueueKind", [
  I32EnumAttrCase<"command", 0>,
  I32EnumAttrCase<"fill", 1>]>;
def Warp_QueueKindAttr : EnumAttr<JqWarp_Dialect, Warp_QueueKind, "queue_kind">;

def Warp_Action : JqWarp_Enum<"Action", [
  I32EnumAttrCase<"fill", 0>,
  I32EnumAttrCase<"step", 1>,
  I32EnumAttrCase<"finish", 2>,
  I32EnumAttrCase<"reduce", 3>,
  I32EnumAttrCase<"move", 4>,
  I32EnumAttrCase<"select", 5>,
  I32EnumAttrCase<"plan", 6>,
  I32EnumAttrCase<"wait", 7>,
  I32EnumAttrCase<"drop", 8>,
  I32EnumAttrCase<"end", 9>,
  I32EnumAttrCase<"router", 10>, I32EnumAttrCase<"claim", 11>]>;
def Warp_ActionAttr : EnumAttr<JqWarp_Dialect, Warp_Action, "action">;

#endif
