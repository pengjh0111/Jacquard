#ifndef JQ_DIALECT_WARP_ATTRS_TD
#define JQ_DIALECT_WARP_ATTRS_TD

include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"

def JqWarp_Dialect : Dialect {
  let name = "jq_warp";
  let cppNamespace = "::jq::warp";
  let summary = "Warp roles, operand channels, and role programs";
  let useDefaultAttributePrinterParser = 1;
}

class JqWarp_Enum<string name, list<I32EnumAttrCase> cases> : I32EnumAttr<name, name, cases> {
  let cppNamespace = "::jq::warp";
  let genSpecializedAttr = 0;
}

def Warp_RoleKind : JqWarp_Enum<"RoleKind", [
  I32EnumAttrCase<"controller", 0>,
  I32EnumAttrCase<"memory", 1>,
  I32EnumAttrCase<"compute", 2>,
  I32EnumAttrCase<"idle", 3>,
  I32EnumAttrCase<"control", 4>, I32EnumAttrCase<"weight", 5>,
  I32EnumAttrCase<"act", 6>, I32EnumAttrCase<"aux", 7>]>;
def Warp_RoleKindAttr : EnumAttr<JqWarp_Dialect, Warp_RoleKind, "role_kind">;

def Warp_Fill : JqWarp_Enum<"Fill", [
  I32EnumAttrCase<"tma", 0>,
  I32EnumAttrCase<"cp_async", 1>,
  I32EnumAttrCase<"st_shared", 2>]>;
def Warp_FillAttr : EnumAttr<JqWarp_Dialect, Warp_Fill, "fill">;

def Warp_ArgKind : JqWarp_Enum<"ArgKind", [
  I32EnumAttrCase<"var", 0>,
  I32EnumAttrCase<"slot0", 1>,
  I32EnumAttrCase<"len", 2>,
  I32EnumAttrCase<"kb0", 3>,
  I32EnumAttrCase<"nkb", 4>,
  I32EnumAttrCase<"t0", 5>,
  I32EnumAttrCase<"count", 6>]>;
def Warp_ArgKindAttr : EnumAttr<JqWarp_Dialect, Warp_ArgKind, "arg_kind">;

def Warp_Arg : AttrDef<JqWarp_Dialect, "Arg"> {
  let mnemonic = "arg";
  let parameters = (ins EnumParameter<Warp_ArgKind>:$kind,OptionalParameter<"::mlir::StringAttr">:$var);
  let assemblyFormat = "`<` $kind (`(` $var^ `)`)? `>`";
  let genVerifyDecl = 1;
}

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
  I32EnumAttrCase<"router", 10>]>;
def Warp_ActionAttr : EnumAttr<JqWarp_Dialect, Warp_Action, "action">;

#endif
