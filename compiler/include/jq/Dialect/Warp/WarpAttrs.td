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
  I32EnumAttrCase<"idle", 3>]>;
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

#endif
