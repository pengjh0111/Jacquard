#ifndef JQ_DIALECT_TILE_ATTRS_TD
#define JQ_DIALECT_TILE_ATTRS_TD

include "mlir/IR/EnumAttr.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"

def JqTile_Dialect : Dialect {
  let name = "jq_tile";
  let cppNamespace = "::jq::tile";
  let summary = "Contractions, route preparation and object dependencies";
  let useDefaultAttributePrinterParser = 1;
}

class JqTile_Enum<string name, list<I32EnumAttrCase> cases> : I32EnumAttr<name, name, cases> {
  let cppNamespace = "::jq::tile";
  let genSpecializedAttr = 0;
}

def Tile_BufferKind : JqTile_Enum<"BufferKind", [
  I32EnumAttrCase<"input", 0>,
  I32EnumAttrCase<"output", 1>,
  I32EnumAttrCase<"weight", 2>,
  I32EnumAttrCase<"logits", 4>, I32EnumAttrCase<"route_ids", 5>,
  I32EnumAttrCase<"route_weights", 6>, I32EnumAttrCase<"h", 7>,
  I32EnumAttrCase<"slots", 8>, I32EnumAttrCase<"shared_out", 9>, I32EnumAttrCase<"partials",10>]>;
def Tile_BufferKindAttr : EnumAttr<JqTile_Dialect, Tile_BufferKind, "buffer_kind">;

def Tile_Abi : JqTile_Enum<"Abi", [
  I32EnumAttrCase<"x", 0>,
  I32EnumAttrCase<"out", 1>,
  I32EnumAttrCase<"topk_ids", 2>,
  I32EnumAttrCase<"topk_weights", 3>]>;
def Tile_AbiAttr : EnumAttr<JqTile_Dialect, Tile_Abi, "abi">;

def Tile_SymDim : JqTile_Enum<"SymDim", [
  I32EnumAttrCase<"tokens", 0>,
  I32EnumAttrCase<"pairs", 1>]>;
def Tile_SymDimAttr : EnumAttr<JqTile_Dialect, Tile_SymDim, "sym_dim">;

def Tile_Experts : JqTile_Enum<"Experts", [
  I32EnumAttrCase<"none", 0>,
  I32EnumAttrCase<"routed", 1>]>;
def Tile_ExpertsAttr : EnumAttr<JqTile_Dialect, Tile_Experts, "experts">;

def Tile_Tokens : JqTile_Enum<"Tokens", [
  I32EnumAttrCase<"all", 0>,
  I32EnumAttrCase<"routed", 1>]>;
def Tile_TokensAttr : EnumAttr<JqTile_Dialect, Tile_Tokens, "tokens">;

def Tile_ActsIndex : JqTile_Enum<"ActsIndex", [
  I32EnumAttrCase<"token", 0>,
  I32EnumAttrCase<"pair", 1>]>;
def Tile_ActsIndexAttr : EnumAttr<JqTile_Dialect, Tile_ActsIndex, "acts_index">;

def Tile_Finish : JqTile_Enum<"Finish", [
  I32EnumAttrCase<"logits", 0>,
  I32EnumAttrCase<"swiglu", 1>,
  I32EnumAttrCase<"weighted_slot", 2>,
  I32EnumAttrCase<"shared_slot", 3>]>;
def Tile_FinishAttr : EnumAttr<JqTile_Dialect, Tile_Finish, "finish">;

def Tile_SelectPlace : JqTile_Enum<"SelectPlace", [
  I32EnumAttrCase<"replicated", 0>,
  I32EnumAttrCase<"distributed", 1>]>;
def Tile_SelectPlaceAttr : EnumAttr<JqTile_Dialect, Tile_SelectPlace, "select_place">;

def Tile_Granularity : JqTile_Enum<"Granularity", [
  I32EnumAttrCase<"global", 0>,
  I32EnumAttrCase<"expert", 1>,
  I32EnumAttrCase<"token_row", 2>,
  I32EnumAttrCase<"local", 3>]>;
def Tile_GranularityAttr : EnumAttr<JqTile_Dialect, Tile_Granularity, "granularity">;

def Tile_Goal : JqTile_Enum<"Goal", [
  I32EnumAttrCase<"router_units", 0>,
  I32EnumAttrCase<"valid_tasks", 1>,
  I32EnumAttrCase<"expert_rows", 2>,
  I32EnumAttrCase<"shared_rows", 3>,
  I32EnumAttrCase<"valid_pairs", 4>,
  I32EnumAttrCase<"valid_tokens", 5>,
  I32EnumAttrCase<"local", 6>]>;
def Tile_GoalAttr : EnumAttr<JqTile_Dialect, Tile_Goal, "goal">;

def Tile_Form : JqTile_Enum<"Form", [
  I32EnumAttrCase<"rows_gemv", 0>,
  I32EnumAttrCase<"mma_splitk", 1>,
  I32EnumAttrCase<"line", 2>,
  I32EnumAttrCase<"static_", 3, "static">,
  I32EnumAttrCase<"token_m", 4>]>;
def Tile_FormAttr : EnumAttr<JqTile_Dialect, Tile_Form, "form">;

def Tile_Cut : JqTile_Enum<"Cut", [
  I32EnumAttrCase<"row_tile", 0>,I32EnumAttrCase<"page",1>]>;
def Tile_CutAttr : EnumAttr<JqTile_Dialect, Tile_Cut, "cut">;


def Tile_Transfer : JqTile_Enum<"Transfer", [
  I32EnumAttrCase<"cta",0>, I32EnumAttrCase<"cluster",1>, I32EnumAttrCase<"global",2>]>;
def Tile_TransferAttr : EnumAttr<JqTile_Dialect,Tile_Transfer,"transfer"> {let assemblyFormat = "`<` $value `>`";}
def Tile_Order : JqTile_Enum<"Order", [I32EnumAttrCase<"spatial",0>,I32EnumAttrCase<"temporal",1>]>;
def Tile_OrderAttr : EnumAttr<JqTile_Dialect,Tile_Order,"order"> {let assemblyFormat = "`<` $value `>`";}
def Tile_Prefix : JqTile_Enum<"Prefix", [I32EnumAttrCase<"none",0>,I32EnumAttrCase<"l2",1>,I32EnumAttrCase<"ring",2>]>;
def Tile_PrefixAttr : EnumAttr<JqTile_Dialect,Tile_Prefix,"prefix"> {let assemblyFormat = "`<` $value `>`";}
def Tile_Option : AttrDef<JqTile_Dialect, "Option"> {
  let mnemonic = "option";
  let parameters = (ins EnumParameter<Tile_Form>:$form, "int64_t":$states, "int64_t":$maxN,
    "int64_t":$actGroup, EnumParameter<Tile_Cut>:$cut);
  let assemblyFormat = "`<` $form `,` $states `,` $maxN `,` $actGroup `,` $cut `>`";
  let genVerifyDecl = 1;
}
#endif
