#ifndef JQ_DIALECT_TILE_ATTRS_TD
#define JQ_DIALECT_TILE_ATTRS_TD

include "mlir/IR/EnumAttr.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"

def JqTile_Dialect : Dialect {
  let name = "jq_tile";
  let cppNamespace = "::jq::tile";
  let summary = "Tiled task domains and event dependencies";
  let useDefaultAttributePrinterParser = 1;
  let useDefaultTypePrinterParser = 1;
}

class JqTile_Enum<string name, list<I32EnumAttrCase> cases> : I32EnumAttr<name, name, cases> {
  let cppNamespace = "::jq::tile";
  let genSpecializedAttr = 0;
}

def Tile_BufferKind : JqTile_Enum<"BufferKind", [
  I32EnumAttrCase<"input", 0>,
  I32EnumAttrCase<"output", 1>,
  I32EnumAttrCase<"weight", 2>,
  I32EnumAttrCase<"workspace", 3>]>;
def Tile_BufferKindAttr : EnumAttr<JqTile_Dialect, Tile_BufferKind, "buffer_kind">;

def Tile_Abi : JqTile_Enum<"Abi", [
  I32EnumAttrCase<"x", 0>,
  I32EnumAttrCase<"out", 1>,
  I32EnumAttrCase<"topk_ids", 2>,
  I32EnumAttrCase<"topk_weights", 3>]>;
def Tile_AbiAttr : EnumAttr<JqTile_Dialect, Tile_Abi, "abi">;

def Tile_SymDim : JqTile_Enum<"SymDim", [
  I32EnumAttrCase<"tokens", 0>,
  I32EnumAttrCase<"pairs", 1>,
  I32EnumAttrCase<"pairs_plus_tokens", 2>]>;
def Tile_SymDimAttr : EnumAttr<JqTile_Dialect, Tile_SymDim, "sym_dim">;

def Tile_EventSpace : JqTile_Enum<"EventSpace", [
  I32EnumAttrCase<"token_blocks", 0>,
  I32EnumAttrCase<"tokens", 1>]>;
def Tile_EventSpaceAttr : EnumAttr<JqTile_Dialect, Tile_EventSpace, "event_space">;

def Tile_ExtentKind : JqTile_Enum<"ExtentKind", [
  I32EnumAttrCase<"static_", 0, "static">,
  I32EnumAttrCase<"token_blocks", 1>,
  I32EnumAttrCase<"token_tasks", 2>,
  I32EnumAttrCase<"chains", 3>]>;
def Tile_ExtentKindAttr : EnumAttr<JqTile_Dialect, Tile_ExtentKind, "extent_kind">;

def Tile_RowsKind : JqTile_Enum<"RowsKind", [
  I32EnumAttrCase<"dense", 0>,
  I32EnumAttrCase<"csr_tokens", 1>,
  I32EnumAttrCase<"csr_slots", 2>,
  I32EnumAttrCase<"csr_pairs", 3>,
  I32EnumAttrCase<"shared_rows", 4>]>;
def Tile_RowsKindAttr : EnumAttr<JqTile_Dialect, Tile_RowsKind, "rows_kind">;

def Tile_IndexKind : JqTile_Enum<"IndexKind", [
  I32EnumAttrCase<"var", 0>,
  I32EnumAttrCase<"block_of", 1>,
  I32EnumAttrCase<"tokens", 2>,
  I32EnumAttrCase<"rows", 3>]>;
def Tile_IndexKindAttr : EnumAttr<JqTile_Dialect, Tile_IndexKind, "index_kind">;

def Tile_CountKind : JqTile_Enum<"CountKind", [
  I32EnumAttrCase<"const_", 0, "const">,
  I32EnumAttrCase<"token_tasks", 1>,
  I32EnumAttrCase<"per_chain", 2>,
  I32EnumAttrCase<"per_pair", 3>]>;
def Tile_CountKindAttr : EnumAttr<JqTile_Dialect, Tile_CountKind, "count_kind">;

def Tile_KRangeKind : JqTile_Enum<"KRangeKind", [
  I32EnumAttrCase<"all", 0>,
  I32EnumAttrCase<"split", 1>]>;
def Tile_KRangeKindAttr : EnumAttr<JqTile_Dialect, Tile_KRangeKind, "krange_kind">;

def Tile_EpilogueKind : JqTile_Enum<"EpilogueKind", [
  I32EnumAttrCase<"swiglu", 0>,
  I32EnumAttrCase<"identity", 1>]>;
def Tile_EpilogueKindAttr : EnumAttr<JqTile_Dialect, Tile_EpilogueKind, "epilogue_kind">;

class TileAttr<string name, string m> : AttrDef<JqTile_Dialect, name> { let mnemonic = m; }

def Tile_Count : TileAttr<"Count", "count"> {
  let parameters = (ins EnumParameter<Tile_CountKind>:$kind, "int64_t":$value,
                         OptionalParameter<"std::optional<int64_t>">:$shared);
  let assemblyFormat = "`<` $kind `,` $value (`,` `shared` `=` $shared^)? `>`";
  let genVerifyDecl = 1;
}

def Tile_Var : TileAttr<"Var", "var"> {
  let parameters = (ins "::mlir::StringAttr":$name, EnumParameter<Tile_ExtentKind>:$kind,
    OptionalParameter<"std::optional<int64_t>">:$value, OptionalParameter<"::mlir::StringAttr">:$of);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

def Tile_Rows : TileAttr<"Rows", "rows"> {
  let parameters = (ins EnumParameter<Tile_RowsKind>:$kind, ArrayRefParameter<"::mlir::StringAttr">:$indices);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

def Tile_Index : TileAttr<"Index", "index"> {
  let parameters = (ins EnumParameter<Tile_IndexKind>:$kind, OptionalParameter<"::mlir::StringAttr">:$var,
                         OptionalParameter<"::jq::tile::RowsAttr">:$rows);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

def Tile_KRange : TileAttr<"KRange", "krange"> {
  let parameters = (ins EnumParameter<Tile_KRangeKind>:$kind, OptionalParameter<"::mlir::StringAttr">:$var,
                         OptionalParameter<"std::optional<int64_t>">:$size);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

#endif
