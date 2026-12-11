#ifndef JQ_DIALECT_TILE_TD
#define JQ_DIALECT_TILE_TD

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

class TileAttr<string name, string m> : AttrDef<JqTile_Dialect, name> { let mnemonic = m; }

def Tile_Count : TileAttr<"Count", "count"> {
  let parameters = (ins StringRefParameter<>:$kind, "int64_t":$value,
                         OptionalParameter<"std::optional<int64_t>">:$shared);
  let assemblyFormat = "`<` $kind `,` $value (`,` `shared` `=` $shared^)? `>`";
  let genVerifyDecl = 1;
}

def Tile_Rows : TileAttr<"Rows", "rows"> {
  let parameters = (ins StringRefParameter<>:$kind, ArrayRefParameter<"::mlir::StringAttr">:$indices);
  let assemblyFormat = "`<` $kind `[` $indices `]` `>`";
  let genVerifyDecl = 1;
}

class TileStream<string name, string m> : TypeDef<JqTile_Dialect, name> {
  let mnemonic = m;
  let parameters = (ins ArrayRefParameter<"int64_t">:$dimensions, "::mlir::Type":$elementType);
  let assemblyFormat = "`<` custom<Dimensions>($dimensions, $elementType) `>`";
}

def Tile_WeightStream : TileStream<"WeightStream", "wstream">;
def Tile_ActStream : TileStream<"ActStream", "astream">;
def Tile_Accumulator : TileStream<"Accumulator", "acc">;
def Tile_Output : TileStream<"Output", "out">;

class TileOp<string mnemonic, list<Trait> traits = []> : Op<JqTile_Dialect, mnemonic, traits>;

def Tile_Layer : TileOp<"layer", [Symbol, SymbolTable, SingleBlock, NoTerminator, IsolatedFromAbove]> {
  let arguments = (ins SymbolNameAttr:$sym_name, DictionaryAttr:$dims, TypeAttr:$dtype,
                       AnyAttr:$mode, DenseI64ArrayAttr:$buckets, DenseI64ArrayAttr:$templates);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "$sym_name attr-dict-with-keyword $body";
  let hasVerifier = 1;
}

def Tile_Buffer : TileOp<"buffer", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, StrAttr:$kind, ArrayAttr:$dims,
                       TypeAttr:$dtype, OptionalAttr<AnyAttr>:$layout, OptionalAttr<StrAttr>:$param);
  let assemblyFormat = "$sym_name $kind $dims $dtype attr-dict";
  let hasVerifier = 1;
}

def Tile_Event : TileOp<"event", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, ArrayAttr:$indices);
  let assemblyFormat = "$sym_name $indices attr-dict";
  let hasVerifier = 1;
}

def Tile_RoutePlan : TileOp<"route_plan", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, FlatSymbolRefAttr:$buffer,
                       OptionalAttr<FlatSymbolRefAttr>:$after, OptionalAttr<Tile_Count>:$target);
  let assemblyFormat = "$sym_name `reads` `(` $buffer `)` (`after` `(` $after^ `)` `target` `(` $target `)`)? attr-dict";
  let hasVerifier = 1;
}

def Tile_Family : TileOp<"family", [SingleBlock, NoTerminator]> {
  let arguments = (ins SymbolNameAttr:$family_name, ArrayAttr:$domain);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "$family_name `domain` $domain attr-dict-with-keyword $body";
  let hasVerifier = 1;
}

def Tile_LoadW : TileOp<"load_w"> {
  let arguments = (ins FlatSymbolRefAttr:$buffer, StrAttr:$row_tile,
                       OptionalAttr<StrAttr>:$expert, DictionaryAttr:$k_range);
  let results = (outs Tile_WeightStream:$stream);
  let assemblyFormat = "$buffer `rows` `(` $row_tile `)` `kb` $k_range attr-dict `:` type($stream)";
}

def Tile_Gather : TileOp<"gather"> {
  let arguments = (ins FlatSymbolRefAttr:$buffer, Tile_Rows:$rows, DictionaryAttr:$k_range);
  let results = (outs Tile_ActStream:$stream);
  let assemblyFormat = "$buffer `rows` `(` $rows `)` `kb` $k_range attr-dict `:` type($stream)";
}

def Tile_Mma : TileOp<"mma"> {
  let arguments = (ins Tile_WeightStream:$weights, Tile_ActStream:$acts);
  let results = (outs Tile_Accumulator:$acc);
  let assemblyFormat = "$weights `,` $acts attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def Tile_Epilogue : TileOp<"epilogue"> {
  let arguments = (ins StrAttr:$kind, Tile_Accumulator:$acc);
  let results = (outs Tile_Output:$output);
  let assemblyFormat = "$kind $acc attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def Tile_Store : TileOp<"store"> {
  let arguments = (ins Tile_Output:$output, FlatSymbolRefAttr:$buffer, Tile_Rows:$rows,
                      StrAttr:$col_tile, OptionalAttr<StrAttr>:$split);
  let assemblyFormat = "$output `,` $buffer `rows` `(` $rows `)` `cols` `(` $col_tile `)` attr-dict `:` type($output)";
}

def Tile_TopkSelect : TileOp<"topk_select"> {
  let arguments = (ins FlatSymbolRefAttr:$partials, FlatSymbolRefAttr:$ids, FlatSymbolRefAttr:$weights,
                       I64Attr:$task_size, I64Attr:$splits, AnyAttr:$score, BoolAttr:$renorm,
                       TypeAttr:$logits_type);
  let assemblyFormat = "$partials `->` $ids `,` $weights `tokens` `(` $task_size `)` attr-dict";
}

def Tile_Combine : TileOp<"combine"> {
  let arguments = (ins FlatSymbolRefAttr:$staging, FlatSymbolRefAttr:$ids, FlatSymbolRefAttr:$weights,
                       FlatSymbolRefAttr:$out, I64Attr:$task_size, UnitAttr:$shared);
  let assemblyFormat = "$staging `,` $ids `,` $weights `->` $out `tokens` `(` $task_size `)` attr-dict";
}

def Tile_Wait : TileOp<"wait"> {
  let arguments = (ins FlatSymbolRefAttr:$event, OptionalAttr<Tile_Rows>:$index, Tile_Count:$target);
  let assemblyFormat = "$event (`[` $index^ `]`)? `target` `(` $target `)` attr-dict";
}

def Tile_Notify : TileOp<"notify"> {
  let arguments = (ins FlatSymbolRefAttr:$event, OptionalAttr<Tile_Rows>:$index);
  let assemblyFormat = "$event (`[` $index^ `]`)? attr-dict";
}

#endif
