#ifndef JQ_DIALECT_TILE_TD
#define JQ_DIALECT_TILE_TD

include "jq/Dialect/Tile/TileAttrs.td"
include "jq/Dialect/Graph/Graph.td"


class TileOp<string mnemonic, list<Trait> traits = []> : Op<TileView_Dialect, mnemonic, traits>;

def Tile_Layer : TileOp<"layer", [Symbol, SymbolTable, SingleBlock, NoTerminator, IsolatedFromAbove]> {
  let arguments = (ins SymbolNameAttr:$sym_name, DictionaryAttr:$dims, TypeAttr:$dtype,
                       DynamicGraph_ModeAttr:$mode, DenseI64ArrayAttr:$buckets);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "$sym_name attr-dict-with-keyword $body";
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
}

def Tile_Buffer : TileOp<"buffer", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, Tile_BufferKindAttr:$kind, OptionalAttr<Tile_AbiAttr>:$abi, ArrayAttr:$dims,
                       TypeAttr:$dtype, OptionalAttr<DynamicGraph_LayoutAttr>:$layout, OptionalAttr<StrAttr>:$param);
  let assemblyFormat = "$sym_name $kind (`abi` `(` $abi^ `)`)? custom<BufferDims>($dims) $dtype attr-dict";
  let hasVerifier = 1;
}

def Tile_Event : TileOp<"event", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, Tile_GranularityAttr:$granularity);
  let assemblyFormat = "$sym_name `scope` $granularity attr-dict";
  let hasVerifier = 1;
}

def Tile_Contract : TileOp<"contract", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, FlatSymbolRefAttr:$weights,
    FlatSymbolRefAttr:$acts, FlatSymbolRefAttr:$dest, Tile_ExpertsAttr:$experts,
    Tile_TokensAttr:$tokens, Tile_ActsIndexAttr:$acts_index, Tile_FinishAttr:$epilogue,
    I64Attr:$rows, I64Attr:$depth, Tile_View:$input_view, Tile_View:$output_view,
    Tile_View:$weight_view, OptionalAttr<FlatSymbolRefAttr>:$records, OptionalAttr<ArrayAttr>:$menu, OptionalAttr<TypedArrayAttrBase<Tile_TransferAttr,"transfer scopes">>:$channels,
    OptionalAttr<TypedArrayAttrBase<Tile_OrderAttr,"block orders">>:$orders,
    OptionalAttr<TypedArrayAttrBase<Tile_PrefixAttr,"static prefixes">>:$prefixes,
    OptionalAttr<DenseI64ArrayAttr>:$hidden_segments);
  let assemblyFormat = "$sym_name $weights `,` $acts `->` $dest `experts` $experts `tokens` $tokens `index` $acts_index `finish` $epilogue `rows` $rows `depth` $depth attr-dict";
  let hasVerifier = 1;
}

def Tile_Select : TileOp<"select", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, FlatSymbolRefAttr:$logits,
    FlatSymbolRefAttr:$ids, FlatSymbolRefAttr:$weights, I64Attr:$k,
    DynamicGraph_ScoreAttr:$score, BoolAttr:$renorm, TypeAttr:$logits_dtype,
    OptionalAttr<ArrayAttr>:$placement);
  let assemblyFormat = "$sym_name $logits `->` $ids `,` $weights `k` $k `score` $score attr-dict";
  let hasVerifier = 1;
}

def Tile_Plan : TileOp<"plan", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, FlatSymbolRefAttr:$ids,
    FlatSymbolRefAttr:$weights, FlatSymbolRefArrayAttr:$lines,
    I64Attr:$record_stride, FlatSymbolRefAttr:$packed, Tile_View:$packed_view);
  let assemblyFormat = "$sym_name `reads` $ids `,` $weights `lines` $lines attr-dict";
  let hasVerifier = 1;
}

def Tile_Combine : TileOp<"combine", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, FlatSymbolRefAttr:$slots,
    FlatSymbolRefAttr:$ids, OptionalAttr<FlatSymbolRefAttr>:$shared_out,
    FlatSymbolRefAttr:$out, I64Attr:$k, Tile_View:$reduction, FlatSymbolRefAttr:$records);
  let assemblyFormat = "$sym_name $slots `,` $ids (`shared` $shared_out^)? `->` $out `k` $k attr-dict";
  let hasVerifier = 1;
}


def Tile_Dep : TileOp<"dep"> {
  let arguments = (ins FlatSymbolRefAttr:$source, FlatSymbolRefAttr:$sink,
    FlatSymbolRefAttr:$buffer, OptionalAttr<FlatSymbolRefAttr>:$event,
    Tile_GranularityAttr:$granularity, Tile_GoalAttr:$goal, OptionalAttr<I64Attr>:$band_channels,
    OptionalAttr<DenseI64ArrayAttr>:$read_ranges);
  let assemblyFormat = "$source `->` $sink `via` $buffer (`event` $event^)? `scope` $granularity `goal` $goal attr-dict";
  let hasVerifier = 1;
}
#endif
