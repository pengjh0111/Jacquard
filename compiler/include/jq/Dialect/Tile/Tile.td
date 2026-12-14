#ifndef JQ_DIALECT_TILE_TD
#define JQ_DIALECT_TILE_TD

include "jq/Dialect/Tile/TileAttrs.td"
include "jq/Dialect/Graph/Graph.td"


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
                       JqGraph_ModeAttr:$mode, DenseI64ArrayAttr:$buckets, DenseI64ArrayAttr:$templates);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "$sym_name attr-dict-with-keyword $body";
  let hasVerifier = 1;
}

def Tile_Buffer : TileOp<"buffer", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, Tile_BufferKindAttr:$kind, OptionalAttr<Tile_AbiAttr>:$abi, ArrayAttr:$dims,
                       TypeAttr:$dtype, OptionalAttr<JqGraph_LayoutAttr>:$layout, OptionalAttr<StrAttr>:$param);
  let assemblyFormat = "$sym_name $kind (`abi` `(` $abi^ `)`)? custom<BufferDims>($dims) $dtype attr-dict";
  let hasVerifier = 1;
}

def Tile_Event : TileOp<"event", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, ArrayAttr:$indices, OptionalAttr<Tile_GranularityAttr>:$granularity);
  let assemblyFormat = "$sym_name custom<EventDims>($indices) (`scope` $granularity^)? attr-dict";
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
  let assemblyFormat = "$family_name `domain` `` custom<Domain>($domain) attr-dict-with-keyword $body";
  let hasVerifier = 1;
}

def Tile_LoadW : TileOp<"load_w"> {
  let arguments = (ins FlatSymbolRefAttr:$buffer, StrAttr:$row_tile,
                       OptionalAttr<StrAttr>:$expert, Tile_KRange:$k_range);
  let results = (outs Tile_WeightStream:$stream);
  let assemblyFormat = "$buffer `rows` `(` custom<Identifier>($row_tile) `)` (`expert` `(` custom<Identifier>($expert)^ `)`)? `k` `(` custom<KRange>($k_range) `)` attr-dict `:` type($stream)";
}

def Tile_Gather : TileOp<"gather"> {
  let arguments = (ins FlatSymbolRefAttr:$buffer, Tile_Rows:$rows, Tile_KRange:$k_range);
  let results = (outs Tile_ActStream:$stream);
  let assemblyFormat = "$buffer `rows` `(` custom<Rows>($rows) `)` `k` `(` custom<KRange>($k_range) `)` attr-dict `:` type($stream)";
}

def Tile_Mma : TileOp<"mma"> {
  let arguments = (ins Tile_WeightStream:$weights, Tile_ActStream:$acts);
  let results = (outs Tile_Accumulator:$acc);
  let assemblyFormat = "$weights `,` $acts attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def Tile_Epilogue : TileOp<"epilogue"> {
  let arguments = (ins Tile_EpilogueKindAttr:$kind, Tile_Accumulator:$acc);
  let results = (outs Tile_Output:$output);
  let assemblyFormat = "$kind $acc attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def Tile_Store : TileOp<"store"> {
  let arguments = (ins Tile_Output:$output, FlatSymbolRefAttr:$buffer, Tile_Rows:$rows,
                      StrAttr:$col_tile, OptionalAttr<StrAttr>:$split);
  let assemblyFormat = "$output `,` $buffer `rows` `(` custom<Rows>($rows) `)` `cols` `(` custom<Identifier>($col_tile) `)` (`split` `(` custom<Identifier>($split)^ `)`)? attr-dict `:` type($output)";
}

def Tile_TopkSelect : TileOp<"topk_select"> {
  let arguments = (ins FlatSymbolRefAttr:$partials, FlatSymbolRefAttr:$ids, FlatSymbolRefAttr:$weights,
                       I64Attr:$task_size, I64Attr:$splits, JqGraph_ScoreAttr:$score, BoolAttr:$renorm,
                       TypeAttr:$logits_type);
  let assemblyFormat = "$partials `->` $ids `,` $weights `tokens` `(` $task_size `)` attr-dict";
}

def Tile_Combine : TileOp<"combine"> {
  let arguments = (ins FlatSymbolRefAttr:$staging, FlatSymbolRefAttr:$ids, FlatSymbolRefAttr:$weights,
                       FlatSymbolRefAttr:$out, I64Attr:$task_size, UnitAttr:$shared);
  let assemblyFormat = "$staging `,` $ids `,` $weights `->` $out `tokens` `(` $task_size `)` attr-dict";
}

def Tile_Wait : TileOp<"wait"> {
  let arguments = (ins FlatSymbolRefAttr:$event, OptionalAttr<Tile_Index>:$index, Tile_Count:$target);
  let assemblyFormat = "$event (`[` custom<Index>($index)^ `]`)? `target` `(` $target `)` attr-dict";
}

def Tile_Notify : TileOp<"notify"> {
  let arguments = (ins FlatSymbolRefAttr:$event, OptionalAttr<Tile_Index>:$index);
  let assemblyFormat = "$event (`[` custom<Index>($index)^ `]`)? attr-dict";
}


def Tile_Contract : TileOp<"contract", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, FlatSymbolRefAttr:$weights,
    FlatSymbolRefAttr:$acts, FlatSymbolRefAttr:$dest, Tile_ExpertsAttr:$experts,
    Tile_TokensAttr:$tokens, Tile_ActsIndexAttr:$acts_index, Tile_FinishAttr:$epilogue,
    I64Attr:$rows, I64Attr:$depth, OptionalAttr<ArrayAttr>:$menu);
  let assemblyFormat = "$sym_name $weights `,` $acts `->` $dest `experts` $experts `tokens` $tokens `index` $acts_index `finish` $epilogue `rows` $rows `depth` $depth attr-dict";
  let hasVerifier = 1;
}

def Tile_Select : TileOp<"select", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, FlatSymbolRefAttr:$logits,
    FlatSymbolRefAttr:$ids, FlatSymbolRefAttr:$weights, I64Attr:$k,
    JqGraph_ScoreAttr:$score, BoolAttr:$renorm, TypeAttr:$logits_dtype,
    OptionalAttr<ArrayAttr>:$placement);
  let assemblyFormat = "$sym_name $logits `->` $ids `,` $weights `k` $k `score` $score attr-dict";
  let hasVerifier = 1;
}

def Tile_Plan : TileOp<"plan", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, FlatSymbolRefAttr:$ids,
    FlatSymbolRefAttr:$weights, FlatSymbolRefArrayAttr:$lines);
  let assemblyFormat = "$sym_name `reads` $ids `,` $weights `lines` $lines attr-dict";
  let hasVerifier = 1;
}

def Tile_Join : TileOp<"join", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, FlatSymbolRefAttr:$slots,
    FlatSymbolRefAttr:$ids, OptionalAttr<FlatSymbolRefAttr>:$shared_out,
    FlatSymbolRefAttr:$out, I64Attr:$k, I64Attr:$token_block);
  let assemblyFormat = "$sym_name $slots `,` $ids (`shared` $shared_out^)? `->` $out `k` $k `token_block` $token_block attr-dict";
  let hasVerifier = 1;
}


def Tile_Dep : TileOp<"dep"> {
  let arguments = (ins FlatSymbolRefAttr:$source, FlatSymbolRefAttr:$sink,
    FlatSymbolRefAttr:$buffer, OptionalAttr<FlatSymbolRefAttr>:$event,
    Tile_GranularityAttr:$granularity, Tile_GoalAttr:$goal);
  let assemblyFormat = "$source `->` $sink `via` $buffer (`event` $event^)? `scope` $granularity `goal` $goal attr-dict";
  let hasVerifier = 1;
}
#endif
