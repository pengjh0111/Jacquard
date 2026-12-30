include "jq/Dialect/Tile/TileAttrs.td"
include "mlir/IR/SymbolInterfaces.td"

def Buffer : Op<TileView_Dialect,"buffer",[Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name,I64Attr:$columns,OptionalAttr<I64Attr>:$argument);
  let assemblyFormat = "$sym_name attr-dict";
}
def Action : Op<TileView_Dialect,"action"> {
  let arguments = (ins SymbolRefAttr:$id,KindAttr:$kind,TypedArrayAttrBase<View,"read pages">:$reads,
      TypedArrayAttrBase<View,"written pages">:$writes,I64Attr:$stage);
  let regions = (region AnyRegion:$scalar);
  let assemblyFormat = "$id $kind `read` $reads `write` $writes (`scalar` $scalar^)? attr-dict";
  let hasVerifier = 1;
}
