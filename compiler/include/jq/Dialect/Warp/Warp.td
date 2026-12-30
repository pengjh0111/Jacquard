include "mlir/IR/OpBase.td"
def WarpDialect : Dialect {
  let name = "warp";
  let cppNamespace = "::heddle::warp";
}
class Structured<string name> : Op<WarpDialect,name,[SingleBlock,NoTerminator]> {
  let regions = (region SizedRegion<1>:$body);
}
def Schedule : Structured<"schedule"> {
  let arguments = (ins FlatSymbolRefAttr:$id,I64Attr:$threads,I64Attr:$launch_regs);
  let assemblyFormat = "$id `threads` `(` $threads `)` `launch_regs` `(` $launch_regs `)` $body attr-dict";
}
def Role : Op<WarpDialect,"role",[]> {
  let arguments = (ins FlatSymbolRefAttr:$id,I64Attr:$warps,I64Attr:$regs);
  let assemblyFormat = "$id `warps` `(` $warps `)` `regs` `(` $regs `)` attr-dict";
}
def Phase : Structured<"phase"> {
  let arguments = (ins FlatSymbolRefAttr:$id,OptionalAttr<TypedArrayAttrBase<FlatSymbolRefAttr,"iteration order">>:$over);
  let assemblyFormat = "$id (`over` `(` $over^ `)`)? $body attr-dict";
}
def Do : Op<WarpDialect,"do",[HasParent<"Phase">]> {
  let arguments = (ins TypedArrayAttrBase<FlatSymbolRefAttr,"roles">:$roles,TypedArrayAttrBase<SymbolRefAttr,"actions">:$actions);
  let assemblyFormat = "$roles $actions attr-dict";
}
