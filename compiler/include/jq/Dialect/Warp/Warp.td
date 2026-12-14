#ifndef JQ_DIALECT_WARP_TD
#define JQ_DIALECT_WARP_TD

include "jq/Dialect/Warp/WarpAttrs.td"
include "jq/Dialect/Tile/TileAttrs.td"


class WarpOp<string name, list<Trait> traits = []> : Op<JqWarp_Dialect, name, traits>;

def Warp_Config : WarpOp<"config", [Symbol, SymbolTable, SingleBlock, NoTerminator]> {
  let arguments = (ins SymbolNameAttr:$sym_name, I64Attr:$warps, UnitAttr:$realloc, DictionaryAttr:$choices);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "$sym_name `warps` `(` $warps `)` attr-dict-with-keyword $body";
  let hasVerifier = 1;
}

def Warp_Role : WarpOp<"role", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, Warp_RoleKindAttr:$kind, I64Attr:$begin, I64Attr:$end, I64Attr:$regs, OptionalAttr<FlatSymbolRefArrayAttr>:$interpreter);
  let assemblyFormat = "$sym_name $kind `warps` `(` $begin `,` $end `)` `regs` `(` $regs `)` attr-dict";
}

def Warp_Ring : WarpOp<"ring", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, Warp_OperandAttr:$operand, I64Attr:$group,
    I64Attr:$slots, I64Attr:$slot_bytes, I64Attr:$consumers, Warp_ScopeAttr:$scope,
    FlatSymbolRefAttr:$impl);
  let assemblyFormat = "$sym_name $operand `group` $group `slots` $slots `bytes` $slot_bytes `consumers` $consumers `scope` $scope `impl` $impl attr-dict";
  let hasVerifier = 1;
}
def Warp_Queue : WarpOp<"queue", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, Warp_QueueKindAttr:$kind, I64Attr:$group,
    I64Attr:$capacity, OptionalAttr<FlatSymbolRefAttr>:$ring, Warp_ScopeAttr:$scope,
    FlatSymbolRefAttr:$impl);
  let assemblyFormat = "$sym_name $kind `group` $group `capacity` $capacity (`ring` $ring^)? `scope` $scope `impl` $impl attr-dict";
  let hasVerifier = 1;
}
def Warp_Opcode : WarpOp<"opcode", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, I64Attr:$code, FlatSymbolRefAttr:$role,
    Warp_ActionAttr:$action, Warp_ScopeAttr:$scope, FlatSymbolRefAttr:$impl,
    DictionaryAttr:$params, OptionalAttr<DenseI64ArrayAttr>:$variants);
  let assemblyFormat = "$sym_name `code` $code $role $action `scope` $scope `impl` $impl `params` $params attr-dict";
  let hasVerifier = 1;
}
def Warp_Line : WarpOp<"line", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, FlatSymbolRefAttr:$contract, I64Attr:$rows,
     I64Attr:$pages, I64Attr:$page_k, Tile_CutAttr:$cut, FlatSymbolRefAttr:$step,
     FlatSymbolRefAttr:$finish, Tile_Option:$option);
  let assemblyFormat = "$sym_name `contract` $contract `rows` $rows `pages` $pages `page_k` $page_k `cut` $cut `step` $step `finish` $finish attr-dict";
  let hasVerifier = 1;
}
def Warp_StaticProgram : WarpOp<"static_program"> {
  let arguments = (ins FlatSymbolRefAttr:$source, FlatSymbolRefArrayAttr:$opcodes);
  let assemblyFormat = "$source `commands` $opcodes attr-dict";
  let hasVerifier = 1;
}
#endif
