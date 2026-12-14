#ifndef JQ_DIALECT_WARP_TD
#define JQ_DIALECT_WARP_TD

include "jq/Dialect/Warp/WarpAttrs.td"
include "jq/Dialect/Tile/TileAttrs.td"


class WarpOp<string name, list<Trait> traits = []> : Op<JqWarp_Dialect, name, traits>;

def Warp_Config : WarpOp<"config", [Symbol, SymbolTable, SingleBlock, NoTerminator]> {
  let arguments = (ins SymbolNameAttr:$sym_name, I64Attr:$warps, UnitAttr:$realloc, OptionalAttr<DictionaryAttr>:$choices);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "$sym_name `warps` `(` $warps `)` attr-dict-with-keyword $body";
  let hasVerifier = 1;
}

def Warp_Role : WarpOp<"role", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, Warp_RoleKindAttr:$kind, I64Attr:$begin, I64Attr:$end, I64Attr:$regs, OptionalAttr<FlatSymbolRefArrayAttr>:$interpreter);
  let assemblyFormat = "$sym_name $kind `warps` `(` $begin `,` $end `)` `regs` `(` $regs `)` attr-dict";
}

def Warp_Channel : WarpOp<"channel", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, I64Attr:$stages, I64Attr:$slot_bytes,
                       FlatSymbolRefAttr:$producer, ArrayAttr:$consumers, I64Attr:$arrivals, Warp_FillAttr:$fill);
  let assemblyFormat = "$sym_name `fill` `(` $fill `)` `stages` `(` $stages `)` `slot_bytes` `(` $slot_bytes `)` `producer` `(` $producer `)` `consumers` $consumers `arrivals` `(` $arrivals `)` attr-dict";
  let hasVerifier = 1;
}

def Warp_Family : WarpOp<"family", [SingleBlock, NoTerminator]> {
  let arguments = (ins SymbolNameAttr:$family_name, FlatSymbolRefAttr:$config, DenseI64ArrayAttr:$variants,
                       ArrayAttr:$domain, ArrayAttr:$args);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "$family_name `config` `(` $config `)` `variants` `(` $variants `)` `domain` `` custom<Domain>($domain) `args` `` custom<Args>($args) attr-dict-with-keyword $body";
}

def Warp_RoleBody : WarpOp<"role_body", [SingleBlock, NoTerminator]> {
  let arguments = (ins FlatSymbolRefAttr:$role);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "$role attr-dict-with-keyword $body";
}

def Warp_ForK : WarpOp<"for_k", [SingleBlock, NoTerminator]> {
  let arguments = (ins I64Attr:$blocks, Tile_KRange:$k_range);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "`blocks` `(` $blocks `)` `k` `(` custom<KRange>($k_range) `)` attr-dict-with-keyword $body";
}

def Warp_PutEnter : WarpOp<"put_enter"> {
  let arguments = (ins FlatSymbolRefAttr:$channel);
  let assemblyFormat = "$channel attr-dict";
}

def Warp_PutExit : WarpOp<"put_exit"> {
  let arguments = (ins FlatSymbolRefAttr:$channel, OptionalAttr<I64Attr>:$tx_bytes);
  let assemblyFormat = "$channel attr-dict";
}

def Warp_ChainBegin : WarpOp<"chain_begin"> {
  let arguments = (ins FlatSymbolRefAttr:$callee, DictionaryAttr:$registry, DictionaryAttr:$params);
  let assemblyFormat = "$callee $params attr-dict";
}

def Warp_ChainStep : WarpOp<"chain_step"> {
  let arguments = (ins FlatSymbolRefAttr:$weights, FlatSymbolRefAttr:$acts);
  let assemblyFormat = "`(` $weights `,` $acts `)` attr-dict";
}

def Warp_ChainEnd : WarpOp<"chain_end"> {
  let assemblyFormat = "attr-dict";
}

def Warp_Call : WarpOp<"call"> {
  let arguments = (ins FlatSymbolRefAttr:$callee, DictionaryAttr:$registry, DictionaryAttr:$params,
                       DictionaryAttr:$args);
  let assemblyFormat = "$callee $params `args` $args attr-dict";
}

def Warp_WaitEvent : WarpOp<"wait_event"> {
  let arguments = (ins FlatSymbolRefAttr:$event, OptionalAttr<Tile_Index>:$index, Tile_Count:$target);
  let assemblyFormat = "$event (`[` custom<Index>($index)^ `]`)? `target` `(` $target `)` attr-dict";
}

def Warp_Notify : WarpOp<"notify"> {
  let arguments = (ins FlatSymbolRefAttr:$event, OptionalAttr<Tile_Index>:$index);
  let assemblyFormat = "$event (`[` custom<Index>($index)^ `]`)? attr-dict";
}

def Warp_Barrier : WarpOp<"barrier"> {
  let arguments = (ins FlatSymbolRefAttr:$role);
  let assemblyFormat = "$role attr-dict";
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
