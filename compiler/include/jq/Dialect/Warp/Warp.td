#ifndef JQ_DIALECT_WARP_TD
#define JQ_DIALECT_WARP_TD

include "jq/Dialect/Warp/WarpAttrs.td"
include "jq/Dialect/Tile/TileAttrs.td"


class WarpOp<string name, list<Trait> traits = []> : Op<JqWarp_Dialect, name, traits>;

def Warp_Config : WarpOp<"config", [Symbol, SymbolTable, SingleBlock, NoTerminator]> {
  let arguments = (ins SymbolNameAttr:$sym_name, I64Attr:$warps, UnitAttr:$realloc, DictionaryAttr:$choices,
    OptionalAttr<I64Attr>:$threads, OptionalAttr<I64Attr>:$warpgroups,
    OptionalAttr<I64Attr>:$register_pool, OptionalAttr<I64Attr>:$smem_limit);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "$sym_name `warps` `(` $warps `)` attr-dict-with-keyword $body";
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
}

class WarpMember<string mnemonic, list<Trait> traits = []>
  : WarpOp<mnemonic, !listconcat([HasParent<"Config">], traits)>;

def Warp_WorkType : WarpMember<"worktype", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, Warp_WorkKindAttr:$kind,
    Warp_ExecutorAttr:$executor, I64Attr:$regs, I64Attr:$smem,
    FlatSymbolRefAttr:$impl, I64Attr:$cost_index, DictionaryAttr:$params);
  let assemblyFormat = "$sym_name $kind $executor `regs` $regs `smem` $smem `impl` $impl `cost` $cost_index `params` $params attr-dict";
  let hasVerifier = 1;
}

def Warp_Mode : WarpMember<"mode", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, DenseI64ArrayAttr:$caps,
    ArrayAttr:$allowed, I64Attr:$slots, I64Attr:$activation_bytes,
    I64Attr:$reserved_slots, I64Attr:$reserved_activation, I64Attr:$mma_inflight);
  let assemblyFormat = "$sym_name `caps` $caps `allowed` $allowed `slots` $slots `activation` $activation_bytes `reserve` $reserved_slots `,` $reserved_activation `inflight` $mma_inflight attr-dict";
}

def Warp_Pool : WarpMember<"pool"> {
  let arguments = (ins I64Attr:$slot_bytes, I64Attr:$max_slots,
    I64Attr:$page_activation, I64Attr:$fixed_bytes);
  let assemblyFormat = "`bytes` $slot_bytes `slots` $max_slots `activation_page` $page_activation `fixed` $fixed_bytes attr-dict";
}

def Warp_LeaseLine : WarpMember<"lease_line", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, Warp_ProjectionAttr:$projection,
    UnitAttr:$is_static, FlatSymbolRefArrayAttr:$after, I64Attr:$split_index,
    I64Attr:$snap_index);
  let assemblyFormat = "$sym_name $projection (`static` $is_static^)? `after` $after `split` $split_index `snap` $snap_index attr-dict";
  let hasVerifier = 1;
}

def Warp_StaticLease : WarpMember<"static_lease"> {
  let arguments = (ins FlatSymbolRefAttr:$source, DictionaryAttr:$placement);
  let assemblyFormat = "$source `placement` $placement attr-dict";
  let hasVerifier = 1;
}

def Warp_Controller : WarpMember<"controller"> {
  let arguments = (ins I64Attr:$count, I64Attr:$table_index, I64Attr:$phi);
  let assemblyFormat = "`count` $count `table` $table_index `phi` $phi attr-dict";
}

def Warp_Opcode : WarpMember<"opcode", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, I64Attr:$code, FlatSymbolRefAttr:$worktype);
  let assemblyFormat = "$sym_name `code` $code `worktype` $worktype attr-dict";
  let hasVerifier = 1;
}
#endif
