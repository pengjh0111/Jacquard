#ifndef JQ_DIALECT_SCHED_TD
#define JQ_DIALECT_SCHED_TD

include "jq/Dialect/Sched/SchedAttrs.td"



class SchedOp<string name, list<Trait> traits = []> : Op<JqSched_Dialect, name, traits>;

def Sched_Kernel : SchedOp<"kernel", [Symbol, SymbolTable, SingleBlock, NoTerminator]> {
  let arguments = (ins SymbolNameAttr:$sym_name, FlatSymbolRefAttr:$config, I64Attr:$grid,
                       I64Attr:$threads, I64Attr:$smem_bytes, DenseI64ArrayAttr:$buckets,
                       Sched_StaticPlacementAttr:$static_placement, StrAttr:$target_name,
                       StrAttr:$nvcc_arch, DenseI64ArrayAttr:$compute_capability);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "$sym_name `config` `(` $config `)` `grid` `(` $grid `)` `threads` `(` $threads `)` `smem_bytes` `(` $smem_bytes `)` `placement` `(` $static_placement `)` attr-dict-with-keyword $body";
  let hasVerifier = 1;
}

class SchedLayout<string name> : SchedOp<name> {
  let arguments = (ins DictionaryAttr:$ranges);
  let assemblyFormat = "$ranges attr-dict";
}

def Sched_Events : SchedLayout<"events">;
def Sched_Workspace : SchedLayout<"workspace">;
def Sched_Smem : SchedLayout<"smem">;

def Sched_Table : SchedOp<"table"> {
  let arguments = (ins DenseI64ArrayAttr:$offsets, DenseI64ArrayAttr:$commands, OptionalAttr<DenseI64ArrayAttr>:$prefix_table);
  let assemblyFormat = "`offsets` $offsets `commands` $commands attr-dict";
}
def Sched_Planning : SchedOp<"planning"> {
  let arguments = (ins I64Attr:$variants, I64Attr:$router_units, I64Attr:$shared_units, DenseI64ArrayAttr:$select_owners);
  let assemblyFormat = "`variants` $variants `router` $router_units `shared` $shared_units `select` $select_owners attr-dict";
}

#endif
