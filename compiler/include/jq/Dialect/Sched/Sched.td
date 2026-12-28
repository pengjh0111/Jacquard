#ifndef JQ_DIALECT_SCHED_TD
#define JQ_DIALECT_SCHED_TD

include "jq/Dialect/Sched/SchedAttrs.td"



class SchedOp<string name, list<Trait> traits = []> : Op<ExecPlan_Dialect, name, traits>;

def Sched_Kernel : SchedOp<"kernel", [Symbol, SymbolTable, SingleBlock, NoTerminator]> {
  let arguments = (ins SymbolNameAttr:$sym_name, FlatSymbolRefAttr:$config, I64Attr:$grid,
                       I64Attr:$threads, I64Attr:$smem_bytes, I64Attr:$feed_offset, I64Attr:$record_stride, I64Attr:$bands, I64Attr:$read_parts, BoolAttr:$trace, DenseI64ArrayAttr:$interval,
                       Sched_DispatchAttr:$dispatch, Sched_StaticPlacementAttr:$static_placement, StrAttr:$target_name,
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

#endif
