#ifndef JQ_DIALECT_SCHED_TD
#define JQ_DIALECT_SCHED_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"

def JqSched_Dialect : Dialect {
  let name = "jq_sched";
  let cppNamespace = "::jq::sched";
  let summary = "Persistent kernel placement and memory layout";
}

class SchedOp<string name, list<Trait> traits = []> : Op<JqSched_Dialect, name, traits>;

def Sched_Kernel : SchedOp<"kernel", [Symbol, SymbolTable, SingleBlock, NoTerminator]> {
  let arguments = (ins SymbolNameAttr:$sym_name, FlatSymbolRefAttr:$config, I64Attr:$grid,
                       I64Attr:$threads, I64Attr:$smem_bytes, DenseI64ArrayAttr:$buckets,
                       StrAttr:$static_placement);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "$sym_name `config` `(` $config `)` `grid` `(` $grid `)` `threads` `(` $threads `)` `smem_bytes` `(` $smem_bytes `)` attr-dict-with-keyword $body";
  let hasVerifier = 1;
}

def Sched_Phase : SchedOp<"phase", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, FlatSymbolRefAttr:$family, StrAttr:$placement,
                       OptionalAttr<I64Attr>:$rows);
  let assemblyFormat = "$sym_name `family` `(` $family `)` $placement attr-dict";
}

def Sched_Plan : SchedOp<"plan", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, FlatSymbolRefAttr:$callee, DictionaryAttr:$registry,
                       OptionalAttr<FlatSymbolRefAttr>:$event, OptionalAttr<AnyAttr>:$target);
  let assemblyFormat = "$sym_name (`wait` `(` $event^ `,` $target `)`)? attr-dict";
}

class SchedLayout<string name> : SchedOp<name> {
  let arguments = (ins DictionaryAttr:$ranges);
  let assemblyFormat = "$ranges attr-dict";
}

def Sched_Events : SchedLayout<"events">;
def Sched_Workspace : SchedLayout<"workspace">;
def Sched_Smem : SchedLayout<"smem">;

#endif
