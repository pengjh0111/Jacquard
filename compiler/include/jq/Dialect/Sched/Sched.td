include "mlir/IR/OpBase.td"
def ExecPlanDialect : Dialect {
  let name = "execplan";
  let cppNamespace = "::heddle::execplan";
}
def Plan : Op<ExecPlanDialect,"plan",[SingleBlock,NoTerminator]> {
  let arguments = (ins DictionaryAttr:$layout);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$layout $body attr-dict";
}
