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
class Scope<string name> : Op<ExecPlanDialect,name,[SingleBlock,NoTerminator]> {
 let arguments = (ins DictionaryAttr:$info);
 let regions = (region SizedRegion<1>:$body);
 let assemblyFormat = "$info $body attr-dict";
}
class Instruction<string name> : Op<ExecPlanDialect,name> {
 let arguments = (ins DictionaryAttr:$info);
 let assemblyFormat = "$info attr-dict";
}
def Func : Scope<"func">;
def Entry : Scope<"entry">;
def Warps : Scope<"warps">;
def Loop : Scope<"for">;
def Regs : Instruction<"regs">;
def Wait : Instruction<"wait">;
def Signal : Instruction<"signal">;
def Fence : Instruction<"fence">;
def Sync : Instruction<"sync">;
def Zero : Instruction<"zero">;
def Page : Instruction<"page">;
def Call : Instruction<"call">;
def Init : Instruction<"init">;
def Invoke : Instruction<"invoke">;
def Scalar : Op<ExecPlanDialect,"scalar",[SingleBlock]> {
 let arguments = (ins I64Attr:$index);
 let regions = (region SizedRegion<1>:$body);
 let assemblyFormat = "$index $body attr-dict";
}
def Return : Op<ExecPlanDialect,"return",[Terminator]> {
 let arguments = (ins F32:$value);
 let assemblyFormat = "$value attr-dict";
}
