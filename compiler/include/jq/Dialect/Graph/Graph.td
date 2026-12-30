include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def DynamicGraph_Dialect : Dialect {
  let name = "dynamic_graph";
  let cppNamespace = "::heddle::dynamic_graph";
  let useDefaultTypePrinterParser = 1;
}

class Domain<string name, string first, string second>
    : I32EnumAttr<name, name, [I32EnumAttrCase<first,0>, I32EnumAttrCase<second,1>]> {
  let cppNamespace = "::heddle::dynamic_graph";
  let genSpecializedAttr = 0;
}
def RowDomain : Domain<"RowDomain","token","routed">;
def WeightDomain : Domain<"WeightDomain","expert","shared">;
class Matrix<string name, string mnemonic_, EnumInfo kind> : TypeDef<DynamicGraph_Dialect,name> {
  let mnemonic = mnemonic_;
  let parameters = (ins EnumParameter<kind>:$domain, ArrayRefParameter<"int64_t">:$shape,
    "::mlir::Type":$elementType,OptionalArrayRefParameter<"int64_t">:$scale);
  let assemblyFormat = "`<` $domain `,` custom<Shape>($shape, $elementType) (`,` `scale` `=` `[` $scale^ `]`)? `>`";
  let genVerifyDecl = 1;
}
def Rows : Matrix<"Rows","rows",RowDomain>;
def Weight : Matrix<"Weight","weight",WeightDomain>;
class GraphOp<string name,list<Trait> traits=[]>: Op<DynamicGraph_Dialect,name,!listconcat([Pure],traits)> {
  let results = (outs Rows:$out);
  let hasVerifier=1;
}
def Encode : GraphOp<"encode"> {
  let arguments = (ins Rows:$input);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands,results)";
}
def Exchange : GraphOp<"exchange"> {
  let arguments = (ins Rows:$input,AnyRankedTensor:$ids);
  let assemblyFormat = "$input `by` $ids attr-dict `:` functional-type(operands,results)";
}
def Contract : GraphOp<"contract"> {
  let arguments = (ins Rows:$input, Weight:$weight);
  let assemblyFormat = "$input `,` $weight attr-dict `:` functional-type(operands,results)";
}
def Map : GraphOp<"map",[SingleBlock,IsolatedFromAbove]> {
  let arguments = (ins Rows:$input,I64Attr:$split);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "$input `split` $split $body attr-dict `:` functional-type(operands,results)";
}
def Yield : Op<DynamicGraph_Dialect,"yield",[Terminator,Pure]> {
  let arguments = (ins F32:$value);
  let assemblyFormat = "$value attr-dict";
}
def Reduce : GraphOp<"reduce"> {
  let arguments = (ins Rows:$input,AnyRankedTensor:$ids,AnyRankedTensor:$weights,Optional<Rows>:$shared);
  let assemblyFormat = "$input `by` $ids `weights` $weights (`shared` $shared^)? attr-dict `:` functional-type(operands,results)";
}
