include "mlir/IR/EnumAttr.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"

def TileView_Dialect : Dialect {
  let name = "tileview";
  let cppNamespace = "::heddle::tileview";
  let useDefaultAttributePrinterParser = 1;
}

class TVEnum<string name,list<I32EnumAttrCase> cases> : I32EnumAttr<name,name,cases> {
  let cppNamespace = "::heddle::tileview";
  let genSpecializedAttr = 0;
}
def Kind : TVEnum<"Kind", [I32EnumAttrCase<"encode",0>, I32EnumAttrCase<"count",1>,
    I32EnumAttrCase<"copy",2>, I32EnumAttrCase<"mma",3>, I32EnumAttrCase<"finish",4>,
    I32EnumAttrCase<"combine",5>]>;
def KindAttr : EnumAttr<TileView_Dialect,Kind,"kind">;
def Place : TVEnum<"Place",[I32EnumAttrCase<"self",0>,I32EnumAttrCase<"peer",1>,
    I32EnumAttrCase<"smem",2>,I32EnumAttrCase<"acc",3>]>;
def Rows : TVEnum<"Rows",[I32EnumAttrCase<"token",0>,I32EnumAttrCase<"routed",1>,I32EnumAttrCase<"range",2>]>;
def Axis : TVEnum<"Axis",[I32EnumAttrCase<"k",0>,I32EnumAttrCase<"out",1>,I32EnumAttrCase<"all",2>]>;
def Domain : TVEnum<"Domain",[I32EnumAttrCase<"tokens",0>,I32EnumAttrCase<"blocks",1>,I32EnumAttrCase<"tiles",2>,I32EnumAttrCase<"experts",3>]>;
def DomainAttr : EnumAttr<TileView_Dialect,Domain,"domain">;
def View : AttrDef<TileView_Dialect,"View"> {
  let mnemonic = "view";
  let parameters = (ins "::mlir::FlatSymbolRefAttr":$buffer,EnumParameter<Rows>:$rows,
    EnumParameter<Rows>:$storage,EnumParameter<Axis>:$axis,"int64_t":$start,"int64_t":$width,EnumParameter<Place>:$place,
    "::mlir::Type":$element, "::mlir::DenseI64ArrayAttr":$scale,
    OptionalParameter<"::mlir::StringAttr">:$link,
    OptionalParameter<"::mlir::DictionaryAttr">:$arrival);
  let assemblyFormat = [{`<` $buffer `,` $rows `as` $storage `,` $axis `cols` `[` $start `,` $width `]` `,`
    $place `,` $element `,` $scale (`link` `=` $link^)? (`arrival` `=` $arrival^)? `>`}];
  let genVerifyDecl = 1;
}
