include "mlir/Pass/PassBase.td"

def AttachSpecs : Pass<"jq-attach-specs", "::mlir::ModuleOp"> {
  let summary = "Attach a GPU, rank count, SM count and peer link";
  let options = [
    Option<"gpu", "gpu", "std::string", "\"\"", "GPU YAML path">,
    Option<"link", "link", "std::string", "\"\"", "Peer link YAML path">,
    Option<"sms", "sms", "int", "0", "SM count">,
    Option<"ranks", "ranks", "int", "1", "EP ranks">
  ];
}

def GraphToTile : Pass<"jq-graph-to-tile", "::mlir::ModuleOp"> {
  let summary = "Expand row operations into page actions";
  let dependentDialects = ["::heddle::tileview::TileViewDialect"];
}
def TileDecompose : Pass<"jq-tile-decompose", "::mlir::ModuleOp"> {
  let summary = "Select a legal tile shape and activation path";
  let options = [Option<"tile", "tile", "std::string", "\"\"", "Rows x columns with optional :direct or :hbm">];
}
def TileEvents : Pass<"jq-tile-events", "::mlir::ModuleOp"> {
  let summary = "Infer producer arrivals from overlapping views";
}
