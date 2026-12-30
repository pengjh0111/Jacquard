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
  let options = [Option<"ops","ops","std::string","\"\"","Leaf registry file">,Option<"tile", "tile", "std::string", "\"\"", "Rows x columns with optional :direct or :hbm">];
}
def TileEvents : Pass<"jq-tile-events", "::mlir::ModuleOp"> {
  let summary = "Infer producer arrivals from overlapping views";
}

def TileToWarp : Pass<"jq-tile-to-warp", "::mlir::ModuleOp"> {
  let summary = "Assign page actions to warp roles and phases";
  let dependentDialects = ["::heddle::warp::WarpDialect"];
  let options = [Option<"schedule","schedule","std::string","\"\"","Warp schedule file">];
}
def CheckSchedule : Pass<"jq-check-schedule", "::mlir::ModuleOp"> {
  let summary = "Verify warp visibility, resources and dependency order";
  let options = [Option<"ops","ops","std::string","\"\"","Leaf registry file">];
}
def WarpToSched : Pass<"jq-warp-to-sched", "::mlir::ModuleOp"> {
  let summary = "Materialize storage, synchronization and launch dimensions";
  let dependentDialects = ["::heddle::execplan::ExecPlanDialect"];
}
def EmitCuda : Pass<"jq-emit-cuda", "::mlir::ModuleOp"> {
  let summary = "Emit a CUDA translation unit for a verified execution plan";
  let options = [Option<"output","output","std::string","\"-\"","CUDA path">];
}
