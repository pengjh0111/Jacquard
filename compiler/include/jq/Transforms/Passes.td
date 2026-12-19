#ifndef JQ_TRANSFORMS_PASSES_TD
#define JQ_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def AttachSpecs : Pass<"jq-attach-specs", "::mlir::ModuleOp"> {
  let summary = "Attach the target, device, policy, and operation registry";
  let options = [
    Option<"target", "target", "std::string", "\"\"", "Target YAML file">,
    Option<"device", "device", "std::string", "\"\"", "Device JSON file">,
    Option<"policy", "policy", "std::string", "\"\"", "Policy YAML file">,
    Option<"calibration", "calibration", "std::string", "\"\"", "Device cost measurements">,
    Option<"ops", "ops", "std::string", "\"\"", "Operation registry JSON file">
  ];
}


def GraphNormalize : Pass<"jq-graph-normalize", "::mlir::ModuleOp"> {
  let summary = "Fold the imported MoE graph into a single layer operation";
  let dependentDialects = ["::jq::graph::JqGraphDialect", "::mlir::func::FuncDialect"];
}

def GraphLayout : Pass<"jq-graph-layout", "::mlir::ModuleOp"> {
  let summary = "Annotate weights with target-specific packing layouts";
}

def GraphToTile : Pass<"jq-graph-to-tile", "::mlir::ModuleOp"> {
  let summary = "Lower a layer to whole-program contractions";
  let dependentDialects = ["::jq::tile::JqTileDialect"];
}
def TileEvents : Pass<"jq-tile-events", "::mlir::ModuleOp"> {
  let summary = "Derive cross-CTA event dependencies from buffer accesses";
}
def TileDecompose : Pass<"jq-tile-decompose", "::mlir::ModuleOp"> {
  let summary = "Enumerate legal contract decompositions independently of costs";
}
def ChooseCapabilities : Pass<"jq-choose-capabilities", "::mlir::ModuleOp"> {
  let summary = "Select worker capabilities and generate device lookup tables";
  let options = [Option<"schedule", "schedule", "std::string", "\"\"", "Schedule overrides">];
}
def ChooseSchedule : Pass<"jq-choose-schedule", "::mlir::ModuleOp"> {
  let summary = "Choose a schedule for each token bucket";
}
def TileToWarp : Pass<"jq-tile-to-warp", "::mlir::ModuleOp"> {
  let summary = "Bind contractions to object lines and warp resources";
  let dependentDialects = ["::jq::warp::JqWarpDialect"];
}
def WarpRoles : Pass<"jq-warp-roles", "::mlir::ModuleOp"> {
  let summary = "Assign register budgets, opcodes and handler variants to each role";
}
def WarpToSched : Pass<"jq-warp-to-sched", "::mlir::ModuleOp"> {
  let summary = "Place static commands and allocate kernel storage";
  let dependentDialects = ["::jq::sched::JqSchedDialect"];
  let options = [Option<"trace", "trace", "bool", "false", "Allocate trace records">];
}
def EmitCuda : Pass<"jq-emit-cuda", "::mlir::ModuleOp"> {
  let summary = "Emit the scheduled kernel and its runtime manifest";
  let options = [
    Option<"outDir", "out-dir", "std::string", "\"\"", "Output directory">,
    Option<"debug", "debug", "bool", "false", "Enable device diagnostics">
  ];
}
#endif
