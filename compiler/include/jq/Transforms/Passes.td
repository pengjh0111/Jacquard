#ifndef JQ_TRANSFORMS_PASSES_TD
#define JQ_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def AttachSpecs : Pass<"jq-attach-specs", "::mlir::ModuleOp"> {
  let summary = "Attach the target, device, policy, and operation registry";
  let options = [
    Option<"target", "target", "std::string", "\"\"", "Target YAML file">,
    Option<"device", "device", "std::string", "\"\"", "Device JSON file">,
    Option<"policy", "policy", "std::string", "\"\"", "Policy YAML file">,
    Option<"probes", "probes", "std::string", "\"\"", "Assembled capability probes">,
    Option<"calibration", "calibration", "std::string", "\"\"", "Device cost measurements">,
    Option<"ops", "ops", "std::string", "\"\"", "Operation registry JSON file">
  ];
}


def GraphNormalize : Pass<"jq-graph-normalize", "::mlir::ModuleOp"> {
  let summary = "Fold the imported MoE graph into a single layer operation";
  let dependentDialects = ["::heddle::dynamic_graph::DynamicGraphDialect", "::mlir::func::FuncDialect"];
}

def GraphLayout : Pass<"jq-graph-layout", "::mlir::ModuleOp"> {
  let summary = "Annotate weights with target-specific packing layouts";
}

def GraphToTile : Pass<"jq-graph-to-tile", "::mlir::ModuleOp"> {
  let summary = "Lower a layer to whole-program contractions";
  let dependentDialects = ["::heddle::tileview::TileViewDialect"];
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
def TileToWarp : Pass<"jq-tile-to-warp", "::mlir::ModuleOp"> {
  let summary = "Bind contractions to lease lines and worker capabilities";
  let options = [Option<"probeSingleRow", "probe-single-row", "unsigned", "0",
                  "Diagnostic frozen-plan single-row phase mask">];
  let dependentDialects = ["::heddle::warp::WarpDialect"];
}
def WarpWorkers : Pass<"jq-warp-workers", "::mlir::ModuleOp"> {
  let summary = "Bind typed work to worker dispatch entries";
}
def WarpToSched : Pass<"jq-warp-to-sched", "::mlir::ModuleOp"> {
  let summary = "Allocate the workspace and shared memory for a kernel entry";
  let dependentDialects = ["::heddle::execplan::ExecPlanDialect"];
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
