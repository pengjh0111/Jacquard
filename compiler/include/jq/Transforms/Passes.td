#ifndef JQ_TRANSFORMS_PASSES_TD
#define JQ_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def AttachSpecs : Pass<"jq-attach-specs", "::mlir::ModuleOp"> {
  let summary = "Attach the target, device, policy, and operation registry";
  let options = [
    Option<"target", "target", "std::string", "\"\"", "Target YAML file">,
    Option<"device", "device", "std::string", "\"\"", "Device JSON file">,
    Option<"policy", "policy", "std::string", "\"\"", "Policy YAML file">,
    Option<"ops", "ops", "std::string", "\"\"", "Operation registry JSON file">
  ];
}


#endif
