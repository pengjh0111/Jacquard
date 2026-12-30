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
