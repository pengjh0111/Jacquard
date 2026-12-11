#include "jq/Dialect/Graph/Graph.h"
#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Emit/CudaEmitter.h"
#include "jq/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/ToolOutputFile.h"

using namespace mlir;

namespace {
namespace cl = llvm::cl;
cl::opt<std::string> source(cl::Positional, cl::Required, cl::desc("INPUT.mlir"));
cl::opt<std::string> target("target", cl::Required, cl::desc("Target YAML file"));
cl::opt<std::string> device("device", cl::Required, cl::desc("Device JSON file"));
cl::opt<std::string> policy("policy", cl::Required, cl::desc("Policy YAML file"));
cl::opt<std::string> ops("ops", cl::Required, cl::desc("Operation registry JSON file"));
cl::opt<std::string> output("out-dir", cl::Required, cl::desc("Output directory"));
cl::opt<bool> trace("trace", cl::desc("Allocate and emit trace records"));
cl::opt<bool> dumpIr("dump-ir", cl::desc("Write the IR after each pass"));

LogicalResult writeOutput(const jq::CudaArtifacts &artifacts,
                          llvm::ArrayRef<std::pair<std::string, std::string>> snapshots) {
  if (auto error = llvm::sys::fs::create_directories(output)) {
    llvm::errs() << "jq-compile: " << output << ": " << error.message() << '\n';
    return failure();
  }
  llvm::SmallVector<std::unique_ptr<llvm::ToolOutputFile>> files;
  auto write = [&](llvm::StringRef name, llvm::StringRef text) -> LogicalResult {
    llvm::SmallString<256> path(output.getValue());
    llvm::sys::path::append(path, name);
    std::error_code error;
    auto &file = files.emplace_back(
        std::make_unique<llvm::ToolOutputFile>(path, error, llvm::sys::fs::OF_Text));
    if (error) {
      llvm::errs() << "jq-compile: " << path << ": " << error.message() << '\n';
      return failure();
    }
    file->os() << text;
    file->os().flush();
    if (file->os().has_error()) {
      llvm::errs() << "jq-compile: " << path << ": write failed\n";
      file->os().clear_error();
      return failure();
    }
    return success();
  };
  if (failed(write("kernel.cu", artifacts.source)) ||
      failed(write("manifest.json", artifacts.manifest)))
    return failure();
  if (!snapshots.empty()) {
    llvm::SmallString<256> dir(output.getValue());
    llvm::sys::path::append(dir, "ir");
    if (auto error = llvm::sys::fs::create_directories(dir)) {
      llvm::errs() << "jq-compile: " << dir << ": " << error.message() << '\n';
      return failure();
    }
    for (const auto &[name, text] : snapshots)
      if (failed(write(name, text)))
        return failure();
  }
  for (auto &file : files)
    file->keep();
  return success();
}
} // namespace

int main(int argc, char **argv) {
  cl::getRegisteredOptions().erase("debug");
  cl::opt<bool> debug("debug", cl::desc("Emit the debug configuration"));
  cl::ParseCommandLineOptions(argc, argv, "Jacquard MoE compiler\n");
  DialectRegistry registry;
  registry.insert<func::FuncDialect, jq::graph::JqGraphDialect, jq::tile::JqTileDialect,
                  jq::warp::JqWarpDialect, jq::sched::JqSchedDialect>();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();
  auto input = parseSourceFile<ModuleOp>(source.getValue(), &context);
  if (!input)
    return 1;

  llvm::SmallVector<std::unique_ptr<Pass>> passes;
  jq::AttachSpecsOptions specs;
  specs.target = target;
  specs.device = device;
  specs.policy = policy;
  specs.ops = ops;
  passes.push_back(jq::createAttachSpecs(specs));
  passes.push_back(jq::createGraphNormalize());
  passes.push_back(jq::createGraphLayout());
  passes.push_back(jq::createGraphToTile());
  passes.push_back(jq::createTileEvents());
  passes.push_back(jq::createTileToWarp());
  jq::WarpToSchedOptions scheduling;
  scheduling.trace = trace;
  passes.push_back(jq::createWarpToSched(scheduling));
  llvm::SmallVector<std::pair<std::string, std::string>> snapshots;
  for (auto [index, pass] : llvm::enumerate(passes)) {
    std::string name = llvm::formatv("ir/{0:02}-{1}.mlir", index + 1, pass->getArgument()).str();
    PassManager manager(&context);
    manager.enableVerifier(true);
    manager.addPass(std::move(pass));
    if (failed(manager.run(*input)))
      return 1;
    if (dumpIr) {
      std::string text;
      llvm::raw_string_ostream stream(text);
      input->print(stream);
      snapshots.emplace_back(std::move(name), std::move(text));
    }
  }
  auto artifacts = jq::emitCuda(*input, debug, trace);
  if (!artifacts) {
    llvm::errs() << "jq-compile: " << llvm::toString(artifacts.takeError()) << '\n';
    return 1;
  }
  return failed(writeOutput(*artifacts, snapshots));
}
