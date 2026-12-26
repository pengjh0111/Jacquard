#include "jq/Emit/CudaEmitter.h"
#include "jq/Dialect/Graph/Graph.h"
#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/Capabilities.h"
#include "jq/Support/DeviceInfo.h"
#include "jq/Support/IR.h"
#include "jq/Support/Schema.h"
#include "jq/Transforms/Passes.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/ToolOutputFile.h"

using namespace mlir;
using llvm::StringRef;

namespace jq {
llvm::Expected<CudaArtifacts> emitObjects(heddle::tileview::Layer, bool);
llvm::Expected<CudaArtifacts> emitCuda(ModuleOp module, bool debug) {
  auto layers = module.getOps<heddle::tileview::Layer>();
  if (!llvm::hasSingleElement(layers))
    return llvm::createStringError("jq-emit: expected a single tileview.layer");
  auto layer = *layers.begin();
  return emitObjects(layer, debug);
}
llvm::Error writeArtifacts(llvm::StringRef directory,
                           llvm::ArrayRef<std::pair<std::string, std::string>> files) {
  if (auto error = llvm::sys::fs::create_directories(directory))
    return llvm::createFileError(directory, error);
  llvm::SmallVector<std::unique_ptr<llvm::ToolOutputFile>> pending;
  for (const auto &[name, text] : files) {
    llvm::SmallString<256> path(directory);
    llvm::sys::path::append(path, name);
    std::error_code error;
    auto &file = pending.emplace_back(
        std::make_unique<llvm::ToolOutputFile>(path, error, llvm::sys::fs::OF_Text));
    if (error)
      return llvm::createFileError(path, error);
    file->os() << text;
    file->os().flush();
    if (file->os().has_error()) {
      error = file->os().error();
      file->os().clear_error();
      return llvm::createFileError(path, error);
    }
  }
  for (auto &file : pending)
    file->keep();
  return llvm::Error::success();
}

#define GEN_PASS_DEF_EMITCUDA
#include "jq/Transforms/Passes.h.inc"
namespace {
struct EmitCuda : impl::EmitCudaBase<EmitCuda> {
  using Base::Base;
  void runOnOperation() override {
    if (outDir.getValue().empty()) {
      getOperation().emitError("jq-emit-cuda: missing required out-dir");
      return signalPassFailure();
    }
    auto artifacts = emitCuda(getOperation(), debug);
    if (!artifacts) {
      getOperation().emitError() << llvm::toString(artifacts.takeError());
      return signalPassFailure();
    }
    auto module = getOperation();
    auto cfg = Capabilities::from(module);
    if (!cfg) {
      module.emitError() << llvm::toString(cfg.takeError());
      return signalPassFailure();
    }
    if (auto error = writeArtifacts(
            outDir.getValue(),
            {{"runtime.bin", cfg->binary()},
             {"schedule.json", cfg->dump()},
             {"compile_report.json", module->getAttrOfType<StringAttr>("jq.compile_report").str()},
             {"kernel.cu", std::move(artifacts->source)},
             {"manifest.json", std::move(artifacts->manifest)}})) {
      getOperation().emitError() << "jq-emit-cuda: " << llvm::toString(std::move(error));
      signalPassFailure();
    }
  }
};
} // namespace
} // namespace jq
