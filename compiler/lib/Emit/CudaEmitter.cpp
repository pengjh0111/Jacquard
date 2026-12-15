#include "jq/Emit/CudaEmitter.h"
#include "jq/Dialect/Graph/Graph.h"
#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/DeviceInfo.h"
#include "jq/Support/IR.h"
#include "jq/Support/ScheduleFile.h"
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
llvm::Expected<CudaArtifacts> emitObjects(tile::Layer, bool);
llvm::Expected<CudaArtifacts> emitCuda(ModuleOp module, bool debug) {
  auto layers = module.getOps<tile::Layer>();
  if (!llvm::hasSingleElement(layers))
    return llvm::createStringError("jq-emit: expected a single jq_tile.layer");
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
    auto device = DeviceInfo::read(module->getAttrOfType<DictionaryAttr>("jq.device"), "jq.device");
    if (!device) {
      module.emitError() << llvm::toString(device.takeError());
      return signalPassFailure();
    }
    auto layer = *module.getOps<tile::Layer>().begin();
    auto source = module->getAttrOfType<StringAttr>("jq.schedule_file");
    auto file = ScheduleFile::load(source ? source.getValue() : StringRef{}, layer, *device);
    if (!file) {
      module.emitError() << llvm::toString(file.takeError());
      return signalPassFailure();
    }
    auto schedule = file->dump(layer);
    if (!schedule) {
      module.emitError() << llvm::toString(schedule.takeError());
      return signalPassFailure();
    }
    auto bytes = runtimeTable(*schedule);
    if (!bytes) {
      module.emitError() << llvm::toString(bytes.takeError());
      return signalPassFailure();
    }
    auto manifest = llvm::cantFail(llvm::json::parse(artifacts->manifest));
    auto schedules = llvm::cantFail(llvm::json::parse(*schedule));
    auto *buckets = schedules.getAsObject()->getObject("buckets");
    for (auto &k : *manifest.getAsObject()->getArray("kernels")) {
      auto *obj = k.getAsObject();
      auto *bucket = buckets->getObject(std::to_string(*obj->getInteger("bucket")));
      (*obj)["runtime"] = *bucket->getObject("derived")->get("runtime");
    }
    artifacts->manifest = llvm::formatv("{0:2}\n", manifest).str();
    if (auto error = writeArtifacts(outDir.getValue(),
                                    {{"runtime.bin", std::move(*bytes)},
                                     {"schedule.json", std::move(*schedule)},
                                     {"kernel.cu", std::move(artifacts->source)},
                                     {"manifest.json", std::move(artifacts->manifest)}})) {
      getOperation().emitError() << "jq-emit-cuda: " << llvm::toString(std::move(error));
      signalPassFailure();
    }
  }
};
} // namespace
} // namespace jq
