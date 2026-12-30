#pragma once
#include "jq/Support/IR.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/Support/Error.h"

namespace jq {
struct TargetSpec {
  mlir::DictionaryAttr gpu;
  explicit TargetSpec(mlir::ModuleOp module)
      : gpu(module->getAttrOfType<mlir::DictionaryAttr>("jq.gpu")) {}
  mlir::DictionaryAttr section(llvm::StringRef key) const {
    return gpu.getAs<mlir::DictionaryAttr>(key);
  }
  int64_t get(llvm::StringRef group, llvm::StringRef key) const {
    return integer(section(group), key);
  }
  mlir::DictionaryAttr tile() const { return section("mma").getAs<mlir::DictionaryAttr>("tile"); }
  bool tmem() const { return string(section("mma"), "accumulator") == "tmem"; }
  static llvm::Error verify(mlir::DictionaryAttr gpu, llvm::StringRef path);
};
llvm::Error verifyLink(mlir::DictionaryAttr link, llvm::StringRef path);
} // namespace jq
