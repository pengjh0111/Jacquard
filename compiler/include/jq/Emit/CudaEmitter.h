#ifndef JQ_EMIT_CUDAEMITTER_H
#define JQ_EMIT_CUDAEMITTER_H

#include "mlir/IR/BuiltinOps.h"
#include "llvm/Support/Error.h"
#include <string>

namespace jq {
struct CudaArtifacts {
  std::string source;
  std::string manifest;
};
llvm::Expected<CudaArtifacts> emitCuda(mlir::ModuleOp module, bool debug);
llvm::Error writeArtifacts(llvm::StringRef directory,
                           llvm::ArrayRef<std::pair<std::string, std::string>> files);
} // namespace jq

#endif
