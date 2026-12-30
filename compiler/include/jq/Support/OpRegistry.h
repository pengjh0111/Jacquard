#pragma once
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Support/TargetSpec.h"
namespace jq {
llvm::StringRef encoding(mlir::Type type);
mlir::LogicalResult bindLeaves(mlir::ModuleOp m, llvm::StringRef path);
std::string missingLeaf(heddle::tileview::Action a);
} // namespace jq
