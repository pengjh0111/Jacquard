#pragma once
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Support/TargetSpec.h"
namespace jq {
llvm::StringRef encoding(mlir::Type type);
mlir::FailureOr<mlir::ArrayAttr> registry(mlir::ModuleOp m, llvm::StringRef path);
mlir::DictionaryAttr selectLeaf(mlir::ModuleOp m, mlir::ArrayAttr ops, mlir::DictionaryAttr tile,
                                heddle::tileview::Action a, heddle::tileview::ViewAttr input);
mlir::LogicalResult bindLeaves(mlir::ModuleOp m, llvm::StringRef path);
std::string missingLeaf(heddle::tileview::Action a);
} // namespace jq
