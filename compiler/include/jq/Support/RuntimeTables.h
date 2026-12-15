#pragma once
#include "jq/Support/Schedule.h"
#include "llvm/Support/JSON.h"
namespace jq {
class CostModel;
llvm::Error estimateCosts(Schedule &, tile::Layer, const CostModel &);
llvm::Error resolveCosts(llvm::json::Object &entry);
} // namespace jq
