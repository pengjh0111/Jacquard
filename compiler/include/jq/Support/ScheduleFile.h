#pragma once
#include "llvm/Support/Error.h"
namespace jq {
std::string scheduleSchema();
llvm::Error updateRuntime(llvm::StringRef directory, llvm::StringRef overrides);
} // namespace jq
